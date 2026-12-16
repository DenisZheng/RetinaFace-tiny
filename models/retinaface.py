from typing import List, Tuple

import torch
from torch import nn, Tensor
import torch.nn.functional as F
import torchvision.models._utils as _utils

from config import MOBILENET_V2_035
from models.backbones import (
    mobilenet_v1_025,
    mobilenet_v1_050,
    mobilenet_v1,
    mobilenet_v2,
    resnet18,
    resnet34,
    resnet50,
    S3DPBackbone,
    S3DPNeck,
)
from torchvision import models
from models.common import SSH, FPN, IntermediateLayerGetterByIndex


def get_layer_extractor(cfg, backbone):
    """
    Selects the appropriate layers from the backbone based on the configuration.

    Args:
        cfg (dict): Configuration dictionary containing the model name and return layers.
        backbone (nn.Module): The backbone network from which to extract layers.

    Returns:
        IntermediateLayerGetter or IntermediateLayerGetterByIndex: The appropriate layer getter.
    """
    if cfg['name'] in ("mobilenet_v2", MOBILENET_V2_035):
        return IntermediateLayerGetterByIndex(backbone, cfg['return_layers'])
    return _utils.IntermediateLayerGetter(backbone, cfg['return_layers'])


def build_backbone(name, pretrained=False):
    """
    Builds the backbone of the RetinaFace model based on configuration.

    Args:
        name (str): Backbone name (e.g., 'mobilenet0.25', 'Resnet50').
        pretrained (bool): If True, load pretrained weights.

    Returns:
        nn.Module: The chosen backbone network.
    """
    if name == MOBILENET_V2_035:
        backbone = mobilenet_v2(pretrained=False, width_mult=0.35)
        # 层提取器会执行整个 features，不能只改变 return_layers。
        backbone.features = backbone.features[:18]
        return backbone

    backbone_map = {
        'mobilenet0.25': lambda: mobilenet_v1_025(pretrained=pretrained),
        'mobilenet0.50': mobilenet_v1_050,
        'mobilenet_v1': mobilenet_v1,
        'mobilenet_v2': lambda: mobilenet_v2(pretrained=pretrained),
        'resnet50': lambda: resnet50(pretrained=pretrained),
        'resnet34': lambda: resnet34(pretrained=pretrained),
        'resnet18': lambda: resnet18(pretrained=pretrained)
    }

    if name not in backbone_map:
        raise ValueError(f"Unsupported backbone name: {name}")

    return backbone_map[name]()


class ClassHead(nn.Module):
    def __init__(self, in_channels: int = 512, num_anchors: int = 2, fpn_num: int = 3) -> None:
        super().__init__()
        self.class_head = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=num_anchors * 2,
                kernel_size=(1, 1),
                stride=1,
                padding=0
            )
            for _ in range(fpn_num)
        ])

    def forward(self, x: List[Tensor]) -> Tensor:
        outputs = []
        for feature, layer in zip(x, self.class_head):
            outputs.append(layer(feature).permute(0, 2, 3, 1).contiguous())

        outputs = torch.cat([out.view(out.shape[0], -1, 2) for out in outputs], dim=1)
        return outputs


class BboxHead(nn.Module):
    def __init__(self, in_channels: int = 512, num_anchors: int = 2, fpn_num: int = 3) -> None:
        super().__init__()
        self.bbox_head = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=num_anchors * 4,
                kernel_size=(1, 1),
                stride=1,
                padding=0
            )
            for _ in range(fpn_num)
        ])

    def forward(self, x: List[Tensor]) -> Tensor:
        outputs = []
        for feature, layer in zip(x, self.bbox_head):
            outputs.append(layer(feature).permute(0, 2, 3, 1).contiguous())

        outputs = torch.cat([out.view(out.shape[0], -1, 4) for out in outputs], dim=1)
        return outputs


class LandmarkHead(nn.Module):
    def __init__(self, in_channels: int = 512, num_anchors: int = 2, fpn_num: int = 3) -> None:
        super().__init__()
        self.landmark_head = nn.ModuleList([
            nn.Conv2d(
                in_channels,
                num_anchors * 10,
                kernel_size=(1, 1),
                stride=1,
                padding=0
            )
            for _ in range(fpn_num)
        ])

    def forward(self, x: List[Tensor]) -> Tensor:
        outputs = []
        for feature, layer in zip(x, self.landmark_head):
            outputs.append(layer(feature).permute(0, 2, 3, 1).contiguous())

        outputs = torch.cat([out.view(out.shape[0], -1, 10) for out in outputs], dim=1)
        return outputs


class RetinaFace(nn.Module):
    def __init__(self, cfg: dict = None, export_espdl: bool = False) -> None:
        super().__init__()
        self.export_espdl = export_espdl
        self.architecture = cfg.get('architecture', 'legacy')
        num_anchors = 2

        if self.architecture == 's3_dp':
            filters = cfg['filters']
            self.backbone = S3DPBackbone(filters)
            self.neck = S3DPNeck(filters, static_upsample=export_espdl)
            head_in_channels = cfg['out_channel']
        else:
            backbone = build_backbone(cfg['name'], cfg['pretrain'])
            self.fx = get_layer_extractor(cfg, backbone)  # feature extraction

            out_channels = cfg['out_channel']
            fpn_in_channels = cfg.get('fpn_in_channels')
            if fpn_in_channels is None:
                fpn_in_channels = [cfg['in_channel'] * factor for factor in (2, 4, 8)]

            self.fpn = FPN(
                fpn_in_channels, out_channels,
                activation_slope=cfg.get('fpn_activation_slope'), static_upsample=export_espdl,
            )
            ssh_slope = cfg.get('ssh_activation_slope')
            self.ssh1 = SSH(out_channels, out_channels, activation_slope=ssh_slope)
            self.ssh2 = SSH(out_channels, out_channels, activation_slope=ssh_slope)
            self.ssh3 = SSH(out_channels, out_channels, activation_slope=ssh_slope)
            head_in_channels = cfg['out_channel']

        self.class_head = ClassHead(in_channels=head_in_channels, num_anchors=num_anchors, fpn_num=3)
        self.bbox_head = BboxHead(in_channels=head_in_channels, num_anchors=num_anchors, fpn_num=3)
        self.landmark_head = LandmarkHead(in_channels=head_in_channels, num_anchors=num_anchors, fpn_num=3)

    def forward(self, x: Tensor) -> Tuple[Tensor, ...]:
        if self.architecture == 's3_dp':
            features = list(self.neck(self.backbone(x)))
        else:
            out = self.fx(x)
            fpn = self.fpn(out)

            # single-stage headless module
            feature1 = self.ssh1(fpn[0])
            feature2 = self.ssh2(fpn[1])
            feature3 = self.ssh3(fpn[2])

            features = [feature1, feature2, feature3]

        if self.export_espdl:
            outputs = []
            for i, feature in enumerate(features):
                outputs.extend((
                    self.class_head.class_head[i](feature),
                    self.bbox_head.bbox_head[i](feature),
                    self.landmark_head.landmark_head[i](feature),
                ))
            return tuple(outputs)

        classifications = self.class_head(features)
        bbox_regressions = self.bbox_head(features)
        landmark_regressions = self.landmark_head(features)

        if self.training:
            output = (bbox_regressions, classifications, landmark_regressions)
        else:
            output = (bbox_regressions, F.softmax(classifications, dim=-1), landmark_regressions)
        return output
