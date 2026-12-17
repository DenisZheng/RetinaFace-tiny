"""biubug6/Pytorch_Retinaface 官方 MobileNet-0.25 权重的最小参考实现。

权重来自 Pytorch_Retinaface 发布文件 retinaface_mobilenet0.25_Final.pth。此模块只服务于
官方权重同尺寸对比，不参与 S3-Lite 训练与部署。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models._utils as _utils


def conv_bn(inp, oup, stride=1, leaky=0.0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


def conv_bn_no_relu(inp, oup, stride):
    return nn.Sequential(nn.Conv2d(inp, oup, 3, stride, 1, bias=False), nn.BatchNorm2d(oup))


def conv_bn1x1(inp, oup, stride, leaky=0.0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, stride, padding=0, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


def conv_dw(inp, oup, stride, leaky=0.1):
    return nn.Sequential(
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


class MobileNetV1_025(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            conv_bn(3, 8, 2, 0.1),
            conv_dw(8, 16, 1),
            conv_dw(16, 32, 2),
            conv_dw(32, 32, 1),
            conv_dw(32, 64, 2),
            conv_dw(64, 64, 1),
        )
        self.stage2 = nn.Sequential(
            conv_dw(64, 128, 2),
            conv_dw(128, 128, 1),
            conv_dw(128, 128, 1),
            conv_dw(128, 128, 1),
            conv_dw(128, 128, 1),
            conv_dw(128, 128, 1),
        )
        self.stage3 = nn.Sequential(conv_dw(128, 256, 2), conv_dw(256, 256, 1))
        self.avg = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, 1000)


class FPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.output1 = conv_bn1x1(64, 64, stride=1, leaky=0.1)
        self.output2 = conv_bn1x1(128, 64, stride=1, leaky=0.1)
        self.output3 = conv_bn1x1(256, 64, stride=1, leaky=0.1)
        self.merge1 = conv_bn(64, 64, leaky=0.1)
        self.merge2 = conv_bn(64, 64, leaky=0.1)

    def forward(self, features):
        out1, out2, out3 = self.output1(features[0]), self.output2(features[1]), self.output3(features[2])
        out2 = self.merge2(out2 + F.interpolate(out3, size=out2.shape[2:], mode="nearest"))
        out1 = self.merge1(out1 + F.interpolate(out2, size=out1.shape[2:], mode="nearest"))
        return [out1, out2, out3]


class SSH(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3X3 = conv_bn_no_relu(64, 32, 1)
        self.conv5X5_1 = conv_bn(64, 16, 1, 0.1)
        self.conv5X5_2 = conv_bn_no_relu(16, 16, 1)
        self.conv7X7_2 = conv_bn(16, 16, 1, 0.1)
        self.conv7x7_3 = conv_bn_no_relu(16, 16, 1)

    def forward(self, x):
        branch5 = self.conv5X5_1(x)
        branch7 = self.conv7x7_3(self.conv7X7_2(branch5))
        return F.relu(torch.cat((self.conv3X3(x), self.conv5X5_2(branch5), branch7), dim=1))


class Head(nn.Module):
    def __init__(self, output_channels):
        super().__init__()
        self.conv1x1 = nn.Conv2d(64, output_channels, 1, 1, 0)
        self.output_channels = output_channels // 2

    def forward(self, x):
        out = self.conv1x1(x).permute(0, 2, 3, 1).contiguous()
        return out.view(out.shape[0], -1, self.output_channels)


class OfficialRetinaFaceMobileNet025(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = _utils.IntermediateLayerGetter(MobileNetV1_025(), {"stage1": 1, "stage2": 2, "stage3": 3})
        self.fpn = FPN()
        self.ssh1, self.ssh2, self.ssh3 = SSH(), SSH(), SSH()
        self.ClassHead = nn.ModuleList([Head(4) for _ in range(3)])
        self.BboxHead = nn.ModuleList([Head(8) for _ in range(3)])
        self.LandmarkHead = nn.ModuleList([Head(20) for _ in range(3)])

    def forward(self, x):
        features = self.fpn(list(self.body(x).values()))
        features = [self.ssh1(features[0]), self.ssh2(features[1]), self.ssh3(features[2])]
        bbox = torch.cat([head(feature) for head, feature in zip(self.BboxHead, features)], dim=1)
        cls = torch.cat([head(feature) for head, feature in zip(self.ClassHead, features)], dim=1)
        landmarks = torch.cat([head(feature) for head, feature in zip(self.LandmarkHead, features)], dim=1)
        return bbox, F.softmax(cls, dim=-1), landmarks


def load_official_mobilenet025(path, map_location="cpu"):
    state = torch.load(path, map_location=map_location, weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model = OfficialRetinaFaceMobileNet025()
    model.load_state_dict(state, strict=True)
    return model


def conv_macs(model, height, width, device="cpu"):
    """按每个卷积输出尺寸精确统计 MAC，不含加法、激活、NMS 与重采样。"""
    total = 0
    hooks = []

    def count(module, _inputs, output):
        nonlocal total
        kh, kw = module.kernel_size
        total += output.shape[2] * output.shape[3] * module.out_channels * (module.in_channels // module.groups) * kh * kw

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(count))
    try:
        with torch.inference_mode():
            model(torch.zeros((1, 3, height, width), device=device))
    finally:
        for hook in hooks:
            hook.remove()
    return total
