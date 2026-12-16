"""ESP32-S3 友好的 SCRFD 式 DPUnit 主干与轻量 Neck，保留 RetinaFace 九路检测接口。"""
from typing import Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class S3ConvBNAct(nn.Module):
    """标准 Conv2d + BatchNorm2d + 可选激活，保持与 SCRFD DPUnit 一致的算子形态。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        use_relu: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.01)
        self.relu = nn.ReLU(inplace=True) if use_relu else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.norm(self.conv(x)))


class S3DPUnit(nn.Module):
    """SCRFD 式 DPUnit：1×1 PW+BN（无激活）→ 3×3 DW+BN+ReLU。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = S3ConvBNAct(in_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=1, use_relu=False)
        self.conv2 = S3ConvBNAct(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels, use_relu=True
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(self.conv1(x))


class S3DPBackbone(nn.Module):
    """S2/S4/S8/S16/S32 五级主干，输出 [S8, S16, S32] 特征图。"""

    def __init__(self, filters: Sequence[int]) -> None:
        super().__init__()
        if len(filters) != 6:
            raise ValueError(f"S3DPBackbone expects 6 filter widths (in, S2, S4, S8, S16, S32), got {filters}")
        c_in, c_s2, c_s4, c_s8, c_s16, c_s32 = (int(c) for c in filters)
        self.filters = (c_in, c_s2, c_s4, c_s8, c_s16, c_s32)

        self.p1 = nn.Sequential(
            S3ConvBNAct(c_in, c_s2, kernel_size=3, stride=2, padding=1, use_relu=True),
            S3DPUnit(c_s2, c_s2),
        )
        self.p2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            S3DPUnit(c_s2, c_s4),
            S3DPUnit(c_s4, c_s4),
        )
        self.p3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            S3DPUnit(c_s4, c_s8),
            S3DPUnit(c_s8, c_s8),
            S3DPUnit(c_s8, c_s8),
        )
        self.p4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            S3DPUnit(c_s8, c_s16),
            S3DPUnit(c_s16, c_s16),
        )
        self.p5 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            S3DPUnit(c_s16, c_s32),
            S3DPUnit(c_s32, c_s32),
            S3DPUnit(c_s32, c_s32),
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        p1 = self.p1(x)
        p2 = self.p2(p1)
        p3 = self.p3(p2)
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        return p3, p4, p5


class S3DPNeck(nn.Module):
    """逐级 nearest 2× 上采样 + Add + DPUnit，再在每个检测尺度接一组检测前 DPUnit。"""

    def __init__(self, filters: Sequence[int], static_upsample: bool = False) -> None:
        super().__init__()
        _, _, _, c_s8, c_s16, c_s32 = (int(c) for c in filters)
        self.static_upsample = static_upsample
        self.conv1 = S3DPUnit(c_s32, c_s16)
        self.conv2 = S3DPUnit(c_s16, c_s8)
        self.conv3 = S3DPUnit(c_s8, c_s8)
        self.pre_head = nn.ModuleList([
            S3DPUnit(c_s8, c_s8),
            S3DPUnit(c_s8, c_s8),
            S3DPUnit(c_s16, c_s16),
        ])

    def _upsample(self, x: Tensor, reference: Tensor) -> Tensor:
        if self.static_upsample:
            return F.interpolate(x, scale_factor=2.0, mode="nearest")
        return F.interpolate(x, size=reference.shape[2:], mode="nearest")

    def forward(self, features: Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        p3, p4, p5 = features
        p5 = self.conv1(p5)
        p4 = self.conv2(p4 + self._upsample(p5, p4))
        p3 = self.conv3(p3 + self._upsample(p4, p3))
        out_s8 = self.pre_head[0](p3)
        out_s16 = self.pre_head[1](p4)
        out_s32 = self.pre_head[2](p5)
        return out_s8, out_s16, out_s32
