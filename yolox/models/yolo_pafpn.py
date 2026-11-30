#!/usr/bin/env python
# -*- encoding: utf-8 -*-
# Copyright (c) Megvii Inc. All rights reserved.

import torch
import torch.nn as nn

from .darknet import SFnet
from .network_blocks import BaseConv, CSPLayer, DWConv
import torch.nn.functional as F
import numpy as np 
import math
from yolox.models.vmambanew import SS2D, SS2Dv2
def autopad(k, p=None, d=1):  # kernel, padding, dilation
    # Pad to 'same' shape outputs
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super(ChannelAttention, self).__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, padding=0, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):  # 1 128 80 80 
        max = self.maxpool(x) # 1 128 1 1 
        avg = self.avgpool(x) # 1 128 1 1 
        max_ca = self.ca(max) # 1 128 1 1 
        avg_ca = self.ca(avg) # 1 128 1 1 
        output = self.sigmoid(max_ca + avg_ca) # 1 128 1 1
        return output

class PA(nn.Module):
    '''PA is pixel attention'''
    def __init__(self, nf):

        super(PA, self).__init__()
        self.conv = nn.Conv2d(nf, nf, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, att):
        x = self.conv(x)
        # x = self.sigmoid(x)
        y = att
        out = torch.mul(x, y)
        return out


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x  # 1 128 80 80 

        n, c, h, w = x.size()
        x_h = self.pool_h(x)   # 1 128 80 1
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # 1 128 80 1

        y = torch.cat([x_h, x_w], dim=2)  # 1 128 160 1
        y = self.conv1(y)       # 1 8 160 1
        y = self.bn1(y)         # 1 8 160 1
        y = self.act(y)         # 1 8 160 1

        x_h, x_w = torch.split(y, [h, w], dim=2)  # 1 8 80 1 , 1 8 80 1
        x_w = x_w.permute(0, 1, 3, 2)  # 1 8 1 80

        a_h = self.conv_h(x_h).sigmoid()  # 1 128 80 1
        a_w = self.conv_w(x_w).sigmoid()  # 1 128 1 80

        out = identity * a_w * a_h  # 1 128 80 80 

        return out


    
class CSCF(nn.Module):              #  Crosslayer_space_channel_fusion
    def __init__(self, dim, reduction=8):
        super(CSCF, self).__init__()
        self.sa = CoordAtt(dim)
        self.ca = ChannelAttention(dim, reduction)
        self.pa = PA(dim)
        self.conv = nn.Conv2d(dim, dim, 1, bias=True)   # 源码
        # self.conv = nn.Conv2d(dim, 256, 1, bias=True)     # paper6
        self.sigmoid = nn.Sigmoid()
        self.alpha = nn.Parameter(torch.ones(1))  # 可学习混合权重
        self.beta = nn.Parameter(torch.zeros(1))  # 残差连接系数

    def forward(self, data):  # 1 128 80 80 ； 1 128 80 80
        x, y = data  # 1 128 80 80 ； 1 128 80 80
        raw = x + y  # 1 128 80 80
        cattn = self.ca(raw)  # 1 128 1 1
        sattn = self.sa(raw)  # 1 128 80 80
        mix_att = sattn + cattn  # 1 128 80 80
        new = self.sigmoid(self.pa(raw, mix_att)) # 1 128 80 80
        out = raw + new * x + (1 - new) * y  # 1 128 80 80
        out = self.conv(out)   # 1 128 80 80

        return out

class SpatialAttention(nn.Module): 
    def __init__(self, c1, c2, n=1, scale=1, e=1):
        super(SpatialAttention, self).__init__()

        self.c = int(c2 * e)  # hidden channels
        self.mid = int(self.c * scale)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(self.c + self.mid * (n + 1), c2, 1)

        # self.cv3 = RepConv(self.c, self.mid, 3)
        self.m = nn.ModuleList(Conv(self.mid, self.mid, 3) for _ in range(n - 1))
        self.cv4 = Conv(self.mid, self.mid, 1)

        self.norm1 = nn.BatchNorm2d(c1)
        ## 5*7
        self.conv0 = nn.Conv2d(self.c, self.c, 5, padding=2, groups=self.c)
        self.conv_spatial = nn.Conv2d(self.c, self.c, 7, stride=1, padding=9, groups=self.c, dilation=3)
        #
        self.conv1 = nn.Conv2d(self.c, self.c // 2, 1)
        self.conv2 = nn.Conv2d(self.c, self.c // 2, 1)
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv = nn.Conv2d(self.c // 2, self.c, 1)


    def forward(self, x):
        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)
        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)
        attn = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)
        sig = self.conv_squeeze(agg).sigmoid()
        attn = attn1 * sig[:, 0, :, :].unsqueeze(1) + attn2 * sig[:, 1, :, :].unsqueeze(1)  #源码
        m = attn1 * sig[:, 0, :, :].unsqueeze(1)
        attn = self.conv(attn)
        x = x * attn
        return x

class Adaptive_global_filter(nn.Module):
    def __init__(self, ratio=10):
        super().__init__()
        self.ratio = ratio
        # 可学习的基滤波器模板（单通道，动态插值扩展）
        self.base_filter = nn.Parameter(torch.randn(1, 64, 64, 2), requires_grad=True)

    def forward(self, x):
        b, c, h, w = x.shape
        crow, ccol = h // 2, w // 2

        # --- 动态生成频域掩码 --- #
        mask_low = torch.zeros((h, w), device=x.device)
        safe_ratio = min(self.ratio, crow, ccol)  # 防止越界
        mask_low[crow - safe_ratio:crow + safe_ratio, ccol - safe_ratio:ccol + safe_ratio] = 1
        mask_high = 1 - mask_low

        # --- 动态生成滤波器权重 --- #
        filter_real = self.base_filter[..., 0]  # (1, 64, 64)
        filter_imag = self.base_filter[..., 1]
        # 插值到当前输入尺寸 (h, w)
        filter_real = F.interpolate(filter_real.unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False).squeeze(0)
        filter_imag = F.interpolate(filter_imag.unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False).squeeze(0)
        weight = torch.view_as_complex(torch.stack([filter_real, filter_imag], dim=-1))  # (1, h, w)
        weight = weight.expand(c, -1, -1)  # 扩展至输入通道数 (c, h, w)

        # --- 频域处理 --- #
        x_fre = torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1), norm='ortho'))
        x_fre_low = torch.mul(x_fre, mask_low) * weight     # 源码weight加在低频
        x_fre_high = torch.mul(x_fre, mask_high)
        x_fre_new = x_fre_low + x_fre_high
        x_out = torch.fft.ifft2(torch.fft.ifftshift(x_fre_new, dim=(-2, -1))).real
        return x_out  # (b, c, h, w)

class FSA(nn.Module):             #FSA-SS2D
    def __init__(self, c1, c2, ratio=10,ss2d_d_state=16, ss2d_ssm_ratio=2.0, ss2d_dt_rank="auto"):
        super().__init__()
        self.agf = Adaptive_global_filter(ratio=ratio)
        self.c =int(c2 * 0.5)
        self.sa = SpatialAttention(self.c, self.c)
        self.ss2d = SS2D(
            d_model=self.c,
            d_state=ss2d_d_state,
            ssm_ratio=ss2d_ssm_ratio,
            dt_rank=ss2d_dt_rank,
            forward_type="v3",      # 或其他你需要的变体
            channel_first=True,    # 保持和输入一致
            # 如果你希望在 SS2D 内部用 DWConv，可传 d_conv=3 等参数
        )

    def forward(self, x):
        return self.agf(x) + self.sa(x) + self.ss2d(x)# (b, c, h, w)

class MFFI(nn.Module):         # MEA 3*5  多阶段空间-频域注意力  Multi-stage spatial-frequency attention 
    def __init__(self, c1, c2, n=1, scale=1, e=0.5):
        super(MFFI, self).__init__()

        self.c = int(c2 * e)  # hidden channels
        self.mid = int(self.c * scale)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(self.c + self.mid * (n + 1), c2, 1)
        self.cv4 = Conv(self.mid, self.mid, 1)
        self.fsa = FSA(c1, c2)

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y[-1] = self.fsa(y[-1])
        y.append(self.cv4(y[-1]))
        return self.cv2(torch.cat(y, 1))


class MSHAF(nn.Module):      # Multi-Scale Hybrid Attention Fusion  通道/空间
    def __init__(self, c1, c2, c3, mid_channels=64, local_k=3):
        """
        c1, c2, c3: 三个尺度的通道数
        mid_channels: 通道注意力中间通道 (默认 64)
        local_k: 局部池化窗口大小 (默认 3)
        """
        super().__init__()
        total = c1 + c2 + c3

        # 全局与局部池化分支
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.local_pool  = nn.AdaptiveAvgPool2d(local_k)

        # 通道注意力 MLP (融合全局+局部信息)
        # 输出 3 个尺度的权重
        self.ca = nn.Sequential(
            nn.Conv2d(total * (1 + local_k**2), mid_channels, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 3, 1, bias=True),
        )

        # 空间注意力 (CBAM 风格)
        self.sa = nn.Sequential(
            nn.Conv2d(3, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

        # 融合后再投影：仅做 1/1 和 1/2 下采样，避免过度丢小目标
        self.fuse_conv1 = nn.Sequential(
            nn.Conv2d(total, c1, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(c1),
            nn.ReLU(True),
        )
        self.fuse_conv2 = nn.Sequential(
            nn.Conv2d(total, c2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(c2),
            nn.ReLU(True),
        )
        self.fuse_conv3 = nn.Sequential(
            nn.Conv2d(total, c3, kernel_size=3, stride=4, padding=1),
            nn.InstanceNorm2d(c3),
            nn.ReLU(True),
        )
        # 不再使用原 fuse_conv3；如果需要更小可自行添加

    def forward(self, x1, x2, x3):
        # x1:[B,c1,H,W], x2:[B,c2,H/2,W/2], x3:[B,c3,H/4,W/4]
        B, _, H, W = x1.shape

        # —— 1. 通道注意力部分 —— 
        # 1.1 全局池化
        xa = self.global_pool(x1)  # [B,c1,1,1]
        xb = self.global_pool(x2)  # [B,c2,1,1]
        xc = self.global_pool(x3)  # [B,c3,1,1]

        # 1.2 局部池化并拉直
        la = self.local_pool(x1).view(B, -1, 1, 1)  # [B, c1*k^2,1,1]
        lb = self.local_pool(x2).view(B, -1, 1, 1)
        lc = self.local_pool(x3).view(B, -1, 1, 1)

        # 1.3 拼接所有池化特征
        fea = torch.cat([xa, xb, xc, la, lb, lc], dim=1)  # [B, total*(1+k^2),1,1]
        attn = self.ca(fea)                                # [B,3,1,1]
        w1, w2, w3 = torch.chunk(attn, 3, dim=1)           # 每个尺度的标量权重

        # 1.4 按通道注意力加权
        y1 = x1 * w1
        y2 = x2 * w2
        y3 = x3 * w3

        # 1.5 将注意力权重图（3,1,1）也做空间注意力
        sa_map = self.sa(attn)      # [B,1, H?, W?]  这里为了简单假设会自动 broadcast

        # —— 2. 多尺度特征对齐与融合 —— 
        # 双线性上采样保留更多细节
        u2 = F.interpolate(y2, size=(H, W), mode='bilinear', align_corners=False)
        u3 = F.interpolate(y3, size=(H, W), mode='bilinear', align_corners=False)
        fuse = torch.cat([y1, u2, u3], dim=1)        # [B, total, H, W]
        fuse = fuse * sa_map                         # 空间注意力加权

        # —— 3. 融合后再投影到各尺度 —— 
        out1 = self.fuse_conv1(fuse)                 # [B,c1,H,W]
        out2 = self.fuse_conv2(fuse)                 # [B,c2,H/2,W/2]
        out3 = self.fuse_conv3(fuse)                 # [B,c2,H/4,W/4]
        # 如需 1/4，亦可在此添加 fuse_conv3

        return out1, out2, out3


class MRFMF(nn.Module):  # multi-receptive field Modulation fusion
    def __init__(self, dim, height=3, reduction=4, local_k=3):
        super(MRFMF, self).__init__()
        self.height = height
        d = max(dim // reduction, 4)
        self.local_k = local_k

        self.filters = nn.ModuleList([
            # 5×5 卷积，padding=2 保持输入尺寸
            nn.Conv2d(dim, dim, kernel_size=5, padding=2, bias=False),
            # 7×7 卷积，padding=3 保持输入尺寸
            nn.Conv2d(dim, dim, kernel_size=7, padding=3, bias=False),
            # 再一个 5×5 卷积（可以保留原来的空洞也改成同核大小）
            nn.Conv2d(dim, dim, kernel_size=5, padding=4, dilation=2, bias=False),
        ])

        self.local_pool = nn.AdaptiveAvgPool2d((local_k, local_k))

        self.mlp = nn.Sequential(
            nn.Conv2d(dim, d, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(d, dim * height * (local_k ** 2), 1, bias=False),
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, data):
        """
        x1, x2: [B, C, H, W] 两个输入特征图
        返回:   [B, C, H, W] 融合输出
        """
        x1, x2 = data
        B, C, H, W = x1.shape

        # Step 1: 融合输入特征
        raw = x1 + x2 # 可选其他策略

        # Step 2: 形态学滤波生成多个分支特征
        feats = [filt(raw) for filt in self.filters]
        feats = torch.stack(feats, dim=1)  # [B, height, C, H, W]

        # Step 3: 多分块池化生成注意力
        pooled = torch.sum(feats, dim=1)                   # [B, C, H, W]
        pooled = nn.AdaptiveAvgPool2d(1)(pooled)           # [B, C, 1, 1]  
        attn = self.mlp(pooled)
        attn = attn.view(B, self.height, C, self.local_k, self.local_k)
        # pooled = self.local_pool(torch.sum(feats, dim=1))  # [B, C, k, k]
        # attn = self.mlp(pooled).view(B, self.height, C, self.local_k, self.local_k)
        # attn = self.softmax(attn)

        # Step 4: 上采样注意力权重
        attn = attn.view(B * self.height * C, 1, self.local_k, self.local_k)
        attn = F.interpolate(attn, size=(H, W), mode='bilinear', align_corners=False)
        attn = attn.view(B, self.height, C, H, W)

        # Step 5: 分支特征加权求和
        out = torch.sum(feats * attn, dim=1)  # [B, C, H, W]

        # Step 6: 融合原始输入作为残差（防止目标信息丢失）
        out = out + raw

        return out


class PAFPN(nn.Module):      #源码
    def __init__(
        self,
        depth=1.0,
        width=1.0,
        in_features=("dark3", "dark4", "dark5"),
        in_channels=[256, 512, 1024],
        MSAAM_channels = [128, 256, 512],
        fpn_channels = [128, 256, 512],
        depthwise=False,
        act="silu",
    ):
        super().__init__()
        self.backbone = SFnet(depth, width, depthwise=depthwise, act=act)
        self.att = MSHAF(c1=MSAAM_channels[0],c2=MSAAM_channels[1],c3=MSAAM_channels[2])
        self.M3_p4 = MFFI(int(2 * in_channels[1] * width), int(in_channels[1] * width))
        self.M3_p3 = MFFI(int(2 * in_channels[0] * width), int(in_channels[0] * width))
        self.M3_n3 = MFFI(int(2 * in_channels[0] * width), int(in_channels[1] * width))
        self.M3_n4 = MFFI(int(2 * in_channels[1] * width), int(in_channels[2] * width))

        # MFM
        self.M3_p4_1 = MFFI(int(in_channels[1] * width), int(in_channels[1] * width))
        self.M3_p3_1 = MFFI(int(in_channels[0] * width), int(in_channels[0] * width))
        self.M3_n3_1 = MFFI(int(in_channels[0] * width), int(in_channels[1] * width))
        self.M3_n4_1 = MFFI(int(in_channels[1] * width), int(in_channels[2] * width))
        self.MF0 = MRFMF(fpn_channels[0])
        self.MF1 = MRFMF(fpn_channels[1])        
        self.MF2 = MRFMF(fpn_channels[2])        
        # MFM
        self.in_features = in_features
        self.in_channels = in_channels
        self
        Conv = DWConv if depthwise else BaseConv

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(
            int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act
        )
        
        self.C3_p4 = CSPLayer(
            int(in_channels[1] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )  # cat

        self.reduce_conv1 = BaseConv(
            int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act
        )


        self.C3_p3 = CSPLayer(
            int(in_channels[0] * width),
            int(in_channels[0] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # bottom-up conv
        self.bu_conv2 = Conv(
            int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act
        )


        self.C3_n3 = CSPLayer(
            int( in_channels[0] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # bottom-up conv
        self.bu_conv1 = Conv(
            int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act
        )
        self.C3_n4 = CSPLayer(
            int( in_channels[1] * width),
            int(in_channels[2] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        #MSHAF
        self.hff_p0 = CSCF(dim=int(fpn_channels[1] * width))  # 用于 pan_out2 和 x2 的融合  128
        self.hff_p1 = CSCF(dim=int(fpn_channels[2] * width))  # 用于 pan_out1 和 x1 的融合  256
        self.hff_p2 = CSCF(dim=int(fpn_channels[2] * width))  # 用于 pan_out0 和 x0 的融合  512
        #MSHAF
    
    def init_weights(self, pretrained=None):
        if pretrained is not None:
            print(f"[SFnet] Loading pretrained weights from: {pretrained}")
            # 示例加载方式：适配你自己的模型结构
            state_dict = torch.load(pretrained, map_location='cpu')
            if 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            self.load_state_dict(state_dict, strict=False)
        else:
            print("[SFnet] No pretrained weights provided. Using default init.")
            # 可以使用默认初始化方法，如 kaiming
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def forward(self, input):
        """
        Args:
            inputs: input images.

        Returns:
            Tuple[Tensor]: FPN feature.
        """

        out_features = self.backbone(input)
        features = [out_features[f] for f in self.in_features]
        [x2, x1, x0] = features              # 1 128 80 80 (8倍) \ 1 256 40 40 (16倍) \  1 512 20 20  (32倍)

        M_out2, M_out1, M_out0 = self.att(x2, x1, x0)

        fpn_out0 = self.lateral_conv0(M_out0)  # 1024->512/32   1 256 20 20
        f_out0 = self.upsample(fpn_out0)  # 512/16  1 256 40 40 
        f_out0 = self.hff_p1([f_out0, M_out1])

        f_out0 = self.C3_p4(f_out0)  # 1024->512/16     1 256 40 40

        fpn_out1 = self.reduce_conv1(f_out0)  # 512->256/16   1 128 40 40 
        f_out1 = self.upsample(fpn_out1)  # 256/8        1 128 80 80
        f_out1 = self.hff_p0([f_out1, M_out2])
        pan_out2 = self.C3_p3(f_out1)  # 512->256/8    1 128  80 80 

        p_out1 = self.bu_conv2(pan_out2)  # 256->256/16    1 128 40 40 
        p_out1 = self.hff_p0([p_out1, fpn_out1])
        pan_out1 = self.C3_n3(p_out1)  # 512->512/16    1 256 40 40

        p_out0 = self.bu_conv1(pan_out1)  # 512->512/32   1 256 20 20 
        p_out0 = self.hff_p1([p_out0, fpn_out0])
        pan_out0 = self.C3_n4(p_out0)  # 1024->1024/32  1 512 20 20

        outputs = (pan_out2, pan_out1, pan_out0)
        return outputs

from .swin_transfomer import SwinTransformer
class YOLOPAFPN_Swin(nn.Module):
    """
    YOLOv3 model. Darknet 53 is the default backbone of this model.
    """

    def __init__(
        self,
        width=1,
        depth = 1,
        swin_width=1,
        in_features=(3,4,5),
        in_channels=[512, 1024, 2048],
        out_channels=[256, 512, 1024],
        swin_depth=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        base_dim=96,
        depthwise=False,
        act="relu",
        pretrain_img_size=224,
        ape = False,
        window_size = 7,
    ):
        super().__init__()
        self.backbone = SwinTransformer(out_indices=in_features,depths=swin_depth,num_heads=num_heads,
                                        embed_dim=base_dim,pretrain_img_size=pretrain_img_size,ape=ape,window_size=window_size)
        self.in_features = in_features
        self.in_channels = in_channels
        Conv = DWConv if depthwise else BaseConv

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        # self.lateral_conv0 = BaseConv(
        #     int(in_channels[2] * width), int(out_channels[1] * width), 1, 1, act=act
        # )
        self.lateral_conv0 = BaseConv(
            int(in_channels[2] * swin_width), int(out_channels[1] * width), 1, 1, act=act
        )
        self.C3_p4 = CSPLayer(
            #int(2 * out_channels[1] * width),
            int(in_channels[1] + out_channels[1] * width),
            int(out_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )  # cat

        self.reduce_conv1 = BaseConv(
            int(out_channels[1] * width), int(out_channels[0] * width), 1, 1, act=act
        )
        self.C3_p3 = CSPLayer(
            #int(2 * out_channels[0] * width),
            int(in_channels[0]  + out_channels[0] * width),
            int(out_channels[0] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # bottom-up conv
        self.bu_conv2 = Conv(
            int(out_channels[0] * width), int(out_channels[0] * width), 3, 2, act=act
        )
        self.C3_n3 = CSPLayer(
            int(2 * out_channels[0] * width),
            int(out_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # bottom-up conv
        self.bu_conv1 = Conv(
            int(out_channels[1] * width), int(out_channels[1] * width), 3, 2, act=act
        )
        self.C3_n4 = CSPLayer(
            int(2 * out_channels[1] * width),
            int(out_channels[2] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

    def forward(self, input):
        """
        Args:
            inputs: input images.

        Returns:
            Tuple[Tensor]: FPN feature.
        """

        #  backbone
        out_features = self.backbone(input)
        features = [out_features[f] for f in self.in_features]
        [x2, x1, x0] = features

        fpn_out0 = self.lateral_conv0(x0)  # 2048->512/32
        f_out0 = self.upsample(fpn_out0)  # 512/16
        f_out0 = torch.cat([f_out0, x1], 1)  # 512->1024/16
        f_out0 = self.C3_p4(f_out0)  # 1536->512/16

        fpn_out1 = self.reduce_conv1(f_out0)  # 512->256/16
        f_out1 = self.upsample(fpn_out1)  # 256/8
        f_out1 = torch.cat([f_out1, x2], 1)  # 256->512/8
        pan_out2 = self.C3_p3(f_out1)  # 768->256/8

        p_out1 = self.bu_conv2(pan_out2)  # 256->256/16
        p_out1 = torch.cat([p_out1, fpn_out1], 1)  # 256->512/16
        pan_out1 = self.C3_n3(p_out1)  # 512->512/16

        p_out0 = self.bu_conv1(pan_out1)  # 512->512/32
        p_out0 = torch.cat([p_out0, fpn_out0], 1)  # 512->1024/32
        pan_out0 = self.C3_n4(p_out0)  # 1024->1024/32

        outputs = (pan_out2, pan_out1, pan_out0)
        return outputs
