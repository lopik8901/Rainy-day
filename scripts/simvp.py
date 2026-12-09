# SimVP (gSTA variant), ported from OpenSTL.
#
# Source: https://github.com/chengtan9907/OpenSTL (branch OpenSTL-Lightning), files
#   openstl/models/simvp_model.py, openstl/modules/simvp_modules.py, openstl/modules/layers/van.py
# Copyright the OpenSTL contributors. Licensed under the Apache License, Version 2.0;
# a copy is in scripts/LICENSE-OpenSTL.
# Paper: Tan et al., "SimVP: Towards Simple yet Powerful Spatiotemporal Predictive Learning",
#   https://arxiv.org/abs/2211.12509
#
# Changes from the original, made for this project:
#   - Only the default 'gSTA' translator is kept; the other model_type branches and their timm /
#     layer dependencies are removed.
#   - timm's DropPath and trunc_normal_ are replaced by a local DropPath and torch.nn.init.trunc_normal_.
#   - Unused arguments (**kwargs, input_resolution, layer_i, attn_shortcut options) are dropped.
#   - out_ch: the readout may give a different number of channels per frame than the input has
#     (train.py's prob option). Left at None the model is the original, so older checkpoints load as before.
# Layer structure, initialisation and default hyper-parameters are otherwise unchanged.
import math

import torch
from torch import nn


class DropPath(nn.Module):
    """Stochastic depth: drop the whole residual branch for a random subset of samples (training only)."""

    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        return x * x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep) / keep


def _init_weights(m):
    if isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, upsampling=False):
        super().__init__()
        if upsampling:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 4, kernel_size=kernel_size, stride=1, padding=padding),
                nn.PixelShuffle(2))
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.SiLU()
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ConvSC(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=3, downsampling=False, upsampling=False):
        super().__init__()
        stride = 2 if downsampling else 1
        self.conv = BasicConv2d(C_in, C_out, kernel_size=kernel_size, stride=stride,
                                upsampling=upsampling, padding=(kernel_size - stride + 1) // 2)

    def forward(self, x):
        return self.conv(x)


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class MixMlp(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, in_features, 1)
        self.drop = nn.Dropout(drop)
        self.apply(_init_weights)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.dwconv(self.fc1(x))))))


class AttentionModule(nn.Module):
    """Large Kernel Attention for SimVP"""

    def __init__(self, dim, kernel_size, dilation=3):
        super().__init__()
        d_k = 2 * dilation - 1
        d_p = (d_k - 1) // 2
        dd_k = kernel_size // dilation + ((kernel_size // dilation) % 2 - 1)
        dd_p = dilation * (dd_k - 1) // 2
        self.conv0 = nn.Conv2d(dim, dim, d_k, padding=d_p, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, dd_k, stride=1, padding=dd_p, groups=dim, dilation=dilation)
        self.conv1 = nn.Conv2d(dim, 2 * dim, 1)

    def forward(self, x):
        f_g = self.conv1(self.conv_spatial(self.conv0(x)))
        f_x, g_x = torch.split(f_g, f_g.shape[1] // 2, dim=1)
        return torch.sigmoid(g_x) * f_x


class SpatialAttention(nn.Module):
    """A Spatial Attention block for SimVP"""

    def __init__(self, d_model, kernel_size=21):
        super().__init__()
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = AttentionModule(d_model, kernel_size)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        return x + self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x))))


class GASubBlock(nn.Module):
    """A GABlock (gSTA) for SimVP"""

    def __init__(self, dim, kernel_size=21, mlp_ratio=4.0, drop=0.0, drop_path=0.1, init_value=1e-2, act_layer=nn.GELU):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = SpatialAttention(dim, kernel_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = MixMlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.layer_scale_1 = nn.Parameter(init_value * torch.ones(dim), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(init_value * torch.ones(dim), requires_grad=True)
        self.apply(_init_weights)

    def forward(self, x):
        x = x + self.drop_path(self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x)))
        return x


class MetaBlock(nn.Module):
    """The hidden Translator of MetaFormer for SimVP"""

    def __init__(self, in_channels, out_channels, mlp_ratio=8.0, drop=0.0, drop_path=0.0):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.block = GASubBlock(in_channels, kernel_size=21, mlp_ratio=mlp_ratio, drop=drop,
                                drop_path=drop_path, act_layer=nn.GELU)
        if in_channels != out_channels:
            self.reduction = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        z = self.block(x)
        return z if self.in_channels == self.out_channels else self.reduction(z)


class MidMetaNet(nn.Module):
    """The hidden Translator of MetaFormer for SimVP"""

    def __init__(self, channel_in, channel_hid, N2, mlp_ratio=4.0, drop=0.0, drop_path=0.1):
        super().__init__()
        assert N2 >= 2 and mlp_ratio > 1
        self.N2 = N2
        dpr = [x.item() for x in torch.linspace(1e-2, drop_path, N2)]  # stochastic depth decay rule
        layers = [MetaBlock(channel_in, channel_hid, mlp_ratio, drop, drop_path=dpr[0])]
        layers += [MetaBlock(channel_hid, channel_hid, mlp_ratio, drop, drop_path=dpr[i]) for i in range(1, N2 - 1)]
        layers.append(MetaBlock(channel_hid, channel_in, mlp_ratio, drop, drop_path=drop_path))
        self.enc = nn.Sequential(*layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        return self.enc(x.reshape(B, T * C, H, W)).reshape(B, T, C, H, W)


def sampling_generator(N, reverse=False):
    samplings = [False, True] * (N // 2)
    return list(reversed(samplings[:N])) if reverse else samplings[:N]


class Encoder(nn.Module):
    def __init__(self, C_in, C_hid, N_S, spatio_kernel):
        super().__init__()
        samplings = sampling_generator(N_S)
        self.enc = nn.Sequential(ConvSC(C_in, C_hid, spatio_kernel, downsampling=samplings[0]),
                                 *[ConvSC(C_hid, C_hid, spatio_kernel, downsampling=s) for s in samplings[1:]])

    def forward(self, x):
        enc1 = self.enc[0](x)
        latent = enc1
        for layer in self.enc[1:]:
            latent = layer(latent)
        return latent, enc1


class Decoder(nn.Module):
    def __init__(self, C_hid, C_out, N_S, spatio_kernel):
        super().__init__()
        samplings = sampling_generator(N_S, reverse=True)
        self.dec = nn.Sequential(*[ConvSC(C_hid, C_hid, spatio_kernel, upsampling=s) for s in samplings])
        self.readout = nn.Conv2d(C_hid, C_out, 1)

    def forward(self, hid, enc1):
        for layer in self.dec[:-1]:
            hid = layer(hid)
        return self.readout(self.dec[-1](hid + enc1))


class SimVP_Model(nn.Module):
    """SimVP: input [B, T, C, H, W] -> output of the same shape (T predicted frames), or with out_ch channels."""

    def __init__(self, in_shape, hid_S=16, hid_T=256, N_S=4, N_T=4, mlp_ratio=8.0, drop=0.0, drop_path=0.0,
                 spatio_kernel_enc=3, spatio_kernel_dec=3, out_ch=None):
        super().__init__()
        T, C, H, W = in_shape
        self.enc = Encoder(C, hid_S, N_S, spatio_kernel_enc)
        self.dec = Decoder(hid_S, out_ch or C, N_S, spatio_kernel_dec)
        self.hid = MidMetaNet(T * hid_S, hid_T, N_T, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)

    def forward(self, x_raw):
        B, T, C, H, W = x_raw.shape
        embed, skip = self.enc(x_raw.view(B * T, C, H, W))
        _, C_, H_, W_ = embed.shape
        hid = self.hid(embed.view(B, T, C_, H_, W_)).reshape(B * T, C_, H_, W_)
        return self.dec(hid, skip).reshape(B, T, -1, H, W)
