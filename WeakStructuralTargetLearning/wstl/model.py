import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict


class ConvBlock(nn.Module):
    def __init__(self, n_stages, n_filters_in, n_filters_out, normalization='none'):
        super(ConvBlock, self).__init__()

        ops = []
        for i in range(n_stages):
            if i==0:
                input_channel = n_filters_in
            else:
                input_channel = n_filters_out

            ops.append(nn.Conv3d(input_channel, n_filters_out, 3, padding=1))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            elif normalization != 'none':
                assert False
            ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class TaskAdaptiveConvBlock(nn.Module):
    def __init__(self, n_stages, n_filters_in, n_filters_out, normalization='none'):
        super().__init__()
        self.n_stages = n_stages
        self.shared_ops = nn.ModuleList()

        self.region_alpha = nn.Parameter(torch.zeros(n_stages))
        self.shape_alpha = nn.Parameter(torch.zeros(n_stages))

        for i in range(n_stages):
            input_channel = n_filters_in if i == 0 else n_filters_out

            ops = [nn.Conv3d(input_channel, n_filters_out, 3, padding=1)]
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            elif normalization != 'none':
                assert False
            ops.append(nn.ReLU(inplace=True))
            self.shared_ops.append(nn.Sequential(*ops))

    def forward(self, x):
        feats = []

        for op in self.shared_ops:
            x = op(x)
            feats.append(x)

        region_weight = torch.softmax(self.region_alpha, dim=0)
        shape_weight = torch.softmax(self.shape_alpha, dim=0)

        region_feat = sum(w * feat for w, feat in zip(region_weight, feats))
        shape_feat = sum(w * feat for w, feat in zip(shape_weight, feats))

        return x, region_feat, shape_feat


class DownsamplingConvBlock(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none'):
        super(DownsamplingConvBlock, self).__init__()

        ops = []
        if normalization != 'none':
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            else:
                assert False
        else:
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))

        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class Upsampling_function(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none', mode_upsampling = 1):
        super(Upsampling_function, self).__init__()

        ops = []
        if mode_upsampling == 0:
            ops.append(nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
        if mode_upsampling == 1:
            ops.append(nn.Upsample(scale_factor=stride, mode="trilinear", align_corners=True))
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, kernel_size=3, padding=1))
        elif mode_upsampling == 2:
            ops.append(nn.Upsample(scale_factor=stride, mode="nearest"))
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, kernel_size=3, padding=1))

        if normalization == 'batchnorm':
            ops.append(nn.BatchNorm3d(n_filters_out))
        elif normalization == 'groupnorm':
            ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
        elif normalization == 'instancenorm':
            ops.append(nn.InstanceNorm3d(n_filters_out))
        elif normalization != 'none':
            assert False
        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class Encoder(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, n_filters=16, normalization='none', has_dropout=False, has_residual=False):
        super(Encoder, self).__init__()
        self.has_dropout = has_dropout

        self.block_one = TaskAdaptiveConvBlock(1, n_channels, n_filters, normalization=normalization)
        self.block_one_dw = DownsamplingConvBlock(n_filters, 2 * n_filters, normalization=normalization)

        self.block_two = TaskAdaptiveConvBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_two_dw = DownsamplingConvBlock(n_filters * 2, n_filters * 4, normalization=normalization)

        self.block_three = TaskAdaptiveConvBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_three_dw = DownsamplingConvBlock(n_filters * 4, n_filters * 8, normalization=normalization)

        self.block_four = TaskAdaptiveConvBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_four_dw = DownsamplingConvBlock(n_filters * 8, n_filters * 16, normalization=normalization)

        self.block_five = TaskAdaptiveConvBlock(3, n_filters * 16, n_filters * 16, normalization=normalization)

    def forward(self, input):
        x1, r1, s1 = self.block_one(input)
        x1_dw = self.block_one_dw(x1)

        x2, r2, s2 = self.block_two(x1_dw)
        x2_dw = self.block_two_dw(x2)

        x3, r3, s3 = self.block_three(x2_dw)
        x3_dw = self.block_three_dw(x3)

        x4, r4, s4 = self.block_four(x3_dw)
        x4_dw = self.block_four_dw(x4)

        x5, r5, s5 = self.block_five(x4_dw)

        return [x1, x2, x3, x4, x5], [r1, r2, r3, r4, r5], [s1, s2, s3, s4, s5]


class MultiLevelRuleHead(nn.Module):
    def __init__(self, in_channels: List[int], shape_classes: int = 4):
        super().__init__()
        self.num_levels = len(in_channels)
        self.region_heads = nn.ModuleList([nn.Conv3d(c, 1, kernel_size=1, bias=True) for c in in_channels])
        self.shape_heads = nn.ModuleList([nn.Conv3d(c, shape_classes, kernel_size=1, bias=True) for c in in_channels])

        self.region_level_alpha = nn.Parameter(torch.zeros(self.num_levels))
        self.shape_level_alpha = nn.Parameter(torch.zeros(self.num_levels))

    def forward(self, region_feats: List[torch.Tensor], shape_feats: List[torch.Tensor], out_size: Tuple[int, int, int] = None):
        assert len(region_feats) == self.num_levels
        assert len(shape_feats) == self.num_levels
        if out_size is None:
            out_size = region_feats[-1].shape[2:]

        region_preds, shape_preds = [], []
        for r_feat, s_feat, r_head, s_head in zip(region_feats, shape_feats, self.region_heads, self.shape_heads):
            r_pred = r_head(r_feat)
            s_pred = s_head(s_feat)

            if r_pred.shape[2:] != out_size:
                r_pred = F.interpolate(r_pred, size=out_size, mode="trilinear", align_corners=False)
            if s_pred.shape[2:] != out_size:
                s_pred = F.interpolate(s_pred, size=out_size, mode="trilinear", align_corners=False)

            region_preds.append(r_pred)
            shape_preds.append(s_pred)

        region_stack = torch.stack(region_preds, dim=1)  # (B,L,1,D,H,W)
        shape_stack = torch.stack(shape_preds, dim=1)    # (B,L,C,D,H,W)

        region_w = torch.softmax(self.region_level_alpha, dim=0).view(1, self.num_levels, 1, 1, 1, 1)
        shape_w = torch.softmax(self.shape_level_alpha, dim=0).view(1, self.num_levels, 1, 1, 1, 1)

        region_ratio_pred = (region_stack * region_w).sum(dim=1)
        region_shape_logits = (shape_stack * shape_w).sum(dim=1)
        #region_ratio_pred = (region_stack).mean(dim=1)
        #region_shape_logits = (shape_stack).mean(dim=1)

        return region_ratio_pred, region_shape_logits


class SkipRefineHead(nn.Module):
    def __init__(self, in_ch: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma_r = nn.Parameter(torch.zeros(1, in_ch, 1, 1, 1))
        self.gamma_s = nn.Parameter(torch.zeros(1, in_ch, 1, 1, 1))
        self.beta_r = nn.Parameter(torch.zeros(1, in_ch, 1, 1, 1))
        self.beta_s = nn.Parameter(torch.zeros(1, in_ch, 1, 1, 1))

    def norm(self, x):
        mean = x.mean(dim=(2, 3, 4), keepdim=True)
        var = x.var(dim=(2, 3, 4), keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps)

    def forward(self, x: torch.Tensor, r: torch.Tensor, s: torch.Tensor):
        x_norm = self.norm(x)

        r_stat = torch.tanh(F.adaptive_avg_pool3d(r, 1))
        s_stat = torch.tanh(F.adaptive_avg_pool3d(s, 1))

        scale = self.gamma_r * r_stat + self.gamma_s * s_stat
        shift = self.beta_r * r_stat + self.beta_s * s_stat

        return x + x_norm * scale + shift


class Decoder(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, n_filters=16, normalization='none', has_dropout=False, has_residual=False, up_type=0):
        super(Decoder, self).__init__()
        convBlock = ConvBlock if not has_residual else ResidualConvBlock
        self.has_dropout = has_dropout

        self.skip_refine1 = SkipRefineHead(n_filters)
        self.skip_refine2 = SkipRefineHead(n_filters * 2)
        self.skip_refine3 = SkipRefineHead(n_filters * 4)
        self.skip_refine4 = SkipRefineHead(n_filters * 8)
        self.skip_refine5 = SkipRefineHead(n_filters * 16)

        self.block_five_up  = Upsampling_function(n_filters * 16, n_filters * 8, stride=2, normalization=normalization, mode_upsampling=up_type)
        self.block_six      = convBlock(3, n_filters * 16, n_filters * 8, normalization=normalization)
        self.block_six_up   = Upsampling_function(n_filters * 8, n_filters * 4, normalization=normalization, mode_upsampling=up_type)
        self.block_seven    = convBlock(3, n_filters * 8, n_filters * 4, normalization=normalization)
        self.block_seven_up = Upsampling_function(n_filters * 4, n_filters * 2, normalization=normalization, mode_upsampling=up_type)
        self.block_eight    = convBlock(2, n_filters * 4, n_filters * 2, normalization=normalization)
        self.block_eight_up = Upsampling_function(n_filters * 2, n_filters, normalization=normalization, mode_upsampling=up_type)
        self.block_nine     = convBlock(1, n_filters * 2, n_filters, normalization=normalization)
        self.out_seg        = nn.Conv3d(n_filters, n_classes, 1, padding=0)

        self.dropout = nn.Dropout3d(p=0.5, inplace=False)

    def maybe_dropout(self, x):
        if self.training and torch.rand(1, device=x.device).item() < 0.5:
            return self.dropout(x)
        return x

    def forward(self, features, rule_feats=None, drop=False):
        x1, x2, x3, x4, x5 = features
        r_feats, b_feats = rule_feats
        r1, r2, r3, r4, r5 = r_feats
        s1, s2, s3, s4, s5 = b_feats

        s1 = self.skip_refine1(x1, r1, s1)
        s2 = self.skip_refine2(x2, r2, s2)
        s3 = self.skip_refine3(x3, r3, s3)
        s4 = self.skip_refine4(x4, r4, s4)
        s5 = self.skip_refine5(x5, r5, s5)

        if self.has_dropout and drop:
            s1 = self.maybe_dropout(s1)
            s2 = self.maybe_dropout(s2)
            s3 = self.maybe_dropout(s3)
            s4 = self.maybe_dropout(s4)
            s5 = self.maybe_dropout(s5)

        x5_up = self.block_five_up(s5)
        x6 = self.block_six(torch.cat([x5_up, s4], dim=1))
        x6_up = self.block_six_up(x6)
        x7 = self.block_seven(torch.cat([x6_up, s3], dim=1))
        x7_up = self.block_seven_up(x7)
        x8 = self.block_eight(torch.cat([x7_up, s2], dim=1))
        x8_up = self.block_eight_up(x8)
        x9 = self.block_nine(torch.cat([x8_up, s1], dim=1))
        out = self.out_seg(x9)
        return out        



class VNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, n_filters=16, normalization='none', has_dropout=False, has_residual=False):
        super(VNet, self).__init__()
        self.encoder = Encoder(n_channels, n_classes, n_filters, normalization, has_dropout, has_residual)
        self.decoder = Decoder(n_channels, n_classes, n_filters, normalization, has_dropout, has_residual, 0)
        self.rule_head = MultiLevelRuleHead(in_channels=[n_filters, n_filters * 2, n_filters * 4, n_filters * 8, n_filters * 16], shape_classes=4)

    def forward(self, x, return_rule_out: bool = False):
        feats, region_feats, shape_feats = self.encoder(x)
        out = self.decoder(feats, rule_feats=(region_feats, shape_feats), drop=return_rule_out)

        if return_rule_out:
            region_ratio_pred, region_shape_logits = self.rule_head(region_feats, shape_feats, out_size=feats[-1].shape[2:])
            return out, region_ratio_pred, region_shape_logits

        return out