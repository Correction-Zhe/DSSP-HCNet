"""DSSP-HCNet model definition.

Paper title:
    DSSP-HCNet: Dynamic-Scale Stripe-Prior-Guided Hierarchical
    Column-to-Local Correction for Infrared Image Restoration

Architecture overview:
    input x (B, 1, H, W)
      -> HierarchicalColumnToLocalStage x C
           -> DSSP: dynamic-scale stripe-prior extraction
           -> MSCC_RWCA: stripe-prior-guided column residual correction
           -> ShallowResidualRefinementHead: local residual refinement
      -> restored image (B, 1, H, W)

The public API follows the paper terminology.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSSP(nn.Module):
    """Dynamic-Scale Stripe Prior module.

    DSSP extracts a stripe-prior map from multiple horizontal receptive fields
    and adaptively fuses scale-specific responses.
    """

    def __init__(self, in_channels=1, hidden_channels=24, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        self.base_channels = hidden_channels // 2

        self.scale_encoders = nn.ModuleList()
        for i in range(num_scales):
            kernel_width = 7 + 4 * i
            self.scale_encoders.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        self.base_channels,
                        kernel_size=(1, kernel_width),
                        padding=(0, kernel_width // 2),
                        groups=in_channels,
                    ),
                    nn.Conv2d(self.base_channels, self.base_channels, 1),
                    nn.GELU(),
                    nn.Conv2d(self.base_channels, self.base_channels, (1, 3), padding=(0, 1)),
                    nn.GELU(),
                )
            )

        self.cross_scale_interaction = nn.ModuleList()
        for _ in range(num_scales - 1):
            self.cross_scale_interaction.append(
                nn.Sequential(
                    nn.Conv2d(self.base_channels * 2, self.base_channels, 1),
                    nn.GroupNorm(max(1, self.base_channels // 4), self.base_channels),
                    nn.GELU(),
                    nn.Conv2d(
                        self.base_channels,
                        self.base_channels,
                        3,
                        padding=1,
                        groups=max(1, self.base_channels // 4),
                    ),
                    nn.Conv2d(self.base_channels, self.base_channels, 1),
                    nn.Sigmoid(),
                )
            )

        self.kernel_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.base_channels * num_scales, self.base_channels, 1),
            nn.GELU(),
            nn.Conv2d(self.base_channels, num_scales, 1),
            nn.Softmax(dim=1),
        )

        self.stripe_recalibration = nn.Sequential(
            nn.Conv2d(self.base_channels * num_scales, self.base_channels, 1),
            nn.GELU(),
            nn.Conv2d(self.base_channels, self.base_channels * num_scales, 1),
            nn.Sigmoid(),
        )

        self.feature_fusion = nn.Sequential(
            nn.Conv2d(self.base_channels * num_scales, self.base_channels * 2, 1),
            nn.GroupNorm(max(1, self.base_channels // 2), self.base_channels * 2),
            nn.GELU(),
            nn.Conv2d(
                self.base_channels * 2,
                self.base_channels * 2,
                3,
                padding=1,
                groups=max(1, self.base_channels // 2),
            ),
            nn.Conv2d(self.base_channels * 2, self.base_channels, 1),
            nn.GELU(),
            nn.Conv2d(self.base_channels, self.base_channels, 3, padding=1),
            nn.GELU(),
        )

        self.stripe_reconstructor = nn.Sequential(
            nn.Conv2d(self.base_channels, self.base_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.base_channels, self.base_channels // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.base_channels // 2, 1, 1),
        )

    def forward(self, x):
        _, _, _, width = x.shape
        scale_features = [encoder(x) for encoder in self.scale_encoders]

        enhanced_features = [scale_features[0]]
        for i in range(self.num_scales - 1):
            concat_feat = torch.cat([scale_features[i], scale_features[i + 1]], dim=1)
            gate = self.cross_scale_interaction[i](concat_feat)
            enhanced_features.append(scale_features[i + 1] * gate + scale_features[i + 1])

        all_features = torch.cat(enhanced_features, dim=1)
        scale_weights = self.kernel_generator(all_features)

        weighted_features = [
            enhanced_features[i] * scale_weights[:, i : i + 1, :, :]
            for i in range(self.num_scales)
        ]
        concat_weighted = torch.cat(weighted_features, dim=1)

        column_context = torch.mean(concat_weighted, dim=3, keepdim=True)
        stripe_attention = self.stripe_recalibration(column_context).expand(-1, -1, -1, width)
        recalibrated = concat_weighted * stripe_attention

        fused_feat = self.feature_fusion(recalibrated)
        return self.stripe_reconstructor(fused_feat)


class MSCC_RWCA(nn.Module):
    """MSCC-RWCA column residual correction module.

    MSCC denotes multi-scale column convolution features. RWCA denotes
    row-wise column attention, which assigns reliability weights along height
    before aggregating column evidence.
    """

    def __init__(self, channels=1):
        super().__init__()
        hidden_channels = 12

        self.input_projection = nn.Conv2d(channels, hidden_channels, 1)

        self.stripe_fusion = nn.Sequential(
            nn.Conv2d(hidden_channels + 1, hidden_channels, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.stripe_guide_strength = nn.Parameter(torch.tensor(0.1))

        self.col_proj = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 1),
            nn.BatchNorm2d(hidden_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.col_branch1 = nn.Conv2d(hidden_channels, hidden_channels // 2, (1, 3), padding=(0, 1))
        self.col_branch2 = nn.Conv2d(hidden_channels, hidden_channels // 2, (1, 5), padding=(0, 2))
        self.col_branch3 = nn.Conv2d(hidden_channels, hidden_channels // 2, (1, 7), padding=(0, 3))
        self.col_merge = nn.Sequential(
            nn.Conv2d(hidden_channels // 2 * 3, hidden_channels, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 16, 5, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),
        )

        self.self_calibration = nn.Sequential(
            nn.AvgPool2d(16, stride=16),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
        )

        self.stripe_residual_generator = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels // 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels // 2, channels, 1),
            nn.Tanh(),
        )

        self.rwca_weight_generator = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(hidden_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=(1, 7), padding=(0, 3)),
            nn.BatchNorm2d(hidden_channels // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels // 2, hidden_channels // 4, kernel_size=(1, 11), padding=(0, 5)),
            nn.BatchNorm2d(hidden_channels // 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels // 4, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self.base_residual_scale = nn.Parameter(torch.tensor(0.7))

    def forward(self, x, stripe_prior=None):
        _, _, height, _ = x.shape
        x_proj = self.input_projection(x)

        if stripe_prior is not None:
            fused_input = torch.cat([x_proj, stripe_prior], dim=1)
            stripe_guided = self.stripe_fusion(fused_input)
            guided_feat = x_proj + self.stripe_guide_strength * (stripe_guided - x_proj)
        else:
            guided_feat = x_proj

        col_proj = self.col_proj(guided_feat)
        branch1 = self.col_branch1(col_proj)
        branch2 = self.col_branch2(col_proj)
        branch3 = self.col_branch3(col_proj)
        col_feat = self.col_merge(torch.cat([branch1, branch2, branch3], dim=1))

        spatial_mean = torch.mean(x, dim=1, keepdim=True)
        spatial_max = torch.max(x, dim=1, keepdim=True)[0]
        spatial_weight = self.spatial_attention(torch.cat([spatial_mean, spatial_max], dim=1))
        col_feat_weighted = col_feat * spatial_weight

        self_calibrated = self.self_calibration(col_feat_weighted)
        self_calibrated = F.interpolate(self_calibrated, size=x.shape[-2:], mode="bilinear", align_corners=False)
        col_feat_refined = col_feat_weighted + self_calibrated

        rwca_weights = torch.clamp(self.rwca_weight_generator(col_feat_refined), min=0.01)
        rwca_weights_expanded = rwca_weights.expand(-1, col_feat_refined.size(1), -1, -1)
        weighted_col_feat = col_feat_refined * rwca_weights_expanded
        weight_sum = rwca_weights_expanded.sum(dim=2, keepdim=True) + 1e-6
        col_feat_pooled = weighted_col_feat.sum(dim=2, keepdim=True) / weight_sum

        stripe_residual = self.stripe_residual_generator(col_feat_pooled)
        stripe_residual = stripe_residual - stripe_residual.mean(dim=3, keepdim=True)
        stripe_residual = self.base_residual_scale * stripe_residual
        return stripe_residual.expand(-1, -1, height, -1)


class ShallowResidualRefinementHead(nn.Module):
    """Shallow local residual refinement head."""

    def __init__(self, channels=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, channels, (1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, (1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, (1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class HierarchicalColumnToLocalStage(nn.Module):
    """Single hierarchical column-to-local correction stage."""

    def __init__(self):
        super().__init__()
        self.dssp = DSSP(in_channels=1, hidden_channels=24, num_scales=3)
        self.mscc_rwca = MSCC_RWCA(channels=1)
        self.refine = ShallowResidualRefinementHead(channels=24)
        self.alpha_refine = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        stripe_prior = self.dssp(x)
        column_residual = self.mscc_rwca(x, stripe_prior)
        column_corrected = x - column_residual
        local_residual = self.refine(column_corrected)
        out = column_corrected - self.alpha_refine * local_residual

        debug = {
            "stripe_prior": stripe_prior,
            "column_residual": column_residual,
            "column_corrected": column_corrected,
            "x_corr": column_corrected,
            "local_residual": local_residual,
            "alpha_refine": self.alpha_refine,
        }
        return out, debug


class DSSPHCNet(nn.Module):
    """DSSP-HCNet main network.

    Args:
        num_cascade: number of hierarchical column-to-local correction stages.
            The paper setting uses ``num_cascade=3``.
    """

    def __init__(self, num_cascade=3):
        super().__init__()
        self.num_cascade = num_cascade
        self.stages = nn.ModuleList(
            [HierarchicalColumnToLocalStage() for _ in range(num_cascade)]
        )

    def forward(self, x, return_intermediates=False):
        current = x
        cascade_outputs = []
        debug_infos = []

        for stage in self.stages:
            current, debug = stage(current)
            cascade_outputs.append(current)
            debug_infos.append(debug)

        if return_intermediates:
            return current, cascade_outputs, debug_infos

        return current, debug_infos


def build_dssp_hcnet(num_cascade=3):
    """Create DSSP-HCNet."""
    return DSSPHCNet(num_cascade=num_cascade)


if __name__ == "__main__":
    model = DSSPHCNet(num_cascade=3)
    x = torch.randn(2, 1, 512, 640)
    out, debug_infos = model(x, return_intermediates=False)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Stages:       {len(debug_infos)}")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters()):,}")
