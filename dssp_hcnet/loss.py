"""Training losses for DSSP-HCNet."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier(x, eps=1e-3):
    return torch.mean(torch.sqrt(x ** 2 + eps ** 2))


def charbonnier_loss(pred, target, eps=1e-3):
    return charbonnier(pred - target, eps)


class FPNDenoisingLoss(nn.Module):
    """Combine reconstruction, directional-gradient, and stripe losses."""
    def __init__(self, dir_weight=0.2, stripe_weight=0.1, char_eps=1e-3):
        super().__init__()
        self.dir_weight = dir_weight
        self.stripe_weight = stripe_weight
        self.char_eps = char_eps

    def rec_loss(self, pred, target):
        l_char = charbonnier_loss(pred, target, self.char_eps)
        l_mse = F.mse_loss(pred, target)
        return 0.8 * l_char + 0.2 * l_mse

    def directional_grad_loss(self, pred, target):
        dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_gt   = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_gt   = target[:, :, 1:, :] - target[:, :, :-1, :]

        l_dx = torch.mean(torch.abs(dx_pred - dx_gt))
        l_dy = torch.mean(torch.abs(dy_pred - dy_gt))
        return l_dx + 0.3 * l_dy

    def stripe_consistency_loss(self, stage_residuals, noisy, gt):
        R_gt = noisy - gt
        R_col = R_gt.mean(dim=2, keepdim=True).expand_as(R_gt)

        n = len(stage_residuals)
        raw_w = [i + 1 for i in range(n)]
        total_w = sum(raw_w)
        weights = [w / total_w for w in raw_w]

        loss = 0.0
        for k, res in enumerate(stage_residuals):
            if res.shape != R_col.shape:
                ref = F.interpolate(R_col, size=res.shape[2:], mode='bilinear', align_corners=False)
            else:
                ref = R_col
            loss += weights[k] * charbonnier_loss(res, ref, self.char_eps)
        return loss

    def forward(self, pred, target, noisy=None, aux_outputs=None):
        l_rec = self.rec_loss(pred, target)
        l_dir = self.directional_grad_loss(pred, target)

        l_stripe = torch.tensor(0.0, device=pred.device)
        if noisy is not None and aux_outputs is not None:
            stage_residuals = aux_outputs.get('stage_stripe_residuals', [])
            if len(stage_residuals) > 0:
                l_stripe = self.stripe_consistency_loss(stage_residuals, noisy, target)

        total = l_rec + self.dir_weight * l_dir + self.stripe_weight * l_stripe

        loss_dict = {
            'total': total,
            'rec':   l_rec,
            'dir':   l_dir,
            'stripe': l_stripe,
        }
        return total, loss_dict
