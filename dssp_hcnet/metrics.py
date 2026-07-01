"""
metrics.py — 图像质量评估指标（纯 numpy 实现，无外部依赖）
================================================================
提供 PSNR, SSIM, Column MAE, Column RMSE 等评估指标，
所有函数接受 (H,W) numpy float32 图像，值域 [0,1]。

Used by the lightweight evaluation and training examples.
"""

import numpy as np
from math import exp


# ═══════════════════════════════════════════════════════════
#  PSNR
# ═══════════════════════════════════════════════════════════

def compute_psnr(clean, restored):
    """
    计算 PSNR (Peak Signal-to-Noise Ratio)。

    Args:
        clean:    (H, W) float32，干净图像，值域 [0,1]
        restored: (H, W) float32，恢复图像，值域 [0,1]

    Returns:
        psnr: float，单位 dB
    """
    mse = np.mean((clean - restored) ** 2)
    if mse == 0:
        return float('inf')
    return 10.0 * np.log10(1.0 / mse)


# ═══════════════════════════════════════════════════════════
#  SSIM (简化版，单尺度)
# ═══════════════════════════════════════════════════════════

def _create_gaussian_kernel(size=11, sigma=1.5):
    """生成 1D 高斯核"""
    kernel_1d = np.exp(-np.arange(-(size // 2), size // 2 + 1) ** 2 / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    return kernel_1d


def _apply_gaussian(x, kernel_1d):
    """用 1D 高斯核做 2D 分离滤波"""
    r = np.apply_along_axis(lambda v: np.convolve(v, kernel_1d, mode='same'), axis=1, arr=x)
    r = np.apply_along_axis(lambda v: np.convolve(v, kernel_1d, mode='same'), axis=0, arr=r)
    return r


def compute_ssim(clean, restored, K1=0.01, K2=0.03, L=1.0):
    """
    计算 SSIM (Structural Similarity Index)。

    Args:
        clean:    (H, W) float32，干净图像
        restored: (H, W) float32，恢复图像
        K1, K2:  稳定性常数
        L:       动态范围（值域 [0,1] 时为 1.0）

    Returns:
        ssim: float
    """
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    kernel = _create_gaussian_kernel()
    mu1 = _apply_gaussian(clean, kernel)
    mu2 = _apply_gaussian(restored, kernel)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _apply_gaussian(clean ** 2, kernel) - mu1_sq
    sigma2_sq = _apply_gaussian(restored ** 2, kernel) - mu2_sq
    sigma12 = _apply_gaussian(clean * restored, kernel) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) \
               / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return float(ssim_map.mean())


# ═══════════════════════════════════════════════════════════
#  列级残差统计（Column Residual Metrics）
# ═══════════════════════════════════════════════════════════

def compute_column_residual(clean, restored):
    """
    计算列级残差: col_res = mean_h(restored - clean)  (H 方向均值)

    Args:
        clean, restored: (H, W) float32

    Returns:
        col_res: (W,) — 每列残差
    """
    return np.mean(restored - clean, axis=0)


def compute_column_mae(clean, restored):
    """列级 MAE（Column Mean Absolute Error）"""
    col_res = compute_column_residual(clean, restored)
    return float(np.mean(np.abs(col_res)))


def compute_column_rmse(clean, restored):
    """列级 RMSE（Column Root Mean Square Error）"""
    col_res = compute_column_residual(clean, restored)
    return float(np.sqrt(np.mean(col_res ** 2)))


# ═══════════════════════════════════════════════════════════
#  统一评估函数
# ═══════════════════════════════════════════════════════════

def evaluate(clean, restored):
    """
    对单张图像计算所有指标。

    Args:
        clean:    (H, W) float32
        restored: (H, W) float32

    Returns:
        dict: {'psnr': float, 'ssim': float, 'col_mae': float, 'col_rmse': float}
    """
    return {
        'psnr':     compute_psnr(clean, restored),
        'ssim':     compute_ssim(clean, restored),
        'col_mae':  compute_column_mae(clean, restored),
        'col_rmse': compute_column_rmse(clean, restored),
    }
