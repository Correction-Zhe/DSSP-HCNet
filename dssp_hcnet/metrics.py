"""
Image quality metrics implemented in NumPy without external dependencies.

This module provides PSNR, SSIM, column MAE, and column RMSE. All functions
accept ``(H, W)`` NumPy ``float32`` images with values in ``[0, 1]``.
It is used by the lightweight evaluation and training examples.
"""

import numpy as np
from math import exp


# PSNR

def compute_psnr(clean, restored):
    """
    Compute the peak signal-to-noise ratio (PSNR).

    Args:
        clean: Clean ``(H, W)`` float32 image with values in ``[0, 1]``.
        restored: Restored ``(H, W)`` float32 image with values in ``[0, 1]``.

    Returns:
        PSNR value in dB.
    """
    mse = np.mean((clean - restored) ** 2)
    if mse == 0:
        return float('inf')
    return 10.0 * np.log10(1.0 / mse)


# SSIM (simplified single-scale implementation)

def _create_gaussian_kernel(size=11, sigma=1.5):
    """Create a normalized one-dimensional Gaussian kernel."""
    kernel_1d = np.exp(-np.arange(-(size // 2), size // 2 + 1) ** 2 / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    return kernel_1d


def _apply_gaussian(x, kernel_1d):
    """Apply separable two-dimensional filtering with a 1D Gaussian kernel."""
    r = np.apply_along_axis(lambda v: np.convolve(v, kernel_1d, mode='same'), axis=1, arr=x)
    r = np.apply_along_axis(lambda v: np.convolve(v, kernel_1d, mode='same'), axis=0, arr=r)
    return r


def compute_ssim(clean, restored, K1=0.01, K2=0.03, L=1.0):
    """
    Compute the structural similarity index (SSIM).

    Args:
        clean: Clean ``(H, W)`` float32 image.
        restored: Restored ``(H, W)`` float32 image.
        K1: Stability constant used by SSIM.
        K2: Stability constant used by SSIM.
        L: Dynamic range (``1.0`` for images with values in ``[0, 1]``).

    Returns:
        Mean SSIM value.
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


# Column residual metrics

def compute_column_residual(clean, restored):
    """
    Compute the column residual as ``mean_h(restored - clean)``.

    Args:
        clean: Clean ``(H, W)`` float32 image.
        restored: Restored ``(H, W)`` float32 image.

    Returns:
        A ``(W,)`` array containing the residual for each column.
    """
    return np.mean(restored - clean, axis=0)


def compute_column_mae(clean, restored):
    """Compute the mean absolute error of the column residual."""
    col_res = compute_column_residual(clean, restored)
    return float(np.mean(np.abs(col_res)))


def compute_column_rmse(clean, restored):
    """Compute the root mean square error of the column residual."""
    col_res = compute_column_residual(clean, restored)
    return float(np.sqrt(np.mean(col_res ** 2)))


# Combined evaluation

def evaluate(clean, restored):
    """
    Compute all supported metrics for one image pair.

    Args:
        clean: Clean ``(H, W)`` float32 image.
        restored: Restored ``(H, W)`` float32 image.

    Returns:
        A dictionary containing PSNR, SSIM, column MAE, and column RMSE.
    """
    return {
        'psnr':     compute_psnr(clean, restored),
        'ssim':     compute_ssim(clean, restored),
        'col_mae':  compute_column_mae(clean, restored),
        'col_rmse': compute_column_rmse(clean, restored),
    }
