"""
Stripe-noise generation utilities for deterministic comparative evaluation.

All methods can share the same synthetic noise samples by using a fixed random
seed. The module provides cubic FPN generation, deterministic noise
coefficients, and a generator that keeps the noise fixed for each sample.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d


# Cubic FPN noise parameters

A0_RANGE = (-0.10,  0.10)
A1_RANGE = (-0.10,  0.10)
A2_RANGE = (-0.10,  0.10)
A3_RANGE = (-0.05,  0.05)


# Cubic FPN noise generation

def cubic_fpn(V_np, fixed_coeffs=None, a0_range=A0_RANGE, a1_range=A1_RANGE,
              a2_range=A2_RANGE, a3_range=A3_RANGE):
    """
    Generate cubic fixed-pattern stripe noise.

    Args:
        V_np: Clean ``(H, W)`` float32 image with values in ``[0, 1]``.
        fixed_coeffs: Optional list ``[a0, a1, a2, a3]`` whose entries each
            have shape ``(1, W)``.
        a0_range: Uniform sampling range for the zeroth-order coefficient.
        a1_range: Uniform sampling range for the first-order coefficient.
        a2_range: Uniform sampling range for the second-order coefficient.
        a3_range: Uniform sampling range for the third-order coefficient.

    Returns:
        An ``(H, W)`` float32 stripe-noise image.
    """
    H, W = V_np.shape

    if fixed_coeffs is not None:
        a0, a1, a2, a3 = fixed_coeffs
    else:
        a0 = np.random.uniform(*a0_range, size=(1, W)).astype(np.float32)
        a1 = np.random.uniform(*a1_range, size=(1, W)).astype(np.float32)
        a2 = np.random.uniform(*a2_range, size=(1, W)).astype(np.float32)
        a3 = np.random.uniform(*a3_range, size=(1, W)).astype(np.float32)

    S = a3 * (V_np ** 3) + a2 * (V_np ** 2) + a1 * V_np + a0
    S = uniform_filter1d(S, size=3, axis=0)
    return S.astype(np.float32)


def make_deterministic_noise_coeffs(W, split_seed=20260602, local_idx=0):
    """
    Generate deterministic noise coefficients for a specified sample.

    Args:
        W: Image width (number of columns).
        split_seed: Global split seed, shared with training.
        local_idx: Local sample index in the dataset.

    Returns:
        A list of four ``(1, W)`` float32 coefficient arrays.
    """
    from numpy.random import default_rng
    rng = default_rng(split_seed * 10000 + local_idx * 7 + 42)
    a0 = rng.uniform(*A0_RANGE, size=(1, W)).astype(np.float32)
    a1 = rng.uniform(*A1_RANGE, size=(1, W)).astype(np.float32)
    a2 = rng.uniform(*A2_RANGE, size=(1, W)).astype(np.float32)
    a3 = rng.uniform(*A3_RANGE, size=(1, W)).astype(np.float32)
    return [a0, a1, a2, a3]


# Deterministic noise generator

class FixedNoiseGenerator:
    """
    Generate fixed FPN samples for a collection of clean images.

    Example:
        fng = FixedNoiseGenerator(seed=20260602)
        noisy, noise = fng.add_noise(clean_np, idx=0)
    """
    def __init__(self, seed=20260602):
        self.seed = seed
        self._cache = {}  # Map each sample index to its coefficients.

    def _get_coeffs(self, idx):
        if idx not in self._cache:
            W = 640  # Default width; regenerated when the input width differs.
            coeffs = make_deterministic_noise_coeffs(W, self.seed, idx)
            self._cache[idx] = coeffs
        return self._cache[idx]

    def add_noise(self, clean_np, idx=0):
        """Add deterministic noise and return ``(noisy, noise)``."""
        H, W = clean_np.shape
        coeffs = [c.copy() for c in self._get_coeffs(idx)]
        # Regenerate coefficients when the cached width differs from the input.
        if coeffs[0].shape[1] != W:
            coeffs = make_deterministic_noise_coeffs(W, self.seed, idx)
        noise_np = cubic_fpn(clean_np, fixed_coeffs=coeffs)
        noisy_np = np.clip(clean_np + noise_np, 0.0, 1.0)
        return noisy_np.astype(np.float32), noise_np.astype(np.float32)


def gaussian_stripe_noise(clean_np, idx=0, seed=20260606,
                          sigma_min=0.0, sigma_max=0.10):
    """
    Generate deterministic additive Gaussian column stripe noise.

    The sampled stripe vector has shape (1, W) and is broadcast along rows, so
    each column has a fixed offset. sigma is sampled once per image from
    [sigma_min, sigma_max] in normalized [0, 1] intensity units.
    """
    clean_np = np.asarray(clean_np, dtype=np.float32)
    H, W = clean_np.shape
    rng = np.random.default_rng(seed + idx * 1009)
    sigma = float(rng.uniform(sigma_min, sigma_max))
    stripe = rng.normal(0.0, sigma, size=(1, W)).astype(np.float32)
    noise_np = np.repeat(stripe, H, axis=0)
    noisy_np = np.clip(clean_np + noise_np, 0.0, 1.0)
    return noisy_np.astype(np.float32), noise_np.astype(np.float32)


def mixed_stripe_random_noise(clean_np, idx=0, seed=20260606,
                              stripe_sigma=0.08, random_sigma=0.03):
    """
    Generate deterministic mixed stripe + random Gaussian noise.

    This follows the legacy contrast-code protocol:
      stripe ~ N(0, stripe_sigma), shape (1, W), broadcast along rows
      random ~ N(0, random_sigma), shape (H, W)
    """
    clean_np = np.asarray(clean_np, dtype=np.float32)
    H, W = clean_np.shape
    rng = np.random.default_rng(seed + idx * 1009)
    stripe = rng.normal(0.0, stripe_sigma, size=(1, W)).astype(np.float32)
    random = rng.normal(0.0, random_sigma, size=(H, W)).astype(np.float32)
    noise_np = np.repeat(stripe, H, axis=0) + random
    noisy_np = np.clip(clean_np + noise_np, 0.0, 1.0)
    return noisy_np.astype(np.float32), noise_np.astype(np.float32)


class ConfigurableNoiseGenerator:
    """Noise generator used by the contrast scatter evaluation script."""

    def __init__(self, mode="gaussian_stripe", seed=20260606,
                 sigma_min=0.0, sigma_max=0.10,
                 mixed_stripe_sigma=0.08, mixed_random_sigma=0.03):
        self.mode = mode
        self.seed = seed
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.mixed_stripe_sigma = mixed_stripe_sigma
        self.mixed_random_sigma = mixed_random_sigma
        self._cubic = FixedNoiseGenerator(seed=seed)

    def add_noise(self, clean_np, idx=0):
        if self.mode == "gaussian_stripe":
            return gaussian_stripe_noise(
                clean_np,
                idx=idx,
                seed=self.seed,
                sigma_min=self.sigma_min,
                sigma_max=self.sigma_max,
            )
        if self.mode == "mixed":
            return mixed_stripe_random_noise(
                clean_np,
                idx=idx,
                seed=self.seed,
                stripe_sigma=self.mixed_stripe_sigma,
                random_sigma=self.mixed_random_sigma,
            )
        if self.mode == "cubic_fpn":
            return self._cubic.add_noise(clean_np, idx=idx)
        raise ValueError(f"Unsupported noise mode: {self.mode}")
