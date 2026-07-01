# Example Datasets

This folder provides small example infrared images for quick inference checks and visual comparison.

```text
datasets/
  noisy/
    gaussian/   # synthetic Gaussian stripe examples
    uniform/    # synthetic uniform stripe examples
    periodic/   # synthetic periodic stripe examples
    mixed/      # mixed degradation examples
    real/       # real degraded infrared examples
```

Each degradation folder contains noisy inputs and a `denoise/` subfolder with restored examples.

| Mode | Noisy inputs | Restored examples |
| --- | ---: | ---: |
| Gaussian stripe | 8 | 8 |
| Uniform stripe | 8 | 8 |
| Periodic stripe | 9 | 9 |
| Mixed degradation | 8 | 8 |
| Real degradation | 9 | 9 |

Example:

```bash
python scripts/infer.py --checkpoint weights/weights.pth --input-dir datasets/noisy/gaussian --output-dir outputs/gaussian --num-cascade 3
```

Generated outputs are written to `outputs/`, which is ignored by git.
