# DSSP-HCNet

Official implementation for:

**DSSP-HCNet: Dynamic-Scale Stripe-Prior-Guided Hierarchical Column-to-Local Correction for Infrared Image Restoration**

DSSP-HCNet is an infrared image restoration network for stripe-like nonuniformity degradation. The model combines a dynamic-scale stripe prior, row-wise column attention based column correction, and a shallow local residual refinement head in a cascaded restoration framework.

## Architecture

**Overall framework**

![DSSP-HCNet overview](figs/architecture_overview.jpg)

**Detailed network structure**

![DSSP-HCNet detail](figs/architecture_detail.jpg)

## Highlights

- **DSSP**: dynamic-scale stripe-prior extraction with multiple horizontal receptive fields.
- **MSCC-RWCA**: stripe-prior-guided column residual correction with row-wise column attention.
- **Hierarchical column-to-local correction**: removes dominant column-consistent artifacts first, then refines remaining local irregular residuals.
- **Configurable cascade depth**: the paper setting uses `num_cascade=3`.

## Repository Structure

```text
dssp_hcnet/
  model.py          # DSSP-HCNet architecture
  noise.py          # Synthetic stripe degradation utilities
  metrics.py        # PSNR, SSIM, column residual metrics
  loss.py           # Training loss used in the internal experiments
scripts/
  infer.py          # Folder inference
  train_synthetic.py# Minimal training script with synthetic cubic stripe degradation
configs/
  example_train.yaml
datasets/
  noisy/           # example noisy/restored images
figs/
  architecture_overview.jpg
  architecture_detail.jpg
weights/
  weights.pth
```

## Installation

```bash
git clone https://github.com/Correction-Zhe/DSSP-HCNet.git
cd DSSP-HCNet
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version if the default pip installation is not suitable for your machine.

## Inference

Run inference with the released checkpoint:

```bash
python scripts/infer.py \
  --input-dir datasets/noisy/real \
  --output-dir outputs/restored \
  --checkpoint weights/weights.pth \
  --num-cascade 3
```

The checkpoint loader supports a raw `state_dict`, or a dictionary containing `model_state_dict` or `state_dict`. The public model class is `DSSPHCNet`.

## Training With Synthetic Stripe Degradation

Place clean infrared images in a folder and run:

```bash
python scripts/train_synthetic.py \
  --clean-dir datasets/train_clean \
  --output-dir runs/dssp_hcnet_c3 \
  --num-cascade 3 \
  --epochs 30 \
  --batch-size 8
```

The provided training script generates cubic stripe fixed-pattern noise online from clean images. It is a clean, reproducible public entry point; exact paper-scale training may require the same datasets, split protocol, and hardware used in the manuscript.

## Example Images

Small example images are provided under `datasets/noisy/`, including synthetic Gaussian, uniform, periodic, mixed degradation, and real degraded infrared examples. Each folder also contains a `denoise/` subfolder with restored examples.

## Checkpoints

The released checkpoint is provided as `weights/weights.pth`. For new checkpoints trained by yourself, keep them in `runs/` or `weights/`; large experiment outputs are ignored by git.

## Citation

If this repository is useful for your research, please cite:

```bibtex
@article{dssphcnet2026,
  title={DSSP-HCNet: Dynamic-Scale Stripe-Prior-Guided Hierarchical Column-to-Local Correction for Infrared Image Restoration},
  author={},
  journal={},
  year={2026}
}
```

## License

This project is released under the MIT License. See `LICENSE` for details.
