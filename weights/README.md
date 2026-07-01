# Weights

This folder contains the released DSSP-HCNet checkpoint:

- `weights.pth`

Run inference with:

```bash
python scripts/infer.py --checkpoint weights/weights.pth --input-dir datasets/noisy/real --output-dir outputs/real --num-cascade 3
```

The loader accepts either a raw `state_dict` or a checkpoint dictionary with
`model_state_dict` or `state_dict`.
