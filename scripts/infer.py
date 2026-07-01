import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dssp_hcnet.model import DSSPHCNet


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_gray(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0


def save_gray(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.clip(array, 0.0, 1.0)
    Image.fromarray((array * 255.0 + 0.5).astype(np.uint8)).save(path)


def load_checkpoint(model: torch.nn.Module, checkpoint: Path, device: torch.device) -> None:
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location=device)

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=True)


def iter_images(input_dir: Path):
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            yield path


def run(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = DSSPHCNet(num_cascade=args.num_cascade).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    image_paths = list(iter_images(args.input_dir))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.input_dir}")

    with torch.no_grad():
        for image_path in image_paths:
            noisy = load_gray(image_path)
            tensor = torch.from_numpy(noisy)[None, None].to(device=device, dtype=torch.float32)
            restored, _ = model(tensor)
            restored_np = restored.squeeze().detach().cpu().numpy()

            rel = image_path.relative_to(args.input_dir)
            save_gray(args.output_dir / rel.with_suffix(".png"), restored_np)
            print(f"saved {args.output_dir / rel.with_suffix('.png')}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run DSSP-HCNet inference on a folder of infrared images.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder containing noisy images.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder for restored images.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a trained checkpoint.")
    parser.add_argument("--num-cascade", type=int, default=3, help="Cascade depth used by the checkpoint.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
