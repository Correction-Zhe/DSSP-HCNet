import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dssp_hcnet.model import DSSPHCNet
from dssp_hcnet.noise import cubic_fpn


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class CleanImageDataset(Dataset):
    def __init__(self, clean_dir: Path, image_size=(640, 512), seed=20260603):
        self.paths = [
            p for p in sorted(clean_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
        if not self.paths:
            raise FileNotFoundError(f"No images found in {clean_dir}")
        self.image_size = image_size
        self.seed = seed

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("L").resize(self.image_size, Image.BICUBIC)
        clean = np.asarray(img, dtype=np.float32) / 255.0

        rng_state = np.random.get_state()
        np.random.seed(self.seed + idx)
        noise = cubic_fpn(clean)
        np.random.set_state(rng_state)

        noisy = np.clip(clean + noise, 0.0, 1.0).astype(np.float32)
        return torch.from_numpy(noisy)[None], torch.from_numpy(clean)[None]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path: Path, model, optimizer, epoch, val_loss, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "val_loss": val_loss,
            "num_cascade": args.num_cascade,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def run(args):
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    dataset = CleanImageDataset(
        args.clean_dir,
        image_size=(args.image_width, args.image_height),
        seed=args.seed,
    )
    val_count = max(1, int(len(dataset) * args.val_ratio))
    train_count = len(dataset) - val_count
    train_set, val_set = random_split(
        dataset,
        [train_count, val_count],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = DSSPHCNet(num_cascade=args.num_cascade).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for noisy, clean in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs} train"):
            noisy = noisy.to(device)
            clean = clean.to(device)
            restored, _ = model(noisy)
            loss = F.l1_loss(restored, clean)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for noisy, clean in tqdm(val_loader, desc=f"epoch {epoch}/{args.epochs} val"):
                noisy = noisy.to(device)
                clean = clean.to(device)
                restored, _ = model(noisy)
                val_losses.append(F.l1_loss(restored, clean).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        print(f"epoch={epoch:03d} train_l1={train_loss:.6f} val_l1={val_loss:.6f}")

        save_checkpoint(args.output_dir / "last_checkpoint.pth", model, optimizer, epoch, val_loss, args)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(args.output_dir / "best_checkpoint.pth", model, optimizer, epoch, val_loss, args)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DSSP-HCNet on clean images with synthetic cubic stripe degradation.")
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dssp_hcnet_c3"))
    parser.add_argument("--num-cascade", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260603)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
