"""Train the occupancy (2-class) or piece (12-class) classifier on the crop dataset.

python -m chesssnap.train --task piece --backbone resnet18 --crops data/crops --out checkpoints --epochs 8
Writes <out>/<task>_<backbone>.pt with keys: state_dict, backbone, num_classes, task, val_acc, history.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .models import MEAN, STD, make_model


def make_transforms(train):
    aug = [T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.RandomAffine(5, translate=(0.05, 0.05), scale=(0.95, 1.05))] if train else []
    return T.Compose([T.Resize((128, 64)), *aug, T.ToTensor(), T.Normalize(MEAN, STD)])


class CropDataset(Dataset):
    def __init__(self, crops_dir, split, task, train=False, extra_dirs=()):
        """extra_dirs: more crop folders (e.g. jittered copies) whose rows of this split are added."""
        frames = []
        for d in [crops_dir, *extra_dirs]:
            df = pd.read_csv(Path(d) / "labels.csv")
            df = df[df.split == split].copy()
            df["root"] = str(d)
            frames.append(df)
        df = pd.concat(frames)
        if task == "piece":
            df = df[df.occupied == 1]
        self.df, self.task = df.reset_index(drop=True), task
        self.tf = make_transforms(train)
        self.labels = (self.df.cls if task == "piece" else self.df.occupied).to_numpy()

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        img = Image.open(Path(self.df.root[i]) / self.df.path[i]).convert("RGB")
        return self.tf(img), int(self.labels[i])


def evaluate(model, loader, device):
    model.eval(); correct = n = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += (pred == y).sum().item(); n += len(y)
    return correct / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["occupancy", "piece"], required=True)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--crops", default="data/crops")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--extra-train", nargs="*", default=[], help="extra crop folders (train rows only), e.g. jittered crops")
    ap.add_argument("--tag", default="", help="suffix for the checkpoint name, e.g. _jit")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--init", help="start from this checkpoint's weights instead of ImageNet (same backbone and task), "
                                   "e.g. to adapt the _jit models to upright crops on a CPU")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ncls = 2 if a.task == "occupancy" else 12
    tr = CropDataset(a.crops, "train", a.task, train=True, extra_dirs=a.extra_train)
    va = CropDataset(a.crops, "val", a.task)
    # class-balanced loss (rare pieces like queens)
    counts = torch.bincount(torch.as_tensor(tr.labels), minlength=ncls).float().clamp(min=1)
    weights = (counts.sum() / (ncls * counts)).to(device)
    tl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, pin_memory=device == "cuda")
    vl = DataLoader(va, a.bs, num_workers=a.workers)
    model = make_model(a.backbone, ncls, pretrained=not a.init)
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        if (ck["backbone"], ck["num_classes"]) != (a.backbone, ncls):
            raise SystemExit(f"{a.init} is a {ck['backbone']} with {ck['num_classes']} classes")
        model.load_state_dict(ck["state_dict"])
        print("initialised from", a.init)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl))
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    meta = Path(a.crops) / "meta.json"
    upright = bool(json.load(open(meta)).get("upright", False)) if meta.exists() else False
    for d in a.extra_train:  # all crop folders must share the crop style
        m = Path(d) / "meta.json"
        if (bool(json.load(open(m)).get("upright", False)) if m.exists() else False) != upright:
            raise SystemExit(f"{d} was built with a different --upright setting than {a.crops}")
    print("crop style:", "upright" if upright else "a8-at-top (legacy)")
    best, hist = 0.0, []
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y)
        acc = evaluate(model, vl, device)
        hist.append({"epoch": ep + 1, "loss": tot / len(tr), "val_acc": acc})
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / len(tr):.4f} val_acc {acc:.4f} ({time.time() - t0:.0f}s)")
        if acc >= best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "backbone": a.backbone, "num_classes": ncls,
                        "task": a.task, "upright": upright, "val_acc": acc, "history": hist}, Path(a.out) / f"{a.task}_{a.backbone}{a.tag}.pt")
    print("best val_acc", best)


if __name__ == "__main__":
    main()
