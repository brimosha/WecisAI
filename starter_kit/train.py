"""
IntelliRec training script (built on train_template.py).

Run from the TOP folder (the one that contains starter_kit, data, runs, docs):
    py starter_kit/train.py --epochs 60 --output runs/E1.onnx
    py starter_kit/train.py --epochs 80 --aug strong --output runs/E2.onnx    (stronger augmentation)

What it does, in order:
 1. loads the images (with augmentation for training only)
 2. builds IntelliRecNet
 3. trains with AdamW + a one-cycle learning-rate schedule + label smoothing
 4. keeps the weights from the epoch with the best validation accuracy
 5. exports those best weights to a single ONNX file
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import Intelli
from train_template import CLASSES, count_parameters


class AddNoise:
    """Adds random noise to a tensor image (applied after ToTensor)."""
    def __init__(self, sigma=0.05):
        self.sigma = sigma

    def __call__(self, t):
        return t + torch.randn_like(t) * self.sigma


class ChannelShuffle:
    """Randomly reorders the R, G, B channels so colour cannot be used as a shortcut."""
    def __call__(self, t):
        return t[torch.randperm(3)]


def get_loaders(data_dir, batch_size, aug="basic"):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    for d in (train_dir, val_dir):
        if not os.path.exists(d):
            raise FileNotFoundError(
                f"'{d}' not found. Run download_data.py (and make_val_split.py if val is missing).")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # Training pictures get random changes so the model cannot just memorise them
    if aug == "strong":
        # Stronger changes: also removes colour and background as shortcuts, adds noise, blur and hidden patches
        train_tf = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.RandomResizedCrop(96, scale=(0.4, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.5),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.3),
            transforms.ToTensor(),
            transforms.RandomApply([ChannelShuffle()], p=0.3),
            transforms.RandomApply([AddNoise(0.05)], p=0.3),
            normalize,
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.RandomResizedCrop(96, scale=(0.6, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
            transforms.ToTensor(),
            normalize,
        ])
    # Validation pictures are NEVER changed: same preprocessing as the verifier and the test
    val_tf = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        normalize,
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def evaluate(model, loader, device):
    model.eval()                      # turns off dropout, BatchNorm uses stored averages
    correct, total = 0, 0
    with torch.no_grad():             # no gradients needed for testing
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def export_onnx(model, path):
    model.eval()
    dummy = torch.randn(1, 3, 96, 96)
    kwargs = dict(export_params=True, opset_version=18, do_constant_folding=True,
                  input_names=["input"], output_names=["output"],
                  dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}})
    print(f"Exporting model to '{path}'...")
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kwargs)
    except Exception as e:
        print(f"Legacy exporter failed ({type(e).__name__}); trying the default exporter...")
        torch.onnx.export(model, dummy, path, **kwargs)

    # Make sure every weight lives inside the one .onnx file (no separate .data file)
    try:
        import onnx
        proto = onnx.load(path)
        onnx.save(proto, path, save_as_external_data=False)
        data_file = path + ".data"
        if os.path.exists(data_file):
            os.remove(data_file)
    except Exception as e:
        print("Note: could not re-save as a single file:", e)

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Exported! File size: {size_mb:.2f} MB (limit 1.50 MB)")


def main():
    parser = argparse.ArgumentParser(description="IntelliRec training")
    parser.add_argument("--data_dir", type=str, default="data/public")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003, help="peak learning rate of the one-cycle schedule")
    parser.add_argument("--output", type=str, default="runs/E1.onnx")
    parser.add_argument("--aug", type=str, default="basic", choices=["basic", "strong"],
                        help="strength of the training augmentation")
    args = parser.parse_args()

    # Same seed every time -> same result every time (makes experiments comparable)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = get_loaders(args.data_dir, args.batch_size, args.aug)
    print(f"Loaded {len(train_loader.dataset)} training and {len(val_loader.dataset)} validation images.")

    model = Intelli(num_classes=len(CLASSES)).to(device)
    print(f"Total Parameters: {count_parameters(model):,} / 350,000 max allowed")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.15)

    ckpt_path = args.output.replace(".onnx", ".pt")
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)

    best_val, best_epoch = 0.0, 0
    train_hist, val_hist = [], []

    for epoch in range(1, args.epochs + 1):
        model.train()
        correct, total = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()                 # 1. clear old gradients
            outputs = model(images)               # 2. forward pass
            loss = criterion(outputs, labels)     # 3. loss
            loss.backward()                       # 4. backward pass (backpropagation)
            optimizer.step()                      # 5. update the weights
            scheduler.step()                      # 6. move the learning rate along its schedule
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_acc = 100.0 * correct / total
        val_acc = evaluate(model, val_loader, device)
        train_hist.append(train_acc)
        val_hist.append(val_acc)

        if val_acc >= best_val:      # ties go to the later epoch, which is better trained
            best_val, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), ckpt_path)

        print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train Acc: {train_acc:.1f}% | "
              f"Val Acc: {val_acc:.1f}% | Best: {best_val:.1f}% (epoch {best_epoch})", flush=True)

    # Export the BEST weights, not just the last ones
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    export_onnx(model.cpu(), args.output)
    print(f"\nBest val acc: {best_val:.1f}% at epoch {best_epoch}")

    # Save a picture of the learning curves (no pop-up window)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.plot(train_hist, label="train")
        plt.plot(val_hist, label="validation")
        plt.xlabel("epoch")
        plt.ylabel("accuracy %")
        plt.legend()
        curves_path = args.output.replace(".onnx", "_curves.png")
        plt.savefig(curves_path)
        print(f"Saved learning curves to {curves_path}")
    except Exception as e:
        print("Could not save curves:", e)

    val_dir = os.path.join(args.data_dir, "val")
    print(f"\nNext: py starter_kit/verify_submission.py --model {args.output} --val_dir {val_dir}")


if __name__ == "__main__":
    main()