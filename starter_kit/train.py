"""
EcoSort training script (built on train_template.py).

Run from the TOP folder (the one that contains starter_kit, data, runs, docs):
    py starter_kit/train.py --epochs 60 --batch_size 32 --lr 0.003 --output runs/E1.onnx

What it does, in order:
 1. loads the images (with augmentation for training only)
 2. builds EcoNet
 3. trains with AdamW + a one-cycle learning-rate schedule + label smoothing
 4. keeps the weights from the epoch with the best validation accuracy
 5. exports those best weights to an ONNX file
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
from train_template import CLASSES, count_parameters, export_to_onnx


def get_loaders(data_dir, batch_size):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    for d in (train_dir, val_dir):
        if not os.path.exists(d):
            raise FileNotFoundError(f"'{d}' not found. Run download_data.py (and make_val_split.py if val is missing).")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # Training pictures get random changes(to prevent memorisation)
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
    # Validation pictures i haven't changed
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


def main():
    parser = argparse.ArgumentParser(description="EcoSort training")
    parser.add_argument("--data_dir", type=str, default="data/public")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003, help="peak learning rate of the one-cycle schedule")
    parser.add_argument("--output", type=str, default="runs/E1.onnx")
    args = parser.parse_args()

    #
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = get_loaders(args.data_dir, args.batch_size)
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

        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), ckpt_path)

        print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train Acc: {train_acc:.1f}% | "
              f"Val Acc: {val_acc:.1f}% | Best: {best_val:.1f}% (epoch {best_epoch})", flush=True)

    # Export the BEST weights, not just the last ones#VERYIMP
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    export_to_onnx(model.cpu(), output_path=args.output)
    print(f"\nBest val acc: {best_val:.1f}% at epoch {best_epoch}")

    #doing this again coz of windows thing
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