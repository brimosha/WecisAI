"""
Stress test for an ONNX model. Run from the TOP folder:
    py starter_kit/stress_test.py --model runs/E1.onnx

Needs the folder data/stress  (unzip stress_test_set.zip so that data/stress/clean, data/stress/noise ... exist).
It measures accuracy on the SAME validation images after changing them in 11 ways
(colour removed, colours swapped, noise, blur, rotation, zoom, hidden patches ...).
A model that really understands the shapes stays high. A model that learned shortcuts (like background colour) drops.
"""

import argparse
import os

import numpy as np
from PIL import Image
import onnxruntime as ort

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_image(path):
    # same preprocessing as verify_submission.py
    img = Image.open(path).convert("RGB").resize((96, 96))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return (arr - MEAN) / STD


def verdict(acc):
    if acc >= 90:
        return "OK"
    if acc >= 75:
        return "WEAK"
    return "BAD"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stress_dir", default="data/stress")
    args = ap.parse_args()

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    shifts = sorted(d for d in os.listdir(args.stress_dir) if os.path.isdir(os.path.join(args.stress_dir, d)))
    shifts.sort(key=lambda s: (s != "clean", s))      # "clean" first

    print(f"Model: {args.model}")
    print(f"{'shift':18s} {'accuracy':>9s}  verdict")
    print("-" * 40)
    accs, per_class = {}, {}
    for s in shifts:
        X, y = [], []
        for ci, c in enumerate(CLASSES):
            folder = os.path.join(args.stress_dir, s, c)
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    X.append(load_image(os.path.join(folder, f)))
                    y.append(ci)
        X = np.stack(X).astype(np.float32)
        y = np.array(y)
        preds = []
        for i in range(0, len(X), 64):
            logits = sess.run(None, {in_name: X[i:i + 64]})[0]
            preds.append(logits.argmax(1))
        preds = np.concatenate(preds)
        acc = 100.0 * float((preds == y).mean())
        accs[s] = acc
        per_class[s] = [100.0 * float((preds[y == ci] == ci).mean()) for ci in range(len(CLASSES))]
        print(f"{s:18s} {acc:8.1f}%  {verdict(acc)}")

    hard = [a for s, a in accs.items() if s != "clean"]
    worst = min((s for s in accs if s != "clean"), key=lambda s: accs[s])
    print("-" * 40)
    print(f"Average over the {len(hard)} shifted sets: {sum(hard) / len(hard):.1f}%")
    print(f"Worst shift: {worst} ({accs[worst]:.1f}%)")
    print(f"Per-class accuracy on the worst shift ({worst}):")
    for c, a in zip(CLASSES, per_class[worst]):
        print(f"   {c:10s} {a:5.1f}%")
    print("\nHow to read this: 'clean' is your normal validation set. If shifted sets are far below it,")
    print("the model is leaning on shortcuts. Retrain with --aug strong and test again.")


if __name__ == "__main__":
    main()