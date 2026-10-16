import os, random
from PIL import Image
import matplotlib
matplotlib.use("Agg")   # save pictures to files; no pop-up window
import matplotlib.pyplot as plt

random.seed(0)
train = os.path.join("data", "public", "train")
val = os.path.join("data", "public", "val")
CLASSES = sorted(d for d in os.listdir(train) if os.path.isdir(os.path.join(train, d)))

# 1) Count images per class
for name, folder in [("train", train), ("val", val)]:
    if not os.path.exists(folder):
        print(name, "folder not found")
        continue
    print(name)
    for c in CLASSES:
        print("  ", c, len(os.listdir(os.path.join(folder, c))))

# 2) Print the size of one random image per class
for c in CLASSES:
    f = random.choice(os.listdir(os.path.join(train, c)))
    img = Image.open(os.path.join(train, c, f))
    print(c, f, img.size, img.mode)   # size is (width, height)

# 3) Save a grid: one row per class, 8 random images each
fig, axes = plt.subplots(len(CLASSES), 8, figsize=(16, 12))
for r, c in enumerate(CLASSES):
    files = random.sample(os.listdir(os.path.join(train, c)), 8)
    for k, f in enumerate(files):
        img = Image.open(os.path.join(train, c, f)).convert("RGB")
        axes[r][k].imshow(img)
        axes[r][k].axis("off")
        if k == 0:
            axes[r][k].set_title(c, fontsize=10, loc="left")
plt.tight_layout()
plt.savefig("docs/samples.png")
print("Saved docs/samples.png - open it from the Explorer") #again coz of the windows smart app