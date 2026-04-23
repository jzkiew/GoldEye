"""
prepare_dataset.py
==================
Randomly splits images + labels into train (80%) / val (20%).
Also generates goldfish.yaml for YOLO training.

Usage:
    python prepare_dataset.py
"""

import os
import glob
import shutil
import random

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
BASE_DIR   = r'C:\Users\jzkie\Downloads\GoldEye_New'
IMAGE_DIR  = os.path.join(BASE_DIR, 'images')
LABEL_DIR  = os.path.join(BASE_DIR, 'labels')
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
random.seed(RANDOM_SEED)

# Find all images
images = (glob.glob(os.path.join(IMAGE_DIR, '*.jpg'))  +
          glob.glob(os.path.join(IMAGE_DIR, '*.jpeg')) +
          glob.glob(os.path.join(IMAGE_DIR, '*.png')))

# Only keep images that have a matching label
valid = []
for img_path in images:
    base       = os.path.splitext(os.path.basename(img_path))[0]
    label_path = os.path.join(LABEL_DIR, f"{base}.txt")
    if os.path.exists(label_path):
        valid.append((img_path, label_path))
    else:
        print(f"  [SKIP] No label for {base}")

random.shuffle(valid)

split       = int(len(valid) * TRAIN_RATIO)
train_pairs = valid[:split]
val_pairs   = valid[split:]

print(f"Total valid : {len(valid)}")
print(f"Train       : {len(train_pairs)}")
print(f"Val         : {len(val_pairs)}\n")

# Create folders
for folder in ['images/train', 'images/val',
               'labels/train', 'labels/val']:
    os.makedirs(os.path.join(BASE_DIR, folder), exist_ok=True)

# Copy files
def copy_pairs(pairs, split_name):
    for img_path, label_path in pairs:
        fname = os.path.basename(img_path)
        lname = os.path.basename(label_path)
        shutil.copy2(img_path,   os.path.join(BASE_DIR, f'images/{split_name}', fname))
        shutil.copy2(label_path, os.path.join(BASE_DIR, f'labels/{split_name}', lname))
    print(f"  Copied {len(pairs)} pairs to {split_name}/")

copy_pairs(train_pairs, 'train')
copy_pairs(val_pairs,   'val')

# Write goldfish.yaml
yaml_path = os.path.join(BASE_DIR, 'goldfish.yaml')
yaml_content = f"""# GoldEye Goldfish Dataset
path: {BASE_DIR.replace(chr(92), '/')}
train: images/train
val:   images/val

nc: 4
names:
  0: wen
  1: body
  2: tail
  3: dorsal_fin
"""
with open(yaml_path, 'w') as f:
    f.write(yaml_content)

print(f"\n  goldfish.yaml saved to: {yaml_path}")
print(f"\nDone! Now run:")
print(f"  yolo train data=\"{yaml_path}\" model=yolov8n-seg.pt epochs=100 imgsz=640")