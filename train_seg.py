"""
train_seg.py
============
Train BOTH YOLOv5-seg and YOLOv8-seg on GoldEye dataset.

Usage:
    python train_seg.py

Output:
    runs/segment/goldeye_v8/weights/best.pt
    runs/segment/goldeye_v5/weights/best.pt
"""

import os
import subprocess
import sys

DATA_YAML = r'C:\Users\jzkie\Downloads\GoldEye_New\goldfish.yaml'
EPOCHS    = 100
IMG_SIZE  = 640
BATCH     = 8


# ═════════════════════════════════════════════
#  TRAIN YOLOv8
# ═════════════════════════════════════════════
def train_v8():
    print("\n" + "="*50)
    print("  Training YOLOv8n-seg...")
    print("="*50)
    from ultralytics import YOLO
    model = YOLO('yolov8n-seg.pt')
    model.train(
    data    = DATA_YAML,
    epochs  = 100,
    imgsz   = 640,
    batch   = 8,
    project = 'runs/segment',
    name    = 'goldeye_v8',
    patience= 15,
    save    = True,
    plots   = True,
    device  = 'cpu',
    fliplr  = 0.5,   
    flipud  = 0.0,   
    degrees = 15,    
    translate=0.1, 
    scale=0.2,
)
    print("\n  YOLOv8 done!")
    print("  Weights: runs/segment/goldeye_v8/weights/best.pt")



# ─────────────────────────────────────────────
if __name__ == '__main__':
    train_v8()
  

    print("\n" + "="*50)
    print("  Both models trained!")
    print("  v8: runs/segment/goldeye_v8/weights/best.pt")
    print("  Next: python goldeye_ensemble.py")
    print("="*50)