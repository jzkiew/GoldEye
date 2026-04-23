"""
GoldEye API — main.py

Install:
    pip install opencv-python numpy
    pip install ultralytics
    pip install Pillow
    pip install fastapi

    pip install uvicorn

    pip install python-multipart
    pip install openpyxl

    https://github.com/ultralytics/yolov5/archive/refs/heads/master.zip

    pip uninstall torch torchvision torchaudio -y

    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    pip install fastapi uvicorn python-multipart opencv-python joblib pandas ultralytics

Run:
    python -m uvicorn main:app --host 0.0.0.0 --port 8000
"""

import cv2
import numpy as np
import os
import base64
import tempfile
import pandas as pd
import joblib

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional


# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
V8_WEIGHTS = r'C:\Users\jzkie\Downloads\GoldEye_New\runs\segment\runs\segment\goldeye_v8\weights\best.pt' #改
MODEL_DIR  = r'goldeye_model'
CONF       = 0.15
IOU_THRESH = 0.55

CLASS_NAMES = {0: 'wen', 1: 'body', 2: 'tail', 3: 'dorsal_fin'}
COLORS      = {0: (255,255,0), 1: (0,255,0), 2: (0,165,255), 3: (255,0,255)}


# ─────────────────────────────────────────────
#  FastAPI App
# ─────────────────────────────────────────────
app = FastAPI(title="GoldEye API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
#  Response Model
# ─────────────────────────────────────────────
class AnalyzeResponse(BaseModel):
    type        : str
    wen_score   : float
    body_score  : float
    colour_score: float
    wen_purity  : float
    grade       : str
    ml_accuracy  : str
    result_image: str   # base64 encoded jpg


# ─────────────────────────────────────────────
#  ML MODEL (loaded once at startup)
# ─────────────────────────────────────────────
_grade_model  = joblib.load(os.path.join(MODEL_DIR, 'grade_model.pkl'))
_label_enc    = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
_feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.pkl'))

def predict_grade(size, fish_type, wen_score, body_score, colour_score):
    type_enc  = 1 if fish_type == 'Oranda' else 0
    score_sum = wen_score + body_score + colour_score
    row = pd.DataFrame([[
        size, type_enc, wen_score, body_score, colour_score,
        score_sum,
        wen_score * body_score,
        wen_score * colour_score,
        body_score * colour_score,
    ]], columns=_feature_cols)
    
  
    predicted_class_encoded = _grade_model.predict(row)[0]
    grade = _label_enc.inverse_transform([predicted_class_encoded])[0]
    
   
    try:
        probs = _grade_model.predict_proba(row)
    
        confidence = float(probs[0][predicted_class_encoded])*100
    except:
        confidence = 0.0
        
    return grade, confidence
# ═════════════════════════════════════════════
#  IMAGE PROCESSING PIPELINE
# ═════════════════════════════════════════════

def enhance(img):
    img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    lab     = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


def compute_feature_maps(gray):
    lap         = cv2.Laplacian(gray, cv2.CV_64F)
    texture_map = cv2.normalize(
        np.abs(lap), None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    sobelx       = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely       = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_map = cv2.normalize(
        cv2.magnitude(sobelx, sobely), None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    feature_comp = cv2.addWeighted(texture_map, 0.5, gradient_map, 0.5, 0)
    return texture_map, gradient_map, feature_comp


def grabcut_mask_full(img):
    h, w    = img.shape[:2]
    mask    = np.zeros((h, w), np.uint8)
    bgModel = np.zeros((1, 65), np.float64)
    fgModel = np.zeros((1, 65), np.float64)
    mx, my  = int(w * 0.10), int(h * 0.10)
    rect    = (mx, my, w - 2*mx, h - 2*my)
    try:
        cv2.grabCut(img, mask, rect, bgModel, fgModel, 5, cv2.GC_INIT_WITH_RECT)
    except Exception:
        fallback = np.zeros((h, w), np.uint8)
        fallback[my:h-my, mx:w-mx] = 255
        return fallback
    return np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)


def hsv_fish_mask(img):
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1   = cv2.inRange(hsv, np.array([0,   60,  50]),  np.array([18,  255, 255]))
    m2   = cv2.inRange(hsv, np.array([158, 60,  50]),  np.array([180, 255, 255]))
    m3   = cv2.inRange(hsv, np.array([18,  50,  60]),  np.array([35,  255, 255]))
    m4   = cv2.inRange(hsv, np.array([0,   0,   140]), np.array([180, 55,  255]))
    m5   = cv2.inRange(hsv, np.array([0,   0,   0]),   np.array([180, 255, 55]))
    m6   = cv2.inRange(hsv, np.array([0,   20,  60]),  np.array([40,  255, 255]))
    fish = m1 | m2 | m3 | m4 | m5 | m6
    blue = cv2.inRange(hsv, np.array([88, 50,  50]),  np.array([130, 255, 255]))
    skin = cv2.inRange(hsv, np.array([5,  25,  120]), np.array([20,  70,  210]))
    fish = cv2.bitwise_and(fish, cv2.bitwise_not(blue))
    fish = cv2.bitwise_and(fish, cv2.bitwise_not(skin))
    return fish


def feature_based_hand_removal(gc_mask, texture_map, gradient_map):
    _, high_texture  = cv2.threshold(texture_map,  25, 255, cv2.THRESH_BINARY)
    _, high_gradient = cv2.threshold(gradient_map, 20, 255, cv2.THRESH_BINARY)
    k                    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    high_texture_dilated = cv2.dilate(high_texture, k, iterations=2)
    feature_fg = cv2.bitwise_or(high_texture_dilated, high_gradient)
    feature_fg = cv2.dilate(feature_fg, k, iterations=3)
    refined = cv2.bitwise_and(gc_mask, feature_fg)
    if np.sum(refined > 0) < np.sum(gc_mask > 0) * 0.3:
        return gc_mask
    return refined


def get_body_mask(img, gray):
    texture_map, gradient_map, feature_comp = compute_feature_maps(gray)
    gc         = grabcut_mask_full(img)
    gc_refined = feature_based_hand_removal(gc, texture_map, gradient_map)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, np.array([5, 25, 120]), np.array([20, 70, 210]))
    gc_refined = cv2.bitwise_and(gc_refined, cv2.bitwise_not(skin))
    hv       = hsv_fish_mask(img)
    combined = cv2.bitwise_and(gc_refined, hv)
    if np.sum(combined > 0) < 5000:
        combined = gc_refined
    if np.sum(combined > 0) < 5000:
        combined = gc
    kl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    ks = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,  9))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kl, iterations=3)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  ks, iterations=1)
    combined = cv2.dilate(combined, ks, iterations=2)
    return combined, texture_map, gradient_map, feature_comp


def find_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def contour_body_score(contour, is_oranda):
    # 越圆越高分 — ratio 越接近 1.0 越好
    if contour is None:
        return 5.0
    rect   = cv2.minAreaRect(contour)
    bw, bh = rect[1]
    if bw == 0 or bh == 0:
        return 5.0
    ratio     = max(bw, bh) / min(bw, bh)
    ideal     = 1.0   # 越圆越好
    deviation = abs(ratio - ideal)
    return round(max(1.0, 10.0 - deviation * 10), 1)


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    if inter == 0:
        return 0.0
    a1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    a2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    return inter / (a1 + a2 - inter)


def wbf_merge(boxes_list, scores_list, labels_list,
              masks_list=None, iou_thresh=0.55, conf_thresh=0.3):
    all_boxes, all_scores, all_labels, all_masks = [], [], [], []
    for idx, (boxes, scores, labels) in enumerate(
            zip(boxes_list, scores_list, labels_list)):
        masks = masks_list[idx] if masks_list else [None]*len(boxes)
        for b, s, l, m in zip(boxes, scores, labels, masks):
            all_boxes.append(b); all_scores.append(float(s))
            all_labels.append(int(l)); all_masks.append(m)
    if not all_boxes:
        return [], [], [], []
    order      = sorted(range(len(all_scores)), key=lambda i: all_scores[i], reverse=True)
    all_boxes  = [all_boxes[i]  for i in order]
    all_scores = [all_scores[i] for i in order]
    all_labels = [all_labels[i] for i in order]
    all_masks  = [all_masks[i]  for i in order]
    used = [False] * len(all_boxes)
    clusters = []
    for i in range(len(all_boxes)):
        if used[i]:
            continue
        cluster = {'boxes': [all_boxes[i]], 'scores': [all_scores[i]],
                   'labels': [all_labels[i]], 'masks': [all_masks[i]]}
        used[i] = True
        for j in range(i+1, len(all_boxes)):
            if used[j] or all_labels[j] != all_labels[i]:
                continue
            if compute_iou(all_boxes[i], all_boxes[j]) > iou_thresh:
                cluster['boxes'].append(all_boxes[j])
                cluster['scores'].append(all_scores[j])
                cluster['labels'].append(all_labels[j])
                cluster['masks'].append(all_masks[j])
                used[j] = True
        clusters.append(cluster)
    fused_boxes, fused_scores, fused_labels, fused_masks = [], [], [], []
    for cluster in clusters:
        weights       = np.array(cluster['scores'])
        boxes         = np.array(cluster['boxes'])
        total_w       = weights.sum()
        fused_box     = (boxes * weights[:, None]).sum(axis=0) / total_w
        fused_score   = total_w / len(cluster['scores'])
        fused_label   = cluster['labels'][0]
        best_mask_idx = int(np.argmax(cluster['scores']))
        fused_mask    = cluster['masks'][best_mask_idx]
        if fused_score >= conf_thresh:
            fused_boxes.append(fused_box.tolist())
            fused_scores.append(fused_score)
            fused_labels.append(fused_label)
            fused_masks.append(fused_mask)
    return fused_boxes, fused_scores, fused_labels, fused_masks


def run_v8(image_path, conf):
    from ultralytics import YOLO
    model   = YOLO(V8_WEIGHTS)
    results = model.predict(source=image_path, conf=conf, verbose=False)
    result  = results[0]
    img     = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w    = img.shape[:2]
    boxes, scores, labels, masks = [], [], [], []
    if result.boxes is not None:
        for i in range(len(result.boxes)):
            x1, y1, x2, y2 = result.boxes.xyxy[i].cpu().numpy()
            boxes.append([x1/w, y1/h, x2/w, y2/h])
            scores.append(float(result.boxes.conf[i]))
            labels.append(int(result.boxes.cls[i]))
            masks.append(result.masks.data[i].cpu().numpy()
                         if result.masks is not None else None)
    return boxes, scores, labels, masks, result


def head_direction_from_detections(fused_boxes, fused_labels, body_box):
    tail_cx = None
    body_cx = None
    for box, label in zip(fused_boxes, fused_labels):
        cx = (box[0] + box[2]) / 2
        if label == 2:
            tail_cx = cx
        elif label == 1:
            body_cx = cx
    if tail_cx is not None and body_cx is not None:
        return tail_cx < body_cx
    if tail_cx is not None:
        return tail_cx < 0.5
    return None


def head_direction_from_texture(texture_map, body_box, img_w, img_h):
    if body_box is None:
        left_tex  = np.sum(texture_map[:, :img_w//2] > 40)
        right_tex = np.sum(texture_map[:, img_w//2:] > 40)
        return right_tex >= left_tex
    x1, y1, x2, y2 = body_box
    bw = x2 - x1
    left_tex  = np.sum(texture_map[y1:y2, x1:x1+int(bw*0.25)] > 40)
    right_tex = np.sum(texture_map[y1:y2, x2-int(bw*0.25):x2] > 40)
    return right_tex >= left_tex


def detect_wen_by_hsv(img, fish_mask, head_is_right, img_w, img_h, fish_area):
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    wen1 = cv2.inRange(hsv, np.array([0,   60, 60]),  np.array([25,  255, 255]))
    wen2 = cv2.inRange(hsv, np.array([155, 60, 60]),  np.array([180, 255, 255]))
    wen3 = cv2.inRange(hsv, np.array([25,  60, 60]),  np.array([40,  255, 255]))
    wen_hsv = cv2.bitwise_or(wen1, cv2.bitwise_or(wen2, wen3))
    wen_hsv = cv2.bitwise_and(wen_hsv, fish_mask)
    wen_region = np.zeros((img_h, img_w), np.uint8)
    if head_is_right:
        wen_region[:, int(img_w * 0.75):] = 255
    else:
        wen_region[:, :int(img_w * 0.25)] = 255
    wen_hsv = cv2.bitwise_and(wen_hsv, wen_region)
    k       = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    wen_hsv = cv2.morphologyEx(wen_hsv, cv2.MORPH_CLOSE, k, iterations=2)
    wen_hsv = cv2.morphologyEx(wen_hsv, cv2.MORPH_OPEN,  k, iterations=1)
    contours, _ = cv2.findContours(wen_hsv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c    = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 500:
        return None
    if fish_area > 0 and area > fish_area * 0.35:
        return None
    x, y, ww, hh = cv2.boundingRect(c)
    return [x, y, x + ww, y + hh]


def calculate_colour_symmetry(img_bgr, fish_mask, bbox):
    # 越 balance（左右颜色对称）越高分
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(img_bgr.shape[1], x2); y2 = min(img_bgr.shape[0], y2)
    roi      = img_bgr[y1:y2, x1:x2].copy()
    mask_roi = fish_mask[y1:y2, x1:x2]
    if roi.size == 0 or mask_roi.size == 0:
        return 5.0
    roi[mask_roi == 0] = 0
    mid  = (x2 - x1) // 2
    left = roi[:, :mid];      right = roi[:, mid:]
    ml   = mask_roi[:, :mid]; mr    = mask_roi[:, mid:]
    if np.sum(ml > 0) < 100 or np.sum(mr > 0) < 100:
        return 5.0
    hsv_l = cv2.cvtColor(left,  cv2.COLOR_BGR2HSV)
    hsv_r = cv2.cvtColor(right, cv2.COLOR_BGR2HSV)
    h_l   = cv2.calcHist([hsv_l], [0,1], ml, [50,60], [0,180,0,256])
    h_r   = cv2.calcHist([hsv_r], [0,1], mr, [50,60], [0,180,0,256])
    cv2.normalize(h_l, h_l, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(h_r, h_r, 0, 1, cv2.NORM_MINMAX)
    sim = cv2.compareHist(h_l, h_r, cv2.HISTCMP_CORREL)
    # 严格映射：对称度低惩罚重
    if sim < 0.5:
        return round(max(1.0, sim * 6), 1)
    return round(min(10.0, 4.0 + sim * 6), 1)


def calculate_wen_colour_purity(img_bgr, fish_mask, wen_box):
    if wen_box is None:
        return 5.0
    x1, y1, x2, y2 = [int(v) for v in wen_box]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(img_bgr.shape[1], x2); y2 = min(img_bgr.shape[0], y2)
    roi      = img_bgr[y1:y2, x1:x2].copy()
    mask_roi = fish_mask[y1:y2, x1:x2]
    if roi.size == 0:
        return 5.0
    roi[mask_roi == 0] = 0
    hsv    = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    vivid1 = cv2.inRange(hsv, np.array([0,   60, 60]),  np.array([25,  255, 255]))
    vivid2 = cv2.inRange(hsv, np.array([155, 60, 60]),  np.array([180, 255, 255]))
    vivid3 = cv2.inRange(hsv, np.array([25,  60, 60]),  np.array([40,  255, 255]))
    vivid  = cv2.bitwise_or(vivid1, cv2.bitwise_or(vivid2, vivid3))
    wen_fish_px = np.sum(mask_roi > 0)
    if wen_fish_px == 0:
        return 5.0
    vivid_ratio = np.sum(vivid > 0) / wen_fish_px
    score = min(10.0, max(1.0, vivid_ratio * 12))
    return round(float(score), 1)


def wen_ratio_to_score(wen_area, body_area):
    # 越大越高分
    ratio = wen_area / body_area if body_area > 0 else 0
    if ratio >= 0.55:
        return 10.0
    return round(max(1.0, (ratio / 0.55) * 10), 1)


# ═════════════════════════════════════════════
#  CORE INFERENCE
# ═════════════════════════════════════════════
def run_inference(img_raw: np.ndarray, fish_size_cm: float = 10.0) -> dict:
    img  = enhance(img_raw)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]

    # Segmentation pipeline
    fish_mask, texture_map, gradient_map, _ = get_body_mask(img, gray)
    fish_contour = find_largest_contour(fish_mask)
    fish_area    = int(np.sum(fish_mask > 0))

    # Save enhanced image to temp file for YOLO
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        tmp_path = tmp.name
    cv2.imencode('.jpg', img)[1].tofile(tmp_path)

    # YOLO inference
    v8_boxes, v8_scores, v8_labels, v8_masks, _ = run_v8(tmp_path, CONF)
    os.remove(tmp_path)

    # WBF
    fused_boxes, fused_scores, fused_labels, fused_masks = wbf_merge(
        [v8_boxes], [v8_scores], [v8_labels], [v8_masks],
        iou_thresh=IOU_THRESH, conf_thresh=CONF,
    )

    # Identify boxes — FIX 1: 同时记录 wen_mask_seg
    body_box     = None
    wen_box      = None
    wen_mask_seg = None   # ← 新增
    is_oranda    = False
    wen_from_hsv = False

    for box, label, mask in zip(fused_boxes, fused_labels, fused_masks):  # ← 加 mask
        x1 = int(box[0]*w); y1 = int(box[1]*h)
        x2 = int(box[2]*w); y2 = int(box[3]*h)
        pixel_box = [x1, y1, x2, y2]
        if label == 1:
            body_box = pixel_box
        elif label == 0:
            wen_box      = pixel_box
            wen_mask_seg = mask        # ← 记录 wen 的 YOLO mask
        elif label == 3:
            is_oranda = True

    fish_type = 'Oranda' if is_oranda else 'Ranchu'

    # Head direction
    head_is_right = head_direction_from_detections(fused_boxes, fused_labels, body_box)
    if head_is_right is None:
        head_is_right = head_direction_from_texture(texture_map, body_box, w, h)

    # FIX 2: HSV fallback — wen_from_hsv 位置修正
    if wen_box is None:
        wen_box = detect_wen_by_hsv(img, fish_mask, head_is_right, w, h, fish_area)
        if wen_box:
            wen_area_check = (wen_box[2]-wen_box[0]) * (wen_box[3]-wen_box[1])
            if wen_area_check < fish_area * 0.05:
                wen_box = None          # 太小不算
            else:
                wen_from_hsv = True     # ← 正确位置：在 if wen_box 里面

    # Scoring
    body_score   = contour_body_score(fish_contour, is_oranda)
    ref_box      = body_box if body_box else [0, 0, w, h]
    colour_score = calculate_colour_symmetry(img, fish_mask, ref_box)
    wen_purity   = calculate_wen_colour_purity(img, fish_mask, wen_box)

    # FIX 3: wen_score 缩进修正
    wen_score = 5.0
    if wen_box:
        # 优先用 YOLO mask 像素面积，没有就用 bounding box
        if wen_mask_seg is not None:
            wen_area = int(np.sum(wen_mask_seg > 0))
        else:
            wen_area = (wen_box[2]-wen_box[0]) * (wen_box[3]-wen_box[1])
        wen_score = wen_ratio_to_score(wen_area, fish_area if fish_area > 0 else 1)
        wen_score = round(wen_score * 0.7 + wen_purity * 0.3, 1)
        wen_score = float(min(10.0, max(1.0, wen_score)))

    grade, confidence = predict_grade(fish_size_cm, fish_type, wen_score, body_score, colour_score)

    # Draw annotated image
    debug = img_raw.copy()
    if fish_mask is not None and np.sum(fish_mask > 0) > 0:
        overlay = debug.copy()
        overlay[fish_mask > 0] = (
            overlay[fish_mask > 0] * 0.6 + np.array([0, 80, 0]) * 0.4
        ).astype(np.uint8)
        debug = cv2.addWeighted(debug, 0.8, overlay, 0.2, 0)

    if fish_contour is not None:
        cv2.drawContours(debug, [fish_contour], -1, (0, 255, 128), 2)

    for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
        x1 = int(box[0]*w); y1 = int(box[1]*h)
        x2 = int(box[2]*w); y2 = int(box[3]*h)
        col  = COLORS.get(label, (255,255,255))
        name = CLASS_NAMES.get(label, str(label))
        cv2.rectangle(debug, (x1,y1), (x2,y2), col, 2)
        cv2.putText(debug, f"{name} {score:.2f}",
                    (x1, max(y1-8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    if wen_box and wen_from_hsv:
        x1, y1, x2, y2 = wen_box
        cv2.rectangle(debug, (x1,y1), (x2,y2), (255,255,0), 2)
        cv2.putText(debug, "wen(HSV)", (x1, max(y1-8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

    cv2.putText(debug, f"Type  : {fish_type}",       (10, 30),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    cv2.putText(debug, f"Wen   : {wen_score}/10",    (10, 60),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
    cv2.putText(debug, f"Body  : {body_score}/10",   (10, 90),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),   2)
    cv2.putText(debug, f"Colour: {colour_score}/10", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,165,0), 2)
    cv2.putText(debug, f"Purity: {wen_purity}/10",   (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,0), 1)
    cv2.putText(debug, f"GRADE : {grade}",           (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255),   3)

    # Encode result image to base64
    _, buf     = cv2.imencode('.jpg', debug, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_base64 = base64.b64encode(buf.tobytes()).decode('utf-8')

    return {
        'type'        : fish_type,
        'wen_score'   : wen_score,
        'body_score'  : body_score,
        'colour_score': colour_score,
        'wen_purity'  : wen_purity,
        'grade'       : grade,
        'ml_accuracy'  : f"{confidence:.2f}%",
        'result_image': img_base64,
    }


# ═════════════════════════════════════════════
#  API ENDPOINTS
# ═════════════════════════════════════════════

@app.get("/")
def root():
    return {"message": "GoldEye API is running", "version": "1.0"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    image: UploadFile = File(...),
    size : float      = Form(default=10.0),
):
    """
    Analyze a goldfish image.

    - **image**: JPG or PNG image file
    - **size**: Fish size in cm (optional, default 10.0)

    Returns scores, grade, and annotated result image (base64).
    """
    if image.content_type not in ["image/jpeg", "image/jpg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {image.content_type}. Only JPG/PNG allowed."
        )

    contents = await image.read()
    nparr    = np.frombuffer(contents, np.uint8)
    img_raw  = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_raw is None:
        raise HTTPException(status_code=400, detail="Cannot decode image.")

    try:
        result = run_inference(img_raw, fish_size_cm=size)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    return AnalyzeResponse(**result)


# ─────────────────────────────────────────────
#  Run directly
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)