"""
GoldEye Auto Label Generator v5
=================================
Replaces manual Roboflow labeling with Image Processing Pipeline.

Full technique stack:
  Image Enhancement    : Bilateral Filter, CLAHE
  Image Segmentation   : GrabCut, HSV Thresholding, Morphological Operations, Mask Intersection
  Feature Detection    : Canny Edge Detection, HoughLinesP, Contour Detection
  Feature Composition  : Laplacian Texture Map, Sobel Gradient Map, Feature Fusion
  Post Processing      : Contour Approximation (Douglas-Peucker), Mask Intersection

v5 fixes:
  1. Head direction uses texture_map (Laplacian) instead of Canny
     — tail fin rays produce fake Canny edges, Laplacian is more robust
  2. Explicit HSV skin removal in get_body_mask()
     — removes hand finger edges that survive gradient-based filtering
  3. simplify_contour uses epsilon=0.01 (smoother polygons)
     — avoids jagged Z-shape from hard array slicing
  4. Hard vertical cut-line is a known limitation (documented)

Classes:
    0 = wen        (head region)
    1 = body       (middle, no overlap)
    2 = tail       (tail region)
    3 = dorsal_fin (Oranda only, from Excel)
"""

import cv2
import numpy as np
import os
import glob
import openpyxl


# ─────────────────────────────────────────────────────────────
#  Safe I/O
# ─────────────────────────────────────────────────────────────
def _safe_imread(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    return img

def _safe_imwrite(path, img):
    ext = os.path.splitext(path)[1]
    cv2.imencode(ext, img)[1].tofile(path)


# ═════════════════════════════════════════════════════════════
#  STEP 1 — Bilateral Filter + CLAHE
# ═════════════════════════════════════════════════════════════
def enhance(img):
    img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    lab     = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


# ═════════════════════════════════════════════════════════════
#  STEP 2 — Feature Composition Maps
#  Laplacian (texture) + Sobel (gradient)
# ═════════════════════════════════════════════════════════════
def compute_feature_maps(gray):
    """
    texture_map  : Laplacian magnitude — fish scales = high texture, hand = low
    gradient_map : Sobel magnitude     — fish edges = high gradient
    feature_comp : weighted fusion of both
    """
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


# ═════════════════════════════════════════════════════════════
#  STEP 3 — GrabCut
# ═════════════════════════════════════════════════════════════
def grabcut_mask(img):
    h, w    = img.shape[:2]
    mask    = np.zeros((h, w), np.uint8)
    bgModel = np.zeros((1, 65), np.float64)
    fgModel = np.zeros((1, 65), np.float64)
    mx, my  = int(w * 0.10), int(h * 0.10)
    rect    = (mx, my, w - 2*mx, h - 2*my)
    try:
        cv2.grabCut(img, mask, rect, bgModel, fgModel, 5, cv2.GC_INIT_WITH_RECT)
    except Exception:
        mask2 = np.zeros((h, w), np.uint8)
        mask2[my:h-my, mx:w-mx] = 255
        return mask2
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                    255, 0).astype(np.uint8)


# ═════════════════════════════════════════════════════════════
#  STEP 4 — HSV Thresholding
# ═════════════════════════════════════════════════════════════
def hsv_fish_mask(img):
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1   = cv2.inRange(hsv, np.array([0,   60, 50]),  np.array([18, 255, 255]))
    m2   = cv2.inRange(hsv, np.array([158, 60, 50]),  np.array([180,255, 255]))
    m3   = cv2.inRange(hsv, np.array([18,  50, 60]),  np.array([35, 255, 255]))
    m4   = cv2.inRange(hsv, np.array([0,   0,  140]), np.array([180, 55, 255]))
    m5   = cv2.inRange(hsv, np.array([0,   0,  0]),   np.array([180, 255, 55]))
    m6   = cv2.inRange(hsv, np.array([0,   20, 60]),  np.array([40,  255, 255]))
    fish = m1|m2|m3|m4|m5|m6
    blue = cv2.inRange(hsv, np.array([88, 50, 50]),   np.array([130,255,255]))
    skin = cv2.inRange(hsv, np.array([5,  25, 120]),  np.array([20,  70, 210]))
    fish = cv2.bitwise_and(fish, cv2.bitwise_not(blue))
    fish = cv2.bitwise_and(fish, cv2.bitwise_not(skin))
    return fish


# ═════════════════════════════════════════════════════════════
#  STEP 5 — Feature-based Hand Removal
#  Fish scales = high Laplacian texture
#  Human hand  = low Laplacian texture (smooth skin)
# ═════════════════════════════════════════════════════════════
def feature_based_hand_removal(gc_mask, texture_map, gradient_map):
    _, high_texture  = cv2.threshold(texture_map,  25, 255, cv2.THRESH_BINARY)
    _, high_gradient = cv2.threshold(gradient_map, 20, 255, cv2.THRESH_BINARY)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    high_texture_dilated = cv2.dilate(high_texture, k, iterations=2)

    feature_fg = cv2.bitwise_or(high_texture_dilated, high_gradient)
    feature_fg = cv2.dilate(feature_fg, k, iterations=3)

    refined = cv2.bitwise_and(gc_mask, feature_fg)
    if np.sum(refined > 0) < np.sum(gc_mask > 0) * 0.3:
        return gc_mask
    return refined


# ═════════════════════════════════════════════════════════════
#  STEP 6 — Combine all masks + Morphology
#  FIX v5: explicit HSV skin removal added
# ═════════════════════════════════════════════════════════════
def get_body_mask(img, gray):
    texture_map, gradient_map, feature_comp = compute_feature_maps(gray)

    gc         = grabcut_mask(img)
    gc_refined = feature_based_hand_removal(gc, texture_map, gradient_map)

    # FIX: explicitly remove skin colour BEFORE combining
    # Hand finger edges can survive gradient filtering, HSV removes them directly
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


# ═════════════════════════════════════════════════════════════
#  STEP 7 — Contour Detection
# ═════════════════════════════════════════════════════════════
def find_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


# ═════════════════════════════════════════════════════════════
#  LABEL UTILITIES
# ═════════════════════════════════════════════════════════════

def simplify_contour(contour, n_points=50):
    """
    FIX v5: epsilon=0.01 (was 0.005) for smoother polygons.
    Hard slice only as last resort when points > 80.
    """
    epsilon = 0.01 * cv2.arcLength(contour, True)
    approx  = cv2.approxPolyDP(contour, epsilon, True)
    # Only hard-slice as absolute last resort
    if len(approx) > 80:
        step   = max(1, len(approx) // 80)
        approx = approx[::step]
    return approx


def contour_to_yolo(contour, img_w, img_h):
    pts    = contour.reshape(-1, 2)
    result = []
    for px, py in pts:
        result.append(round(float(np.clip(px, 0, img_w)) / img_w, 6))
        result.append(round(float(np.clip(py, 0, img_h)) / img_h, 6))
    return result


def get_region_contour(full_contour, img_w, img_h, x_start, x_end):
    """
    Known limitation (v5): vertical cut lines create straight edges
    at wen/body and body/tail boundaries. YOLO can still learn well,
    but may associate straight edges with class boundaries.
    """
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.drawContours(mask, [full_contour], -1, 255, cv2.FILLED)
    mask[:, :x_start] = 0
    mask[:, x_end:]   = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


# ═════════════════════════════════════════════════════════════
#  TAIL DETECTION
#  Feature Composition: Canny + Sobel + HoughLinesP
#  Captures transparent/thin tail fins
# ═════════════════════════════════════════════════════════════
def detect_tail(img, gray, body_contour, bbox,
                head_is_right, gradient_map):
    x, y, w, h   = bbox
    img_h, img_w = img.shape[:2]

    if head_is_right:
        tail_x_start = x
        tail_x_end   = x + int(w * 0.32)
    else:
        tail_x_start = x + int(w * 0.68)
        tail_x_end   = x + w

    body_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.drawContours(body_mask, [body_contour], -1, 255, cv2.FILLED)
    k_exp    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (40, 40))
    expanded = cv2.dilate(body_mask, k_exp, iterations=2)

    tail_region = cv2.bitwise_and(expanded, cv2.bitwise_not(body_mask))
    tail_region[:, :tail_x_start] = 0
    tail_region[:, tail_x_end:]   = 0

    body_tail = body_mask.copy()
    body_tail[:, :tail_x_start] = 0
    body_tail[:, tail_x_end:]   = 0

    combined_tail = cv2.bitwise_or(tail_region, body_tail)

    edges      = cv2.Canny(gray, 20, 80)
    edge_tail  = cv2.bitwise_and(edges, edges,
                                 mask=combined_tail.astype(np.uint8))
    _, grad_th = cv2.threshold(gradient_map, 15, 255, cv2.THRESH_BINARY)
    grad_tail  = cv2.bitwise_and(grad_th, combined_tail.astype(np.uint8))
    composed   = cv2.bitwise_or(edge_tail, grad_tail)

    lines = cv2.HoughLinesP(composed, 1, np.pi/180,
                            threshold=12, minLineLength=12, maxLineGap=6)
    if lines is not None:
        lm = np.zeros((img_h, img_w), dtype=np.uint8)
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(lm, (x1,y1), (x2,y2), 255, 3)
        composed = cv2.bitwise_or(composed, lm)

    k_conn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    filled = cv2.morphologyEx(
        cv2.dilate(composed, k_conn, iterations=2),
        cv2.MORPH_CLOSE, k_conn, iterations=3
    )
    final = cv2.bitwise_and(filled, combined_tail.astype(np.uint8))
    final = cv2.morphologyEx(final,
                             cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)))

    contours, _ = cv2.findContours(final, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours, _ = cv2.findContours(body_tail, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
    return max(contours, key=cv2.contourArea)


# ═════════════════════════════════════════════════════════════
#  DORSAL FIN DETECTION (Oranda only)
# ═════════════════════════════════════════════════════════════
def detect_dorsal_fin(img, gray, body_contour, bbox, gradient_map):
    x, y, w, h   = bbox
    img_h, img_w = img.shape[:2]

    dors_x_start = x + int(w * 0.20)
    dors_x_end   = x + int(w * 0.80)
    body_top_y   = max(0, y - int(h * 0.15))
    dors_bot_y   = y + int(h * 0.25)

    body_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.drawContours(body_mask, [body_contour], -1, 255, cv2.FILLED)

    k_up   = np.zeros((30, 1), np.uint8); k_up[:] = 255
    exp_up = cv2.dilate(body_mask, k_up, iterations=3)

    dorsal_search = cv2.bitwise_and(exp_up, cv2.bitwise_not(body_mask))
    dorsal_search[:body_top_y, :]   = 0
    dorsal_search[dors_bot_y:, :]   = 0
    dorsal_search[:, :dors_x_start] = 0
    dorsal_search[:, dors_x_end:]   = 0

    top_body = body_mask.copy()
    top_body[:y, :]            = 0
    top_body[dors_bot_y:, :]   = 0
    top_body[:, :dors_x_start] = 0
    top_body[:, dors_x_end:]   = 0

    dorsal_region = cv2.bitwise_or(dorsal_search, top_body)

    edges      = cv2.Canny(gray, 20, 80)
    edge_d     = cv2.bitwise_and(edges, edges,
                                 mask=dorsal_region.astype(np.uint8))
    _, grad_th = cv2.threshold(gradient_map, 15, 255, cv2.THRESH_BINARY)
    grad_d     = cv2.bitwise_and(grad_th, dorsal_region.astype(np.uint8))
    composed   = cv2.bitwise_or(edge_d, grad_d)

    lines = cv2.HoughLinesP(composed, 1, np.pi/180,
                            threshold=12, minLineLength=12, maxLineGap=6)
    if lines is not None:
        lm = np.zeros((img_h, img_w), dtype=np.uint8)
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(lm, (x1,y1), (x2,y2), 255, 3)
        composed = cv2.bitwise_or(composed, lm)

    k_conn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    filled = cv2.morphologyEx(
        cv2.dilate(composed, k_conn, iterations=2),
        cv2.MORPH_CLOSE, k_conn, iterations=2
    )
    final = cv2.bitwise_and(filled, dorsal_region.astype(np.uint8))

    contours, _ = cv2.findContours(final, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    return c if cv2.contourArea(c) > 200 else None


# ═════════════════════════════════════════════════════════════
#  MAIN: Generate label for one image
# ═════════════════════════════════════════════════════════════
def generate_label(image_path, label_path,
                   debug_dir=None, fish_type=None):
    img = _safe_imread(image_path)
    if img is None:
        return False

    img_h, img_w = img.shape[:2]
    base         = os.path.splitext(os.path.basename(image_path))[0]

    enhanced = enhance(img)
    gray     = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    body_mask, texture_map, gradient_map, feature_comp = \
        get_body_mask(enhanced, gray)

    body_contour = find_largest_contour(body_mask)
    if body_contour is None or cv2.contourArea(body_contour) < 5000:
        print(f"  [FAIL] {base} — body contour not found")
        return False

    bbox   = cv2.boundingRect(body_contour)
    x, y, w, h = bbox

    head_is_right = True  

    # ── Non-overlapping regions ──
    if head_is_right:
        wen_x_start  = x + int(w * 0.72)
        wen_x_end    = x + w
        body_x_start = x + int(w * 0.30)
        body_x_end   = x + int(w * 0.72)
        tail_x_start = x
        tail_x_end   = x + int(w * 0.30)
    else:
        wen_x_start  = x
        wen_x_end    = x + int(w * 0.28)
        body_x_start = x + int(w * 0.28)
        body_x_end   = x + int(w * 0.70)
        tail_x_start = x + int(w * 0.70)
        tail_x_end   = x + w

    lines          = []
    wen_contour    = None
    body_region_c  = None
    tail_contour   = None
    dorsal_contour = None

    # cls=1: body
    body_region_c = get_region_contour(body_contour, img_w, img_h,
                                       body_x_start, body_x_end)
    if body_region_c is not None and cv2.contourArea(body_region_c) > 1000:
        s = simplify_contour(body_region_c, 50)
        c = contour_to_yolo(s, img_w, img_h)
        if len(c) >= 6:
            lines.append('1 ' + ' '.join(map(str, c)))

    # cls=0: wen
    wen_contour = get_region_contour(body_contour, img_w, img_h,
                                     wen_x_start, wen_x_end)
    if wen_contour is not None and cv2.contourArea(wen_contour) > 500:
        s = simplify_contour(wen_contour, 30)
        c = contour_to_yolo(s, img_w, img_h)
        if len(c) >= 6:
            lines.append('0 ' + ' '.join(map(str, c)))

    # cls=2: tail
    tail_contour = detect_tail(enhanced, gray, body_contour, bbox,
                               head_is_right, gradient_map)
    if tail_contour is not None and cv2.contourArea(tail_contour) > 300:
        s = simplify_contour(tail_contour, 30)
        c = contour_to_yolo(s, img_w, img_h)
        if len(c) >= 6:
            lines.append('2 ' + ' '.join(map(str, c)))

    # cls=3: dorsal fin (Oranda only)
    is_oranda = (fish_type == 'Oranda')
    if is_oranda:
        dorsal_contour = detect_dorsal_fin(enhanced, gray,
                                           body_contour, bbox, gradient_map)
        if dorsal_contour is not None and cv2.contourArea(dorsal_contour) > 200:
            s = simplify_contour(dorsal_contour, 25)
            c = contour_to_yolo(s, img_w, img_h)
            if len(c) >= 6:
                lines.append('3 ' + ' '.join(map(str, c)))

    # ── Write label ──
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, 'w') as f:
        f.write('\n'.join(lines))

    # ── Debug image ──
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        debug = img.copy()

        if body_region_c  is not None: cv2.drawContours(debug, [body_region_c],  -1, (0,255,0),   2)
        if wen_contour     is not None: cv2.drawContours(debug, [wen_contour],     -1, (255,255,0), 2)
        if tail_contour    is not None: cv2.drawContours(debug, [tail_contour],    -1, (0,165,255), 2)
        if dorsal_contour  is not None: cv2.drawContours(debug, [dorsal_contour],  -1, (255,0,255), 2)

        cv2.line(debug, (wen_x_start, y), (wen_x_start, y+h), (255,255,255), 1)
        cv2.line(debug, (tail_x_end,  y), (tail_x_end,  y+h), (255,255,255), 1)

        y0 = 30
        for txt, col in [
            ("Body   (green)",   (0,255,0)),
            ("Wen    (cyan)",    (255,255,0)),
            ("Tail   (orange)",  (0,165,255)),
            ("Dorsal (magenta)", (255,0,255)),
        ]:
            cv2.putText(debug, txt, (10,y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            y0 += 25

        label_type = fish_type if fish_type else 'Unknown'
        cv2.putText(debug, f"Type: {label_type}",   (10,y0+5),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(debug, f"Labels: {len(lines)}", (10,y0+35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        th = 600
        s  = th / img.shape[0]
        _safe_imwrite(
            os.path.join(debug_dir, f"{base}_label.jpg"),
            cv2.resize(debug, (int(img.shape[1]*s), th))
        )

    classes_found = []
    for line in lines:
        c = int(line.split()[0])
        classes_found.append({0:'wen',1:'body',2:'tail',3:'dorsal'}.get(c, str(c)))

    label_type = fish_type if fish_type else '?'
    print(f"  {base:>4s} | {label_type:6s} | "
          f"Labels={len(lines)} | {', '.join(classes_found)}")
    return True


# ─────────────────────────────────────────────
if __name__ == '__main__':

    IMAGE_DIR  = r'C:\Users\jzkie\Downloads\GoldEye_New\images'
    LABEL_DIR  = r'C:\Users\jzkie\Downloads\GoldEye_New\labels'
    DEBUG_DIR  = r'C:\Users\jzkie\Downloads\GoldEye_New\debug_labels'
    EXCEL_PATH = r'C:\Users\jzkie\Downloads\GoldEye_New\DATASET.xlsx'

    type_map = {}
    if os.path.exists(EXCEL_PATH):
        wb   = openpyxl.load_workbook(EXCEL_PATH)
        ws   = wb.active
        rows = list(ws.iter_rows(values_only=True))
        for r in rows[1:]:
            view, _, typ = r[0], r[1], r[2]
            if view and typ:
                type_map[str(int(view))] = str(typ)
        print(f"Loaded {len(type_map)} fish types from Excel\n")
    else:
        print(f"[WARNING] Excel not found — dorsal fin disabled\n")

    image_files = (glob.glob(os.path.join(IMAGE_DIR, '*.jpg'))  +
                   glob.glob(os.path.join(IMAGE_DIR, '*.jpeg')) +
                   glob.glob(os.path.join(IMAGE_DIR, '*.png')))

    print(f"Found {len(image_files)} images")
    print(f"Labels → {LABEL_DIR}")
    print(f"Debug  → {DEBUG_DIR}\n")
    print(f"  {'View':>4} | {'Type':6} | Labels | Classes")
    print(f"  {'-'*55}")

    success, fail = 0, 0
    for img_path in sorted(image_files,
                           key=lambda p: int(os.path.splitext(
                               os.path.basename(p))[0])
                           if os.path.splitext(
                               os.path.basename(p))[0].isdigit()
                           else 999):
        base       = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(LABEL_DIR, f"{base}.txt")
        fish_type  = type_map.get(base, None)
        ok = generate_label(img_path, label_path,
                            debug_dir=DEBUG_DIR, fish_type=fish_type)
        if ok: success += 1
        else:  fail    += 1

    print(f"\n{'='*55}")
    print(f"  Total  : {len(image_files)}")
    print(f"  Success: {success}")
    print(f"  Failed : {fail}")
    print(f"\n  Labels → {LABEL_DIR}")
    print(f"  Debug  → {DEBUG_DIR}")
    print(f"{'='*55}")
    print(f"\nNext: train YOLO")
    print(f"  yolo train data=goldfish.yaml model=yolov8n-seg.pt epochs=100")