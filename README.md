GoldEye Backend - README
=========================

OVERVIEW
--------
GoldEye is a goldfish grading system that uses Computer Vision and
Machine Learning to automatically analyse a goldfish image and output
a grade of A, B, or C.

Supports two goldfish breeds: Oranda and Ranchu.


PROJECT STRUCTURE
-----------------
data_preprossing.py   - Automatic label generation using CV pipeline
preparedataset.py     - Split dataset into train/val and generate YAML
train_seg.py          - Train YOLOv8n-seg model
build_model.py        - Train Random Forest grade classifier
main.py               - FastAPI backend inference server
goldeye_model/        - Saved Random Forest model files
DATASET.xlsx          - Goldfish grading dataset (465 records)


REQUIREMENTS
------------
pip install opencv-python numpy
pip install ultralytics
pip install Pillow
pip install fastapi
pip install uvicorn
pip install python-multipart
pip install openpyxl
pip install scikit-learn
pip install joblib
pip install pandas

PyTorch (CPU):
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu


HOW TO RUN (TRAINING - run once only)
--------------------------------------
Step 1: Generate annotations
    python data_preprossing.py

Step 2: Prepare dataset
    python preparedataset.py

Step 3: Train YOLOv8 model
    python train_seg.py
    - epochs = 100
    - patience = 15
    - Early Stopping triggered at around epoch 75

Step 4: Train Random Forest model
    python build_model.py
    - Reads from DATASET.xlsx
    - Saves model to goldeye_model/


HOW TO RUN (INFERENCE)
-----------------------
Start the FastAPI server:
    python -m uvicorn main:app --host 0.0.0.0 --port 8000

API Endpoint:
    POST /analyze
    - image : JPG or PNG file
    - size  : fish size in cm (optional, default 10.0)

Returns:
    - type         : Oranda or Ranchu
    - wen_score    : 1.0 - 10.0
    - body_score   : 1.0 - 10.0
    - colour_score : 1.0 - 10.0
    - wen_purity   : 1.0 - 10.0
    - grade        : A, B, or C
    - ml_accuracy  : model confidence percentage
    - result_image : annotated image in Base64


SCORING FORMULAS
-----------------
Body Score:
    ratio = max(width, height) / min(width, height)
    score = max(1.0, 10.0 - |ratio - 1.0| x 10)
    Perfect circle = ratio 1.0 = score 10

Colour Score:
    sim = HSV histogram correlation between left and right halves
    if sim < 0.5 : score = sim x 6
    if sim >= 0.5: score = 4.0 + sim x 6
    Perfect symmetry = sim 1.0 = score 10

Wen Score:
    ratio = wen_area / fish_area
    if ratio < 0.05  : size_score = 1.0
    if ratio >= 0.30 : size_score = 10.0
    else             : normalized = (ratio - 0.05) / (0.30 - 0.05)
                       size_score = 1.0 + (normalized ^ 0.8) x 9.0

    purity_score = min(10.0, max(1.0, vivid_ratio x 12))
    final        = size_score x 0.7 + purity_score x 0.3


MODEL FILES
-----------
runs/segment/goldeye_v8/weights/best.pt   - YOLOv8 trained weights
goldeye_model/grade_model.pkl             - Random Forest model
goldeye_model/label_encoder.pkl           - Label encoder (A/B/C)
goldeye_model/feature_cols.pkl            - Feature column names


KNOWN LIMITATIONS
-----------------
- head_is_right is hardcoded to True (all images standardised to
  right-facing orientation)
- ml_accuracy may be low because Random Forest is a Classification
  model, not Regression
- Vertical cut lines at wen/body/tail boundaries create straight
  edges in polygon annotations


NOTES
-----
- Training was done on CPU (AMD Ryzen 5 5625U, 24GB RAM)
- YOLOv8 training took approximately 5 hours
- Dataset: 465 images, 80% train / 20% val
- Random Forest: 465 records, 10 features, 3 classes (A/B/C)
