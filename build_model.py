import os
import pandas as pd
import openpyxl
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# ── 1. Load DATASET.xlsx ──
DATASET_PATH = 'DATASET.xlsx'   # make sure this file is in the same folder

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Cannot find {DATASET_PATH}\n"
        f"Please put DATASET.xlsx in the same folder as this script."
    )

print(f"Loading {DATASET_PATH}...")
wb = openpyxl.load_workbook(DATASET_PATH)
ws = wb.active
rows = list(ws.iter_rows(values_only=True))

clean = []
for row in rows[1:]:
    view, size, typ, wen, body, colour, formula, price, grade = \
        row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8]
    if all([size, typ, wen, body, colour, price, grade]):
        clean.append({
            'size'  : float(size),
            'type'  : typ,
            'wen'   : float(wen),
            'body'  : float(body),
            'colour': float(colour),
            'grade' : grade,
        })

df = pd.DataFrame(clean)
print(f"  Clean rows: {len(df)}")
print(f"  Grade distribution: {df['grade'].value_counts().to_dict()}")

# ── 2. Feature Engineering ──
df['type_enc']   = (df['type'] == 'Oranda').astype(int)
df['score_sum']  = df['wen'] + df['body'] + df['colour']
df['wen_x_body'] = df['wen'] * df['body']
df['wen_x_col']  = df['wen'] * df['colour']
df['body_x_col'] = df['body'] * df['colour']

feature_cols = [
    'size', 'type_enc', 'wen', 'body', 'colour',
    'score_sum', 'wen_x_body', 'wen_x_col', 'body_x_col'
]

X = df[feature_cols]
y = df['grade']

le = LabelEncoder()
le.fit(['A', 'B', 'C'])
y_enc = le.transform(y)

# ── 3. Train Model ──
print("\nTraining Random Forest model...")
model = RandomForestClassifier(
    n_estimators    = 100,
    max_depth       = 5,
    min_samples_split = 5,
    class_weight    = 'balanced',
    random_state    = 42
)
model.fit(X, y_enc)
print("  Training complete.")

# ── 4. Save Model ──
os.makedirs('goldeye_model', exist_ok=True)
joblib.dump(model,        'goldeye_model/grade_model.pkl')
joblib.dump(le,           'goldeye_model/label_encoder.pkl')
joblib.dump(feature_cols, 'goldeye_model/feature_cols.pkl')

print("\n✅ Model saved to goldeye_model/")
print("   grade_model.pkl")
print("   label_encoder.pkl")
print("   feature_cols.pkl")

# ── 5. Quick sanity check ──
print("\nSanity check:")
test_cases = [
    (13, 'Oranda', 8, 9, 9,  'A'),
    (10, 'Oranda', 7, 8, 10, 'A'),
    (9,  'Ranchu', 2, 3, 4,  'C'),
    (12, 'Oranda', 6, 6, 9,  'B'),
]
all_pass = True
for size, typ, wen, body, col, expected in test_cases:
    row = pd.DataFrame([[
        size,
        1 if typ == 'Oranda' else 0,
        wen, body, col,
        wen + body + col,
        wen * body,
        wen * col,
        body * col,
    ]], columns=feature_cols)
    pred = le.inverse_transform(model.predict(row))[0]
    ok   = "✅" if pred == expected else "❌"
    if pred != expected:
        all_pass = False
    print(f"  {ok} {typ:6s} size={size} wen={wen} body={body} col={col}"
          f"  →  expected={expected}  got={pred}")

print()
if all_pass:
    print("All checks passed! ")
else:
    print("Some checks failed")