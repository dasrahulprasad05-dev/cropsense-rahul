"""
CropSense - Voting Ensemble Training Script
Run once: python train_model.py
Saves model + label encoder to model/
"""
import os, pickle, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH  = "crop_recommendation.csv"
MODEL_DIR  = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
X  = df[['N','P','K','temperature','humidity','ph','rainfall']].values
y  = df['label'].values

le = LabelEncoder()
y_enc = le.fit_transform(y)

# ── Split ─────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# ── Scale ─────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Build Voting Ensemble ─────────────────────────────────────────────────────
rf  = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)
svc = SVC(kernel='rbf', probability=True, C=10, gamma='scale', random_state=42)
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
gb  = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42)

voting_clf = VotingClassifier(
    estimators=[('rf', rf), ('svc', svc), ('knn', knn), ('gb', gb)],
    voting='soft'
)

print("Training Voting Ensemble (RF + SVC + KNN + GB)…")
voting_clf.fit(X_train_s, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = voting_clf.predict(X_test_s)
acc    = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.4f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── Save ──────────────────────────────────────────────────────────────────────
with open(f"{MODEL_DIR}/voting_clf.pkl",   "wb") as f: pickle.dump(voting_clf, f)
with open(f"{MODEL_DIR}/scaler.pkl",       "wb") as f: pickle.dump(scaler, f)
with open(f"{MODEL_DIR}/label_encoder.pkl","wb") as f: pickle.dump(le, f)

meta = {
    "accuracy":     round(acc * 100, 4),
    "n_crops":      int(len(le.classes_)),
    "crop_classes": list(le.classes_),
    "features":     ['N','P','K','temperature','humidity','ph','rainfall'],
    "model_type":   "VotingClassifier (RF + SVC + KNN + GradientBoosting)",
    "train_samples": int(len(X_train)),
    "test_samples":  int(len(X_test)),
}
with open(f"{MODEL_DIR}/meta.json", "w") as f: json.dump(meta, f, indent=2)

print(f"\n✅ Model saved to {MODEL_DIR}/")
print(f"   Crops: {len(le.classes_)}")
