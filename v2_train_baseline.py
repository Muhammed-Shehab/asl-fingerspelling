import os
import glob
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FEAT = "v2_data/features"


def summarize(a):
    # a has shape (32 frames, 142 features)
    segs = a.reshape(4, 8, 142).mean(axis=1).flatten()   # 4 time segments
    return np.concatenate([segs, a.std(axis=0), a.max(axis=0), a.min(axis=0)])


def load(split):
    X, y, g = [], [], []
    for f in sorted(glob.glob(f"{FEAT}/{split}/*.npy")):
        gloss, pid = os.path.basename(f).split("__")[:2]
        X.append(summarize(np.load(f)))
        y.append(gloss)
        g.append(pid)
    return np.array(X), np.array(y), np.array(g)


Xtr, ytr, gtr = load("train")
Xva, yva, gva = load("val")
Xte, yte, gte = load("test")
print("clips  train:", len(ytr), " val:", len(yva), " test:", len(yte))
print("chance level with 5 signs: 20%\n")

Xall = np.vstack([Xtr, Xva])
yall = np.concatenate([ytr, yva])
gall = np.concatenate([gtr, gva])

models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
    "LinearSVM": make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1, probability=True)),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=2),
    "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=0.01,
                                                       max_iter=1000, random_state=42)),
}

cv = GroupKFold(n_splits=5)
best_name, best_score = None, -1
for name, m in models.items():
    s = cross_val_score(m, Xall, yall, groups=gall, cv=cv)
    print(f"{name:13s} grouped 5-fold CV accuracy: {s.mean() * 100:5.1f}%  (folds: {np.round(s * 100).astype(int)})")
    if s.mean() > best_score:
        best_name, best_score = name, s.mean()

print("\nBest by cross-validation:", best_name)
model = models[best_name]
model.fit(Xall, yall)
pred = model.predict(Xte)
acc = accuracy_score(yte, pred)
print(f"\nTEST accuracy on {len(yte)} clips of unseen signers: {acc * 100:.1f}%")
print("(one clip is worth about", round(100 / len(yte), 1), "percentage points)\n")
print(classification_report(yte, pred, zero_division=0))

labels = sorted(set(yall))
print("Confusion matrix (rows = true, columns = predicted):")
print("labels:", labels)
print(confusion_matrix(yte, pred, labels=labels))

os.makedirs("models", exist_ok=True)
joblib.dump({"model": model, "classes": labels}, "models/word_baseline.joblib")
print("\nSaved models/word_baseline.joblib (ignored by Git)")
