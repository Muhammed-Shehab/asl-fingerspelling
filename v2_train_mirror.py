import os
import glob
import warnings
import numpy as np
import joblib
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")
FEAT = "v2_data/features"
PERM = [0, 2, 1, 4, 3, 6, 5]   # pose order: nose, shoulders, elbows, wrists -> swap left/right


def mirror_clip(a):
    # a has shape (32, 142): left hand 63 | right hand 63 | 2 presence flags | 7 pose points x 2
    out = np.zeros_like(a)
    for dst, src in ((0, 63), (63, 0)):
        h = a[:, src:src + 63].reshape(-1, 21, 3).copy()
        h[:, :, 0] *= -1                      # flip x
        out[:, dst:dst + 63] = h.reshape(-1, 63)
    out[:, 126] = a[:, 127]
    out[:, 127] = a[:, 126]
    p = a[:, 128:142].reshape(-1, 7, 2)[:, PERM, :].copy()
    p[:, :, 0] *= -1
    out[:, 128:142] = p.reshape(-1, 14)
    return out


def summarize(a):
    segs = a.reshape(4, 8, 142).mean(axis=1).flatten()
    return np.concatenate([segs, a.std(axis=0), a.max(axis=0), a.min(axis=0)])


def load(split, mirror=False):
    X, y, g = [], [], []
    for f in sorted(glob.glob(f"{FEAT}/{split}/*.npy")):
        gloss, pid = os.path.basename(f).split("__")[:2]
        a = np.load(f)
        if mirror:
            a = mirror_clip(a)
        X.append(summarize(a))
        y.append(gloss)
        g.append(pid)
    return np.array(X), np.array(y), np.array(g)


Xtr, ytr, gtr = load("train")
Xva, yva, gva = load("val")
Xte, yte, _ = load("test")
Xtr_m = load("train", True)[0]
Xva_m = load("val", True)[0]
Xte_m = load("test", True)[0]
labels = sorted(set(ytr))
print("clips  train:", len(ytr), " val:", len(yva), " test:", len(yte))
print(f"chance level with {len(labels)} signs: {100 / len(labels):.0f}%\n")

Xall = np.vstack([Xtr, Xva])
yall = np.concatenate([ytr, yva])
gall = np.concatenate([gtr, gva])
Xaug = np.vstack([Xall, Xtr_m, Xva_m])
yaug = np.concatenate([yall, yall])
gaug = np.concatenate([gall, gall])    # a clip and its mirror share one person, so they share a fold

models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
    "LinearSVM": make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1)),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=2),
    "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=0.01,
                                                         max_iter=1000, random_state=42)),
}

cv = GroupKFold(n_splits=5)
best_name, best_score = None, -1
for name, m in models.items():
    s = cross_val_score(m, Xaug, yaug, groups=gaug, cv=cv)
    print(f"{name:13s} grouped 5-fold CV accuracy (with mirrored copies): {s.mean() * 100:5.1f}%")
    if s.mean() > best_score:
        best_name, best_score = name, s.mean()
print("\nBest by cross-validation:", best_name)

mirrored = clone(models[best_name]).fit(Xaug, yaug)
plain = clone(models[best_name]).fit(Xall, yall)


def acc(m, X):
    return accuracy_score(yte, m.predict(X)) * 100


print(f"\nTest clips: {len(yte)}  (one clip is about {100 / len(yte):.1f} points)")
print("                              original test    mirrored test (simulated left-handed)")
print(f"trained WITHOUT mirroring     {acc(plain, Xte):6.1f}%          {acc(plain, Xte_m):6.1f}%")
print(f"trained WITH mirroring        {acc(mirrored, Xte):6.1f}%          {acc(mirrored, Xte_m):6.1f}%")

pred = mirrored.predict(Xte)
print("\nWith mirroring, original test clips:")
print(classification_report(yte, pred, zero_division=0))
print("Confusion matrix (rows = true, columns = predicted):")
print("labels:", labels)
print(confusion_matrix(yte, pred, labels=labels))

os.makedirs("models", exist_ok=True)
joblib.dump({"model": mirrored, "classes": labels}, "models/word_mirror.joblib")
print("\nSaved models/word_mirror.joblib (ignored by Git)")
