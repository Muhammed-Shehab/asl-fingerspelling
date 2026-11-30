import os
import sys
import csv
import glob
import time
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

BASE = os.path.expanduser("~/Downloads/ASL_Citizen")
OUT = "v2_data"
WORDS = ["SORRY", "WHO", "TALK1", "ONEMORE1", "HELLO", "WHY", "STOP", "THANKYOU", "ONE", "LETMESEE"]
T = 32            # frames kept per clip
STRIDE = 2        # run hand detection on every 2nd frame
MAXW = 640        # shrink frames to this width
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]   # nose, shoulders, elbows, wrists
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None


def load_rows():
    frames = []
    for f in glob.glob(BASE + "/**/*.csv", recursive=True):
        n = os.path.basename(f).lower()
        s = "train" if n.startswith("train") else "val" if n.startswith("val") else "test" if n.startswith("test") else None
        if s is None:
            continue
        d = pd.read_csv(f, sep=None, engine="python")
        d["split"] = s
        frames.append(d)
    df = pd.concat(frames)
    df["g"] = df["Gloss"].astype(str).str.upper().str.replace(" ", "")
    df = df[df.g.isin(WORDS)].copy()
    df = df.rename(columns={"Video file": "video", "Participant ID": "pid"})
    df["path"] = [os.path.join(BASE, "videos", v) for v in df["video"]]
    df = df[[os.path.exists(p) for p in df["path"]]]
    return df.reset_index(drop=True)


def process_clip(row, hands, pose):
    cap = cv2.VideoCapture(row.path)
    imgs = []
    k = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if k % STRIDE == 0:
            h, w = fr.shape[:2]
            if w > MAXW:
                fr = cv2.resize(fr, (MAXW, int(h * MAXW / w)))
            imgs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        k += 1
    cap.release()
    if len(imgs) < 8:
        return None, "too few frames"

    # pass 1: hands on every STRIDE-th frame (slot 0 = Left, slot 1 = Right)
    raw = []
    for im in imgs:
        res = hands.process(im)
        d = {0: None, 1: None}
        if res.multi_hand_landmarks and res.multi_handedness:
            for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                slot = 0 if hd.classification[0].label == "Left" else 1
                d[slot] = np.array([[l.x, l.y, l.z] for l in hl.landmark], dtype=np.float32)
        raw.append(d)

    # keep only the part of the clip where hands are visible
    active = [i for i, d in enumerate(raw) if d[0] is not None or d[1] is not None]
    if not active:
        return None, "no hands found"
    lo, hi = active[0], active[-1]
    chosen = np.linspace(lo, hi, T).round().astype(int)

    # pass 2: pose, only on the chosen frames
    pose_cache = {}
    for i in set(chosen.tolist()):
        r = pose.process(imgs[i])
        if r.pose_landmarks:
            lm = r.pose_landmarks.landmark
            pose_cache[i] = np.array([[lm[j].x, lm[j].y] for j in POSE_IDS], dtype=np.float32)
    if not pose_cache:
        return None, "no pose found"

    # body reference for this clip: shoulder midpoint and shoulder width
    mids = np.array([(p[1] + p[2]) / 2 for p in pose_cache.values()])
    widths = np.array([np.linalg.norm(p[1] - p[2]) for p in pose_cache.values()])
    center = np.median(mids, axis=0)
    scale = float(np.median(widths))
    if scale < 1e-3:
        return None, "bad shoulder width"
    med_pose = np.median(np.array(list(pose_cache.values())), axis=0)

    # per frame: left hand (63) + right hand (63) + 2 presence flags + pose (14) = 142
    feats = np.zeros((T, 142), dtype=np.float32)
    for t, i in enumerate(chosen):
        for slot in (0, 1):
            h = raw[i][slot]
            if h is not None:
                p = h.copy()
                p[:, :2] = (p[:, :2] - center) / scale
                p[:, 2] = p[:, 2] / scale
                feats[t, slot * 63:(slot + 1) * 63] = p.flatten()
                feats[t, 126 + slot] = 1.0
        pp = pose_cache.get(i, med_pose)
        feats[t, 128:142] = ((pp - center) / scale).flatten()

    hand_pct = float(np.mean([(raw[i][0] is not None or raw[i][1] is not None) for i in chosen]))
    pose_pct = len(pose_cache) / len(set(chosen.tolist()))
    info = {"frames": len(imgs), "lo": int(lo), "hi": int(hi),
            "hand_pct": round(hand_pct, 2), "pose_pct": round(pose_pct, 2)}
    return feats, info


def log_row(path, rec):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["split", "gloss", "participant", "video", "frames",
                        "active_lo", "active_hi", "hand_pct", "pose_pct", "seconds"])
        w.writerow(rec)


def main():
    os.makedirs(OUT + "/features", exist_ok=True)
    df = load_rows().sample(frac=1, random_state=0).reset_index(drop=True)
    print("clips selected:", len(df), "|", df.groupby("split").size().to_dict())
    times = []
    done = 0
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                  model_complexity=1, min_detection_confidence=0.5) as hands, \
         mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0,
                                min_detection_confidence=0.5) as pose:
        for row in df.itertuples():
            if os.path.exists(OUT + "/STOP"):
                print("STOP file found, finishing.")
                break
            if LIMIT is not None and done >= LIMIT:
                break
            sub = f"{OUT}/features/{row.split}"
            os.makedirs(sub, exist_ok=True)
            stem = os.path.splitext(row.video)[0].replace(" ", "_")
            out = f"{sub}/{row.g}__{row.pid}__{stem}.npy"
            if os.path.exists(out):
                continue
            t0 = time.time()
            feats, info = process_clip(row, hands, pose)
            dt = time.time() - t0
            if feats is None:
                print(f"SKIP {row.g} {row.video}: {info}")
                continue
            np.save(out, feats)
            log_row(OUT + "/manifest.csv", [row.split, row.g, row.pid, row.video, info["frames"],
                                            info["lo"], info["hi"], info["hand_pct"], info["pose_pct"], round(dt, 1)])
            done += 1
            times.append(dt)
            print(f"[{done}] {row.split:5s} {row.g:9s} {dt:4.1f}s  hands={info['hand_pct']}  pose={info['pose_pct']}")
            if len(times) > 5 and dt > 2.5 * float(np.median(times[:5])):
                print("Slower than usual - pausing 45 s so the laptop can cool.")
                time.sleep(45)
            if done % 20 == 0:
                print("Short cooling pause (10 s)")
                time.sleep(10)
            time.sleep(0.3)
    total = len(glob.glob(OUT + "/features/*/*.npy"))
    print("done in this run:", done, "| feature files in total:", total, "of", len(df))


main()
