import time
import collections
import cv2
import numpy as np
import joblib
import mediapipe as mp

MODEL = "models/word_baseline.joblib"
HAND_COMPLEXITY = 1   # set to 0 if the app runs slowly
POSE_EVERY = 3        # run Pose on every 3rd frame while recording
T = 32
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]
START_FRAMES = 3      # hands visible this many frames in a row -> start
END_FRAMES = 8        # hands gone this many frames -> sign finished
MIN_ACTIVE = 10       # minimum frames with hands for a valid sign
MAX_FRAMES = 150      # about 5 seconds
CONF_SHOW = 0.50      # minimum confidence to accept a word
COOLDOWN = 0.8        # seconds to wait after a sign

cv2.setNumThreads(2)


def summarize(a):
    # identical to training: a has shape (32, 142)
    segs = a.reshape(4, 8, 142).mean(axis=1).flatten()
    return np.concatenate([segs, a.std(axis=0), a.max(axis=0), a.min(axis=0)])


def build_features(rec, swap):
    poses = [(i, r["pose"]) for i, r in enumerate(rec) if r["pose"] is not None]
    if not poses:
        return None
    idx_pose = np.array([i for i, _ in poses])
    P = np.array([p for _, p in poses])
    center = np.median((P[:, 1] + P[:, 2]) / 2, axis=0)
    scale = float(np.median(np.linalg.norm(P[:, 1] - P[:, 2], axis=1)))
    if scale < 1e-3:
        return None
    chosen = np.linspace(0, len(rec) - 1, T).round().astype(int)
    feats = np.zeros((T, 142), dtype=np.float32)
    for t, i in enumerate(chosen):
        for slot in (0, 1):
            src = 1 - slot if swap else slot
            h = rec[i]["h"][src]
            if h is not None:
                p = h.copy()
                p[:, :2] = (p[:, :2] - center) / scale
                p[:, 2] = p[:, 2] / scale
                feats[t, slot * 63:(slot + 1) * 63] = p.flatten()
                feats[t, 126 + slot] = 1.0
        j = idx_pose[np.argmin(np.abs(idx_pose - i))]
        feats[t, 128:142] = ((rec[j]["pose"] - center) / scale).flatten()
    return feats


def has_hand(h):
    return h[0] is not None or h[1] is not None


def main():
    model = joblib.load(MODEL)["model"]
    classes = list(model.classes_)
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("Could not open the camera.")
        return

    recent = collections.deque(maxlen=START_FRAMES)
    rec, state, miss, fcount = [], "IDLE", 0, 0
    sentence, last, msg = [], None, "Raise your hand(s) and sign. Lower them to finish."
    swap, cool = False, 0.0
    fps, prev = 0.0, time.time()

    with mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                        model_complexity=HAND_COMPLEXITY,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands, \
         mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0,
                                min_detection_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # raw, not mirrored (as in training)
            res = hands.process(rgb)
            h = {0: None, 1: None}
            vis = frame.copy()
            if res.multi_hand_landmarks and res.multi_handedness:
                for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    slot = 0 if hd.classification[0].label == "Left" else 1
                    h[slot] = np.array([[l.x, l.y, l.z] for l in hl.landmark], dtype=np.float32)
                    mp_draw.draw_landmarks(vis, hl, mp_hands.HAND_CONNECTIONS)
            has = has_hand(h)
            item = {"h": h, "pose": None}

            if state == "IDLE":
                if time.time() < cool:
                    recent.clear()
                else:
                    recent.append(item)
                    if len(recent) == START_FRAMES and all(has_hand(r["h"]) for r in recent):
                        rec, state, miss, fcount = list(recent), "REC", 0, 0
                        msg = ""
            else:
                fcount += 1
                if fcount % POSE_EVERY == 0:
                    pr = pose.process(rgb)
                    if pr.pose_landmarks:
                        lm = pr.pose_landmarks.landmark
                        item["pose"] = np.array([[lm[j].x, lm[j].y] for j in POSE_IDS], dtype=np.float32)
                rec.append(item)
                miss = 0 if has else miss + 1
                if miss >= END_FRAMES or len(rec) >= MAX_FRAMES:
                    if miss > 0:
                        rec = rec[:len(rec) - miss]
                    n_hand = sum(1 for r in rec if has_hand(r["h"]))
                    if n_hand < MIN_ACTIVE:
                        msg = "Too short - try again"
                    else:
                        feats = build_features(rec, swap)
                        if feats is None:
                            msg = "Body not found - step back so your shoulders are visible"
                        else:
                            proba = model.predict_proba(summarize(feats).reshape(1, -1))[0]
                            order = np.argsort(proba)[::-1][:3]
                            last = [(classes[i], float(proba[i])) for i in order]
                            if last[0][1] >= CONF_SHOW:
                                sentence.append(last[0][0])
                                msg = f"Recognized: {last[0][0]}"
                            else:
                                msg = "Not sure - try again"
                    state, rec = "IDLE", []
                    recent.clear()
                    cool = time.time() + COOLDOWN

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            vis = cv2.flip(vis, 1)   # mirror only for display
            col = (0, 0, 255) if state == "REC" else (150, 150, 150)
            cv2.rectangle(vis, (0, 0), (640, 40), (0, 0, 0), -1)
            cv2.putText(vis, ("RECORDING" if state == "REC" else "WAITING"), (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            cv2.putText(vis, f"slots {int(h[0] is not None)}{int(h[1] is not None)}  swap:{'ON' if swap else 'off'}  FPS {fps:.0f}",
                        (230, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            if last:
                y = 75
                for k, (w, p) in enumerate(last):
                    cv2.putText(vis, f"{w}  {p * 100:.0f}%", (10, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9 if k == 0 else 0.6,
                                (0, 255, 0) if k == 0 else (255, 255, 255), 2)
                    y += 35 if k == 0 else 25
            cv2.putText(vis, msg, (10, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
            cv2.putText(vis, " ".join(sentence[-5:]), (10, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(vis, "Q quit | S swap hands | C clear", (380, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            cv2.imshow("v2 - ASL word mode", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                swap = not swap
            if k == ord("c"):
                sentence, last = [], None

    cap.release()
    cv2.destroyAllWindows()


main()
