import cv2
import numpy as np
import csv
import math
import os
from collections import deque

VIDEO_IN = "rgb.avi"
def pick_out_dir(preferred: str | None) -> str:
    # Prefer: alongside input video (if writable), else current working directory
    if preferred and os.path.isdir(preferred) and os.access(preferred, os.W_OK):
        return preferred
    cwd = os.getcwd()
    if os.path.isdir(cwd) and os.access(cwd, os.W_OK):
        return cwd
    return "."

def ensure_writable_path(path: str) -> str:
    # If the target file exists but isn't writable, or directory isn't writable,
    # fallback to a unique filename in the current working directory.
    d = os.path.dirname(path) or "."
    base, ext = os.path.splitext(os.path.basename(path))
    if (not os.path.isdir(d)) or (not os.access(d, os.W_OK)) or (os.path.exists(path) and not os.access(path, os.W_OK)):
        d = os.getcwd() if os.access(os.getcwd(), os.W_OK) else "."
        path = os.path.join(d, f"{base}{ext}")
    if os.path.exists(path) and not os.access(path, os.W_OK):
        for k in range(1, 1000):
            cand = os.path.join(d, f"{base}_{k}{ext}")
            if (not os.path.exists(cand)) or os.access(cand, os.W_OK):
                path = cand
                break
    return path

# Resolve input path early (so we can default outputs next to it)
# (re-assigned again below after resolve_path is defined)
OUT_DIR = None
VIDEO_OUT = None
CSV_OUT = None
def resolve_path(p: str) -> str:
    if os.path.exists(p):
        return p
    alt = os.path.join("/mnt/data", p)
    if os.path.exists(alt):
        return alt
    return p


VIDEO_IN = resolve_path(VIDEO_IN)

# Choose output directory (next to input video if possible) and ensure we can write files
OUT_DIR = pick_out_dir(os.path.dirname(VIDEO_IN) or None)
VIDEO_OUT = ensure_writable_path(os.path.join(OUT_DIR, "ball_detection_output_professional.avi"))
CSV_OUT  = ensure_writable_path(os.path.join(OUT_DIR, "ball_detections_professional.csv"))

cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    raise RuntimeError(f"Nu pot deschide video: {VIDEO_IN}")

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 1e-6:
    fps = 30.0
dt = 1.0 / fps

ret, first = cap.read()
if not ret or first is None:
    raise RuntimeError("Nu pot citi primul frame.")
h, w = first.shape[:2]

# ---------------- TRAJECTORY (trail) ----------------
# Inspired by common OpenCV / HSV ball-tracking pipelines:
# keep last N points and draw a polyline trail.
TRAIL_LEN = 120          # number of OBSERVED points kept (professional: detections only)
TRAIL_MIN_DIST = 3.0    # skip points that are too close (pixels)
TRAIL_BREAK_AFTER_LOST = 2  # if ball was lost for >= this many frames, start a new observed segment

trail_obs = deque(maxlen=TRAIL_LEN)  # items: (x, y) for DETECTIONS ONLY

def add_obs_point(trail, x, y):
    if x is None or y is None:
        return
    if x < 0 or x >= w or y < 0 or y >= h:
        return
    if len(trail) > 0:
        x0, y0 = trail[-1]
        if ((x - x0) ** 2 + (y - y0) ** 2) < (TRAIL_MIN_DIST ** 2):
            return
    trail.append((int(x), int(y)))

def draw_obs_trail(frame, trail):
    if len(trail) < 2:
        return
    for i in range(1, len(trail)):
        x1, y1 = trail[i - 1]
        x2, y2 = trail[i]
        thickness = 1 if i < len(trail) - 16 else 3
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), thickness)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

fourcc = cv2.VideoWriter_fourcc(*"XVID")
out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (w, h))

csv_f = open(CSV_OUT, "w", newline="")
writer = csv.writer(csv_f)
writer.writerow([
    "frame", "time_sec",
    "detected", "x_img", "y_img", "r_px",
    "pred_used", "x_pred_img", "y_pred_img",
    "x_stab", "y_stab", "vx_stab_px_s", "vy_stab_px_s", "speed_px_s"
])

# ---------------- DETECȚIE ----------------
MIN_R = 10
MAX_R = 120
MIN_AREA = math.pi * (MIN_R ** 2)
MAX_AREA = math.pi * (MAX_R ** 2)

MIN_CIRC = 0.20
MIN_FILL = 0.35

# Red HSV (dacă prinde frunze, ridică S/V min)
lower1 = np.array([0,   70,  35])
upper1 = np.array([18,  255, 255])
lower2 = np.array([155, 70,  35])
upper2 = np.array([179, 255, 255])

# ---------------- TRACKING LOGIC ----------------
MAX_LOST = 400

# după câte frame-uri fără detecție intrăm în reacquire global (fără gating strict)
REACQUIRE_AFTER = 25

# când reacquire reușește, facem SNAP (reset vx,vy) ca să nu “tragă” predicția aiurea
SNAP_RESET_VEL = True

# gate normal: cât de departe acceptăm un blob față de predicție când suntem “locked”
GATE_LOCKED = 140.0

# gate dinamic în funcție de lost_count (când pierzi 10-20 frame-uri, îl lărgești puțin)
def gate_dynamic(lost_count: int) -> float:
    # 140 când lost mic, crește treptat, dar nu infinit
    return min(520.0, GATE_LOCKED + 12.0 * lost_count)

prev_det = None  # (x,y) imagine (folosit doar înainte de Kalman init)
r_ema = None     # radius estimat (px) pentru stabilitate (ajută reacquire)

# ---------------- STABILIZARE CAMERĂ ----------------
def to_hom(A2x3):
    Hm = np.eye(3, dtype=np.float32)
    Hm[:2, :] = A2x3
    return Hm

def estimate_affine(prev_gray, gray, allowed_mask=None):
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=500, qualityLevel=0.01,
        minDistance=8, blockSize=7, mask=allowed_mask
    )
    if pts0 is None or len(pts0) < 20:
        return None

    pts1, st, err = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts0, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    )
    if pts1 is None:
        return None

    good0 = pts0[st.flatten() == 1]
    good1 = pts1[st.flatten() == 1]
    if len(good0) < 20:
        return None

    A, inl = cv2.estimateAffinePartial2D(
        good0, good1, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    return A

def rigidify_affine(A):
    R = A[:2, :2]
    t = A[:2, 2].reshape(2, 1)
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return np.hstack([Rn, t]).astype(np.float32)

def apply_H(Hm, x, y):
    p = np.array([x, y, 1.0], dtype=np.float32)
    q = Hm @ p
    return float(q[0]), float(q[1])

H_cum = np.eye(3, dtype=np.float32)

# ---------------- KALMAN (stabilized coords) ----------------
kf = cv2.KalmanFilter(4, 2)
kf.transitionMatrix = np.array([
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1,  0],
    [0, 0, 0,  1]
], np.float32)
kf.measurementMatrix = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0]
], np.float32)

kf.processNoiseCov = np.eye(4, dtype=np.float32) * 5e-2
kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2e-1
kf.errorCovPost = np.eye(4, dtype=np.float32)

kf_initialized = False
lost_count = 0

# ---------------- Detector helper ----------------
def detect_best_ball_candidate(frame_bgr, mask_red, x_pred=None, y_pred=None, gate=None, reacquire=False):
    """
    Returnează best=(x,y,r,score) sau None.
    Dacă reacquire=False: folosește gating față de predicție (x_pred,y_pred) cu gate.
    Dacă reacquire=True: caută global (fără gating strict), dar cu scor mai “ball-like”.
    """
    contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        per = cv2.arcLength(cnt, True)
        if per <= 1e-6:
            continue
        circularity = 4.0 * math.pi * area / (per * per)

        M = cv2.moments(cnt)
        if M["m00"] <= 1e-6:
            continue
        x = M["m10"] / M["m00"]
        y = M["m01"] / M["m00"]

        (_, _), r_enc = cv2.minEnclosingCircle(cnt)
        r_area = math.sqrt(area / math.pi)
        r = 0.65 * r_area + 0.35 * r_enc

        if r < MIN_R or r > MAX_R:
            continue

        fill = area / (math.pi * (r * r) + 1e-9)
        if circularity < MIN_CIRC or fill < MIN_FILL:
            continue

        # minge e pe jos: în reacquire relaxăm un pic, dar nu o lăsăm sus în copaci
        if not reacquire:
            if y < h * 0.20:
                continue
        else:
            if y < h * 0.28:
                continue

        # gating pe predicție când suntem locked
        d_pred = 0.0
        if (not reacquire) and (x_pred is not None) and (gate is not None):
            d_pred = math.hypot(x - x_pred, y - y_pred)
            if d_pred > gate:
                continue

        # scor radius-stabil: preferăm r apropiat de r_ema (dacă există), util în reacquire
        r_pen = 0.0
        if r_ema is not None:
            r_pen = abs(r - r_ema)  # px

        # scor final:
        # - preferăm fill și circularity mari
        # - când suntem locked, preferăm aproape de pred
        # - în reacquire, penalizăm mai mult diferența de r (ca să nu alegem tricoul)
        if not reacquire:
            score = (-0.85 * fill - 0.55 * circularity) + 0.0008 * (d_pred * d_pred) + 0.02 * r_pen
        else:
            score = (-0.95 * fill - 0.75 * circularity) + 0.06 * r_pen

        if best_score is None or score < best_score:
            best_score = score
            best = (x, y, r, score)

    return best

# ---------------- LOOP ----------------
prev_gray = None
prev_allowed_mask = None
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    t = frame_idx / fps
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # mască roșu pt stabilizare (exclude ball + tricou)
    hsv_tmp = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    rm1 = cv2.inRange(hsv_tmp, lower1, upper1)
    rm2 = cv2.inRange(hsv_tmp, lower2, upper2)
    red_mask_tmp = cv2.bitwise_or(rm1, rm2)
    allowed_mask = cv2.bitwise_not(red_mask_tmp)

    # 1) update stabilizare (H_cum)
    if prev_gray is None:
        prev_gray = gray.copy()
        prev_allowed_mask = allowed_mask.copy()
    else:
        A = estimate_affine(prev_gray, gray, prev_allowed_mask)
        if A is not None:
            A = rigidify_affine(A)
            dx, dy = float(A[0, 2]), float(A[1, 2])
            if (dx*dx + dy*dy) > (60.0**2):
                A = None

        if A is not None:
            H_step = to_hom(A)
            H_cum = (H_step @ H_cum).astype(np.float32)

        prev_gray = gray.copy()
        prev_allowed_mask = allowed_mask.copy()

    # 2) predict Kalman
    pred_used = 0
    x_pred_img = y_pred_img = ""
    est = None

    x_img_pred_f = None
    y_img_pred_f = None
    x_stab_pred = y_stab_pred = None

    if kf_initialized:
        pred = kf.predict()
        kf.statePost = pred.copy()
        est = kf.statePost

        x_stab_pred = float(pred[0, 0])
        y_stab_pred = float(pred[1, 0])
        x_img_pred_f, y_img_pred_f = apply_H(H_cum, x_stab_pred, y_stab_pred)

    # 3) mask roșu pentru detecție
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    # ---------------- MODE SWITCH ----------------
    reacquire_mode = (kf_initialized and lost_count >= REACQUIRE_AFTER)

    # În reacquire, NU vrem să blocăm cu prev_det (poate fi complet greșit)
    if reacquire_mode:
        prev_det = None

    best = None

    if kf_initialized and (not reacquire_mode):
        # TRACK (locked): gating pe predicție
        gate = gate_dynamic(lost_count)
        if x_img_pred_f is not None:
            best = detect_best_ball_candidate(frame, mask, x_img_pred_f, y_img_pred_f, gate=gate, reacquire=False)
    else:
        # REACQUIRE: căutare globală (fără gating strict)
        best = detect_best_ball_candidate(frame, mask, reacquire=True)

    detected = 0
    x_img = y_img = r_px = ""

    # 4) dacă detectăm: corectăm / snap Kalman
    if best is not None:
        x, y, r, _ = best
        detected = 1
        x_img, y_img, r_px = int(round(x)), int(round(y)), int(round(r))
        prev_det = (float(x), float(y))

        # update r_ema
        if r_ema is None:
            r_ema = float(r)
        else:
            r_ema = 0.85 * r_ema + 0.15 * float(r)

        H_inv = np.linalg.inv(H_cum)
        x_stab_meas, y_stab_meas = apply_H(H_inv, float(x), float(y))
        meas = np.array([[np.float32(x_stab_meas)], [np.float32(y_stab_meas)]], dtype=np.float32)

        if not kf_initialized:
            kf.statePost = np.array([[np.float32(x_stab_meas)],
                                     [np.float32(y_stab_meas)],
                                     [0.0],
                                     [0.0]], dtype=np.float32)
            kf_initialized = True
            est = kf.statePost
        else:
            # dacă am fost pierduți mult -> SNAP (recuplează imediat când mingea reapare)
            if reacquire_mode and SNAP_RESET_VEL:
                kf.statePost = np.array([[np.float32(x_stab_meas)],
                                         [np.float32(y_stab_meas)],
                                         [0.0],
                                         [0.0]], dtype=np.float32)
                est = kf.statePost
            else:
                est = kf.correct(meas)

        # professional: do not connect observed trail across occlusions
        if lost_count >= TRAIL_BREAK_AFTER_LOST:
            trail_obs.clear()

        lost_count = 0

        # overlay detecție
        cv2.circle(frame, (x_img, y_img), r_px, (0, 255, 0), 2)
        cv2.circle(frame, (x_img, y_img), 3, (0, 0, 255), -1)
        add_obs_point(trail_obs, x_img, y_img)
        cv2.putText(frame, f"det ({x_img},{y_img}) r={r_px}",
                    (x_img + 10, y_img - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    else:
        # 5) dacă NU detectăm: predicție
        lost_count += 1
        if kf_initialized and lost_count <= MAX_LOST and x_img_pred_f is not None:
            pred_used = 1
            x_pred_img = int(round(x_img_pred_f))
            y_pred_img = int(round(y_img_pred_f))

            x_draw = int(np.clip(x_pred_img, 0, w - 1))
            y_draw = int(np.clip(y_pred_img, 0, h - 1))
            cv2.circle(frame, (x_draw, y_draw), 10, (255, 0, 255), 2)
            cv2.putText(frame, "PRED",
                        (min(x_draw + 10, w - 80), max(y_draw, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

            # (opțional) când pierzi foarte mult timp, nu mai afișa viteză “fantomă”
            # dacă vrei, poți “îngheța” vx,vy spre 0 după N frame-uri pierdute:
            # if lost_count > 60:
            #     kf.statePost[2,0] *= 0.95
            #     kf.statePost[3,0] *= 0.95

    # 6) scoate viteză
    if kf_initialized and est is not None:
        x_stab = float(est[0, 0])
        y_stab = float(est[1, 0])
        vx_stab = float(est[2, 0])
        vy_stab = float(est[3, 0])
        speed = math.hypot(vx_stab, vy_stab)
    else:
        x_stab = y_stab = ""
        vx_stab = vy_stab = ""
        speed = ""

    # HUD
    cv2.putText(frame, f"Frame: {frame_idx}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, "OBS trail=green | PRED point=magenta", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    if kf_initialized and est is not None:
        cv2.putText(frame, f"speed: {speed:.1f} px/s", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # CSV
    writer.writerow([
        frame_idx, f"{t:.4f}",
        detected, x_img, y_img, r_px,
        pred_used, x_pred_img, y_pred_img,
        f"{x_stab:.3f}" if x_stab != "" else "", f"{y_stab:.3f}" if y_stab != "" else "",
        f"{vx_stab:.3f}" if vx_stab != "" else "", f"{vy_stab:.3f}" if vy_stab != "" else "",
        f"{speed:.3f}" if speed != "" else ""
    ])

    # draw trajectory overlay (trail)
    draw_obs_trail(frame, trail_obs)

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
csv_f.close()
cv2.destroyAllWindows()

print("[OK] Video:", VIDEO_OUT)
print("[OK] CSV:", CSV_OUT)
