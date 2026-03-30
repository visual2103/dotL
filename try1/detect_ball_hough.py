import os
import cv2
import numpy as np
import csv
import math

# ============================================================
# Robust ball tracking (HSV red mask + Kalman) with better reacquire
# Fixes:
#  - if prediction goes off-screen, switch to reacquire earlier
#  - if gated search fails, try global candidate ONLY if radius is consistent
#  - prediction drawing uses border-intersection (no "stuck in corner")
#  - optional velocity damping while lost (reduces runaway drift)
# ============================================================

VIDEO_IN  = "rgb.avi"
VIDEO_OUT = "ball_detection_output_fixed.avi"
CSV_OUT   = "ball_detections_fixed.csv"

def resolve_path(p: str) -> str:
    if os.path.exists(p):
        return p
    alt = os.path.join("/mnt/data", p)
    if os.path.exists(alt):
        return alt
    return p

VIDEO_IN = resolve_path(VIDEO_IN)

cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    raise RuntimeError(f"Nu pot deschide video: {VIDEO_IN}")

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 1e-6:
    fps = 30.0
dt = 1.0 / fps

# read first frame for size
ret, first = cap.read()
if not ret or first is None:
    raise RuntimeError("Nu pot citi primul frame.")
h, w = first.shape[:2]
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

fourcc = cv2.VideoWriter_fourcc(*"XVID")
out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (w, h))

csv_f = open(CSV_OUT, "w", newline="")
writer = csv.writer(csv_f)
writer.writerow([
    "frame", "time_sec",
    "detected", "x_img", "y_img", "r_px",
    "pred_used", "x_pred_img", "y_pred_img",
    "x_stab", "y_stab", "vx_stab_px_s", "vy_stab_px_s", "speed_px_s",
    "reacquire_mode", "pred_offscreen"
])

# ---------------- DETECTOR CONSTANTS ----------------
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

# mai mic ca să nu "pierdem" reapariția
REACQUIRE_AFTER = 10

# dacă predicția e off-screen cu mult, intrăm imediat în reacquire
OFFSCREEN_MARGIN = 40

# când reacquire reușește, facem SNAP (reset vx,vy)
SNAP_RESET_VEL = True

# radius-consistency gate pt reacquire global (ca să nu luăm tricou / patch mare)
def radius_ok(r, r_ema):
    if r_ema is None:
        return True
    tol = max(6.0, 0.5 * r_ema)  # tolerant când mingea e blurată / tăiată de margine
    return abs(float(r) - float(r_ema)) <= tol

# gate normal: cât de departe acceptăm un blob față de predicție când suntem “locked”
GATE_LOCKED = 140.0

# gate dinamic în funcție de lost_count
def gate_dynamic(lost_count: int) -> float:
    return min(520.0, GATE_LOCKED + 12.0 * lost_count)

prev_det = None
r_ema = None

# ---------------- STABILIZARE CAMERĂ ----------------
# (dacă vrei și mai rapid: pune STAB_EVERY=999999 ca s-o oprești practic)
STAB_EVERY = 2  # calc affine la fiecare N frame-uri

def to_hom(A2x3):
    Hm = np.eye(3, dtype=np.float32)
    Hm[:2, :] = A2x3
    return Hm

def estimate_affine(prev_gray, gray, allowed_mask=None):
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=250, qualityLevel=0.01,
        minDistance=8, blockSize=7, mask=allowed_mask
    )
    if pts0 is None:
        return None

    pts1, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts0, None,
        winSize=(15, 15), maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    )
    if pts1 is None:
        return None

    good0 = pts0[st.flatten() == 1]
    good1 = pts1[st.flatten() == 1]
    if good0.shape[0] < 10:
        return None

    A, _ = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    return A

def rigidify_affine(A):
    if A is None:
        return None
    R = A[:, :2]
    t = A[:, 2].reshape(2, 1)  # FIX: hstack needs (2,1)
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

# keep last prediction that was INSIDE the frame (image coords)
last_inframe_pred = None

def project_to_border(p0, p1, w, h):
    """
    p0 inside frame, p1 outside. Returns intersection with border (segment p0->p1).
    """
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    candidates = []

    def add_t_for_x(xb):
        if abs(dx) < 1e-9:
            return
        t = (xb - x0) / dx
        if 0.0 <= t <= 1.0:
            yb = y0 + t * dy
            if 0.0 <= yb <= (h - 1):
                candidates.append((t, xb, yb))

    def add_t_for_y(yb):
        if abs(dy) < 1e-9:
            return
        t = (yb - y0) / dy
        if 0.0 <= t <= 1.0:
            xb = x0 + t * dx
            if 0.0 <= xb <= (w - 1):
                candidates.append((t, xb, yb))

    add_t_for_x(0.0)
    add_t_for_x(float(w - 1))
    add_t_for_y(0.0)
    add_t_for_y(float(h - 1))

    if not candidates:
        return float(np.clip(x1, 0, w - 1)), float(np.clip(y1, 0, h - 1))

    candidates.sort(key=lambda z: z[0])
    _, xi, yi = candidates[0]
    return float(xi), float(yi)

def detect_best_ball_candidate(mask_red, frame_h, frame_w,
                              x_pred=None, y_pred=None, gate=None,
                              reacquire=False):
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

        if not reacquire:
            if y < frame_h * 0.20:
                continue
        else:
            if y < frame_h * 0.28:
                continue

        d_pred = 0.0
        if (not reacquire) and (x_pred is not None) and (gate is not None):
            d_pred = math.hypot(x - x_pred, y - y_pred)
            if d_pred > gate:
                continue

        r_pen = 0.0
        if r_ema is not None:
            r_pen = abs(r - r_ema)

        if not reacquire:
            score = (-0.85 * fill - 0.55 * circularity) + 0.0008 * (d_pred * d_pred) + 0.02 * r_pen
        else:
            score = (-0.95 * fill - 0.75 * circularity) + 0.06 * r_pen

        if best_score is None or score < best_score:
            best_score = score
            best = (x, y, r, score)

    return best

prev_gray = None
prev_allowed_mask = None
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    tsec = frame_idx / fps
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # exclude red for stabilization
    hsv_tmp = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    rm1 = cv2.inRange(hsv_tmp, lower1, upper1)
    rm2 = cv2.inRange(hsv_tmp, lower2, upper2)
    red_mask_tmp = cv2.bitwise_or(rm1, rm2)
    allowed_mask = cv2.bitwise_not(red_mask_tmp)

    # 1) update stabilization (H_cum)
    if prev_gray is None:
        prev_gray = gray.copy()
        prev_allowed_mask = allowed_mask.copy()
    else:
        A = None
        if (frame_idx % STAB_EVERY) == 0:
            A = estimate_affine(prev_gray, gray, allowed_mask=prev_allowed_mask)
            if A is not None:
                A = rigidify_affine(A)
                dx, dy = float(A[0, 2]), float(A[1, 2])
                if (dx * dx + dy * dy) > (60.0 ** 2):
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

    if kf_initialized:
        pred = kf.predict()
        kf.statePost = pred.copy()
        est = kf.statePost

        x_stab_pred = float(pred[0, 0])
        y_stab_pred = float(pred[1, 0])
        x_img_pred_f, y_img_pred_f = apply_H(H_cum, x_stab_pred, y_stab_pred)

        if (0 <= x_img_pred_f <= (w - 1)) and (0 <= y_img_pred_f <= (h - 1)):
            last_inframe_pred = (float(x_img_pred_f), float(y_img_pred_f))

    # 3) red mask for detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    pred_offscreen = False
    if x_img_pred_f is not None:
        pred_offscreen = (
            (x_img_pred_f < -OFFSCREEN_MARGIN) or (x_img_pred_f > (w - 1 + OFFSCREEN_MARGIN)) or
            (y_img_pred_f < -OFFSCREEN_MARGIN) or (y_img_pred_f > (h - 1 + OFFSCREEN_MARGIN))
        )

    reacquire_mode = (kf_initialized and (lost_count >= REACQUIRE_AFTER or pred_offscreen))
    if reacquire_mode:
        prev_det = None

    best = None
    force_snap = False

    # A) gated track
    if kf_initialized and (not reacquire_mode) and (x_img_pred_f is not None):
        gate = gate_dynamic(lost_count)
        best = detect_best_ball_candidate(mask, h, w, x_img_pred_f, y_img_pred_f, gate=gate, reacquire=False)

    # B) global fallback (only if radius consistent)
    if best is None:
        global_best = detect_best_ball_candidate(mask, h, w, reacquire=True)
        if global_best is not None:
            xg, yg, rg, _ = global_best
            if radius_ok(rg, r_ema):
                best = global_best
                force_snap = True

    detected = 0
    x_img = y_img = r_px = ""

    if best is not None:
        x, y, r, _ = best
        detected = 1
        x_img, y_img, r_px = int(round(x)), int(round(y)), int(round(r))
        prev_det = (float(x), float(y))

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
            if (reacquire_mode or force_snap) and SNAP_RESET_VEL:
                kf.statePost = np.array([[np.float32(x_stab_meas)],
                                         [np.float32(y_stab_meas)],
                                         [0.0],
                                         [0.0]], dtype=np.float32)
                est = kf.statePost
            else:
                est = kf.correct(meas)

        lost_count = 0

        cv2.circle(frame, (x_img, y_img), r_px, (0, 255, 0), 2)
        cv2.circle(frame, (x_img, y_img), 3, (0, 0, 255), -1)
    else:
        lost_count += 1
        if kf_initialized and lost_count <= MAX_LOST and x_img_pred_f is not None:
            pred_used = 1

            # damping velocity while lost
            kf.statePost[2, 0] *= 0.985
            kf.statePost[3, 0] *= 0.985

            px, py = float(x_img_pred_f), float(y_img_pred_f)

            if last_inframe_pred is not None and (px < 0 or px > (w - 1) or py < 0 or py > (h - 1)):
                bx, by = project_to_border(last_inframe_pred, (px, py), w, h)
                x_draw, y_draw = int(round(bx)), int(round(by))
                label = "PRED (exit)"
            else:
                x_draw = int(np.clip(int(round(px)), 0, w - 1))
                y_draw = int(np.clip(int(round(py)), 0, h - 1))
                label = "PRED"

            x_pred_img, y_pred_img = x_draw, y_draw
            cv2.circle(frame, (x_draw, y_draw), 10, (255, 0, 255), 2)
            cv2.putText(frame, label, (min(x_draw + 10, w - 140), max(y_draw, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    if kf_initialized and est is not None:
        x_stab = float(est[0, 0]); y_stab = float(est[1, 0])
        vx_stab = float(est[2, 0]); vy_stab = float(est[3, 0])
        speed = math.hypot(vx_stab, vy_stab)
    else:
        x_stab = y_stab = vx_stab = vy_stab = speed = ""

    cv2.putText(frame, f"frame={frame_idx} lost={lost_count} reacq={int(reacquire_mode)} off={int(pred_offscreen)}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    writer.writerow([
        frame_idx, f"{tsec:.4f}",
        detected, x_img, y_img, r_px,
        pred_used, x_pred_img if x_pred_img != "" else "", y_pred_img if y_pred_img != "" else "",
        f"{x_stab:.3f}" if x_stab != "" else "", f"{y_stab:.3f}" if y_stab != "" else "",
        f"{vx_stab:.3f}" if vx_stab != "" else "", f"{vy_stab:.3f}" if vy_stab != "" else "",
        f"{speed:.3f}" if speed != "" else "",
        int(reacquire_mode), int(pred_offscreen)
    ])

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
csv_f.close()
cv2.destroyAllWindows()

print("[OK] Video:", VIDEO_OUT)
print("[OK] CSV:", CSV_OUT)
