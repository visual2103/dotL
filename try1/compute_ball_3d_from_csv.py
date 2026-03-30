import csv
import math
import os

IN_CSV = os.environ.get('IN_CSV', './ball_detections_professional.csv')
OUT_CSV = os.environ.get('OUT_CSV', '/mnt/data/ball_positions_3d_from_csv.csv')

# Camera model (Intel RealSense D435i RGB sensor typical FOV)
HFOV_DEG = float(os.environ.get('HFOV_DEG', '69.4'))
VFOV_DEG = float(os.environ.get('VFOV_DEG', '42.5'))

# Video resolution (from rgb.avi in this project)
W = int(os.environ.get('W', '1280'))
H = int(os.environ.get('H', '720'))

# Ball diameter (size 5 football): ~22 cm
BALL_DIAM_M = float(os.environ.get('BALL_DIAM_M', '0.22'))

# Intrinsics from FOV
fx = W / (2.0 * math.tan(math.radians(HFOV_DEG) / 2.0))
fy = H / (2.0 * math.tan(math.radians(VFOV_DEG) / 2.0))
cx = W / 2.0
cy = H / 2.0
f_avg = 0.5 * (fx + fy)


def parse_int(val):
    try:
        return int(val)
    except Exception:
        return None


def parse_float(val):
    try:
        return float(val)
    except Exception:
        return None


last_r = None

with open(IN_CSV, 'r', newline='') as fin, open(OUT_CSV, 'w', newline='') as fout:
    r = csv.DictReader(fin)

    fieldnames = list(r.fieldnames or [])
    # Add outputs
    extra = [
        'x_used_img', 'y_used_img', 'r_used_px',
        'X_m', 'Y_m', 'Z_m', 'distance_m',
        'fx_px', 'fy_px', 'cx_px', 'cy_px',
        'ball_diameter_m', 'hfov_deg', 'vfov_deg'
    ]
    for k in extra:
        if k not in fieldnames:
            fieldnames.append(k)

    w = csv.DictWriter(fout, fieldnames=fieldnames)
    w.writeheader()

    for row in r:
        detected = parse_int(row.get('detected', '0')) or 0
        pred_used = parse_int(row.get('pred_used', '0')) or 0

        x = None
        y = None
        r_px = parse_float(row.get('r_px', ''))

        if detected == 1:
            x = parse_int(row.get('x_img', ''))
            y = parse_int(row.get('y_img', ''))
            if r_px is not None:
                last_r = r_px
        elif pred_used == 1:
            x = parse_int(row.get('x_pred_img', ''))
            y = parse_int(row.get('y_pred_img', ''))

        # radius to use (carry forward during prediction gaps)
        r_used = None
        if r_px is not None and r_px > 1:
            r_used = r_px
        elif last_r is not None and last_r > 1:
            r_used = float(last_r)

        # Compute 3D
        X_m = Y_m = Z_m = dist_m = None
        if x is not None and y is not None and r_used is not None:
            d_px = 2.0 * r_used
            if d_px > 1.0:
                Z_m = f_avg * BALL_DIAM_M / d_px
                X_m = (x - cx) * Z_m / fx
                Y_m = (y - cy) * Z_m / fy
                dist_m = math.sqrt(X_m * X_m + Y_m * Y_m + Z_m * Z_m)

        row['x_used_img'] = '' if x is None else str(int(x))
        row['y_used_img'] = '' if y is None else str(int(y))
        row['r_used_px'] = '' if r_used is None else f'{r_used:.3f}'

        row['X_m'] = '' if X_m is None else f'{X_m:.6f}'
        row['Y_m'] = '' if Y_m is None else f'{Y_m:.6f}'
        row['Z_m'] = '' if Z_m is None else f'{Z_m:.6f}'
        row['distance_m'] = '' if dist_m is None else f'{dist_m:.6f}'

        row['fx_px'] = f'{fx:.3f}'
        row['fy_px'] = f'{fy:.3f}'
        row['cx_px'] = f'{cx:.3f}'
        row['cy_px'] = f'{cy:.3f}'
        row['ball_diameter_m'] = f'{BALL_DIAM_M:.3f}'
        row['hfov_deg'] = f'{HFOV_DEG:.2f}'
        row['vfov_deg'] = f'{VFOV_DEG:.2f}'

        w.writerow(row)

print('Wrote:', OUT_CSV)
print(f'Intrinsics from FOV: fx={fx:.2f} fy={fy:.2f} cx={cx:.1f} cy={cy:.1f} (W={W}, H={H})')
