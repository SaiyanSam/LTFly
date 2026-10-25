from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path.home() / "IsaacLab"
DATASET = ROOT / "rebuttal/learned_perception/yolo_dataset"
MODEL = ROOT / "rebuttal/learned_perception/checkpoints/yolo11n_smoke500_best.pt"

VAL_IMAGES = DATASET / "images" / "val"
VAL_LABELS = DATASET / "labels" / "val"

CONF = 0.25
IMGSZ = 160

model = YOLO(str(MODEL))

positive_total = 0
positive_detected = 0
negative_total = 0
false_positive_negatives = 0

center_errors_px = []
du_values = []
dv_values = []
confidences = []

for image_path in sorted(VAL_IMAGES.glob("*.png")):
    label_path = VAL_LABELS / f"{image_path.stem}.txt"
    text = label_path.read_text().strip()

    image = np.array(Image.open(image_path).convert("RGB"))
    h, w = image.shape[:2]

    result = model.predict(
        source=image,
        imgsz=IMGSZ,
        conf=CONF,
        verbose=False,
        device=0,
    )[0]

    boxes = result.boxes

    # ---------------------------------------------------------
    # Negative image
    # ---------------------------------------------------------
    if not text:
        negative_total += 1

        if boxes is not None and len(boxes) > 0:
            false_positive_negatives += 1

        continue

    # ---------------------------------------------------------
    # Positive image
    # ---------------------------------------------------------
    positive_total += 1

    _, cx_gt_n, cy_gt_n, bw_gt_n, bh_gt_n = map(float, text.split())

    cx_gt = cx_gt_n * w
    cy_gt = cy_gt_n * h

    if boxes is None or len(boxes) == 0:
        continue

    # Single target task:
    # use highest-confidence prediction.
    conf = boxes.conf.detach().cpu().numpy()
    best_idx = int(np.argmax(conf))

    xyxy = boxes.xyxy[best_idx].detach().cpu().numpy()

    x1, y1, x2, y2 = xyxy
    cx_pred = 0.5 * (x1 + x2)
    cy_pred = 0.5 * (y1 + y2)

    err_px = np.sqrt(
        (cx_pred - cx_gt) ** 2
        + (cy_pred - cy_gt) ** 2
    )

    # Exact PPO normalized coordinate convention:
    # u = (cx - W/2)/(W/2)
    # v = (cy - H/2)/(H/2)
    u_gt = (cx_gt - w / 2.0) / (w / 2.0)
    v_gt = (cy_gt - h / 2.0) / (h / 2.0)

    u_pred = (cx_pred - w / 2.0) / (w / 2.0)
    v_pred = (cy_pred - h / 2.0) / (h / 2.0)

    positive_detected += 1
    center_errors_px.append(float(err_px))
    du_values.append(float(abs(u_pred - u_gt)))
    dv_values.append(float(abs(v_pred - v_gt)))
    confidences.append(float(conf[best_idx]))

center_errors_px = np.asarray(center_errors_px)
du_values = np.asarray(du_values)
dv_values = np.asarray(dv_values)
confidences = np.asarray(confidences)

print("============================================")
print("YOLO CENTRE-ERROR EVALUATION")
print("============================================")

print(f"Positive images           : {positive_total}")
print(f"Positive detected         : {positive_detected}")
print(
    f"Positive recall           : "
    f"{positive_detected / max(positive_total,1):.4f}"
)

print(f"Negative images           : {negative_total}")
print(f"Negative false positives  : {false_positive_negatives}")

if negative_total > 0:
    print(
        f"Negative FP rate          : "
        f"{false_positive_negatives / negative_total:.4f}"
    )

if len(center_errors_px):
    print()
    print(
        f"Center error mean [px]    : "
        f"{center_errors_px.mean():.4f}"
    )
    print(
        f"Center error median [px]  : "
        f"{np.median(center_errors_px):.4f}"
    )
    print(
        f"Center error P90 [px]     : "
        f"{np.percentile(center_errors_px,90):.4f}"
    )
    print(
        f"Center error max [px]     : "
        f"{center_errors_px.max():.4f}"
    )

    print()
    print(f"Mean |du|                 : {du_values.mean():.6f}")
    print(f"Mean |dv|                 : {dv_values.mean():.6f}")
    print(f"Median confidence         : {np.median(confidences):.4f}")

print("============================================")
