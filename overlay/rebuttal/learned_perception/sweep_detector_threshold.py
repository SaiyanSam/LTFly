from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path.home() / "IsaacLab"
DATASET = ROOT / "rebuttal/learned_perception/yolo_dataset"
MODEL = ROOT / "rebuttal/learned_perception/checkpoints/yolo11n_smoke500_best.pt"

VAL_IMAGES = DATASET / "images" / "val"
VAL_LABELS = DATASET / "labels" / "val"

IMGSZ = 160
BASE_CONF = 0.001

THRESHOLDS = [
    0.01,
    0.03,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
]

model = YOLO(str(MODEL))

records = []

for image_path in sorted(VAL_IMAGES.glob("*.png")):
    label_path = VAL_LABELS / f"{image_path.stem}.txt"
    text = label_path.read_text().strip()

    image = np.array(Image.open(image_path).convert("RGB"))
    h, w = image.shape[:2]

    result = model.predict(
        source=image,
        imgsz=IMGSZ,
        conf=BASE_CONF,
        verbose=False,
        device=0,
    )[0]

    pred_conf = None
    pred_center = None

    if result.boxes is not None and len(result.boxes) > 0:
        confs = result.boxes.conf.detach().cpu().numpy()
        best_idx = int(np.argmax(confs))

        pred_conf = float(confs[best_idx])

        x1, y1, x2, y2 = (
            result.boxes.xyxy[best_idx]
            .detach()
            .cpu()
            .numpy()
        )

        pred_center = (
            0.5 * (x1 + x2),
            0.5 * (y1 + y2),
        )

    gt_positive = bool(text)

    gt_center = None

    if gt_positive:
        _, cx_n, cy_n, _, _ = map(float, text.split())
        gt_center = (
            cx_n * w,
            cy_n * h,
        )

    records.append(
        {
            "positive": gt_positive,
            "gt_center": gt_center,
            "pred_conf": pred_conf,
            "pred_center": pred_center,
            "w": w,
            "h": h,
        }
    )

print(
    "thr    recall    neg_FP    mean_px    median_px    p90_px    mean|du|    mean|dv|"
)
print("-" * 90)

for threshold in THRESHOLDS:
    positives = 0
    detected = 0
    negatives = 0
    negative_fp = 0

    errors = []
    dus = []
    dvs = []

    for r in records:
        has_detection = (
            r["pred_conf"] is not None
            and r["pred_conf"] >= threshold
        )

        if r["positive"]:
            positives += 1

            if not has_detection:
                continue

            detected += 1

            cx_gt, cy_gt = r["gt_center"]
            cx_pred, cy_pred = r["pred_center"]

            err = np.sqrt(
                (cx_pred - cx_gt) ** 2
                + (cy_pred - cy_gt) ** 2
            )
            errors.append(err)

            u_gt = (
                cx_gt - r["w"] / 2.0
            ) / (r["w"] / 2.0)

            v_gt = (
                cy_gt - r["h"] / 2.0
            ) / (r["h"] / 2.0)

            u_pred = (
                cx_pred - r["w"] / 2.0
            ) / (r["w"] / 2.0)

            v_pred = (
                cy_pred - r["h"] / 2.0
            ) / (r["h"] / 2.0)

            dus.append(abs(u_pred - u_gt))
            dvs.append(abs(v_pred - v_gt))

        else:
            negatives += 1

            if has_detection:
                negative_fp += 1

    errors = np.asarray(errors)

    recall = detected / max(positives, 1)
    fp_rate = negative_fp / max(negatives, 1)

    print(
        f"{threshold:0.2f}   "
        f"{recall:0.4f}    "
        f"{fp_rate:0.4f}    "
        f"{errors.mean():0.4f}     "
        f"{np.median(errors):0.4f}       "
        f"{np.percentile(errors,90):0.4f}    "
        f"{np.mean(dus):0.5f}      "
        f"{np.mean(dvs):0.5f}"
    )
