import argparse
import json
import os
import random
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multiprocessing.pool


class _SerialPool:
    def __init__(self, *args, **kwargs):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def imap(self, func, iterable):
        return map(func, iterable)
    def imap_unordered(self, func, iterable):
        return map(func, iterable)
    def map(self, func, iterable):
        return list(map(func, iterable))


multiprocessing.pool.ThreadPool = _SerialPool

from ultralytics import YOLO


CLASSES = ["red_circle_sign", "blue_square_box", "green_triangle_marker"]


def generate_annotated_scene(img_size=320, rng=None):
    if rng is None:
        rng = random.Random()
    bg_val = rng.randint(195, 235)
    img = np.full((img_size, img_size, 3), bg_val, dtype=np.uint8)
    noise = np.random.RandomState(rng.randint(0, 100000)).randint(-12, 13, img.shape)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    n_objs = rng.randint(2, 4)
    placed_boxes = []
    annotations = []

    for _ in range(n_objs * 4):
        if len(annotations) >= n_objs:
            break
        cls_id = rng.randint(0, 2)
        size = rng.randint(44, 84)
        margin = 14
        x1 = rng.randint(margin, img_size - size - margin)
        y1 = rng.randint(margin, img_size - size - margin)
        x2, y2 = x1 + size, y1 + size

        overlap = False
        for (px1, py1, px2, py2) in placed_boxes:
            if not (x2 + 8 < px1 or x1 - 8 > px2 or y2 + 8 < py1 or y1 - 8 > py2):
                overlap = True
                break
        if overlap:
            continue
        placed_boxes.append((x1, y1, x2, y2))

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if cls_id == 0:
            cv2.circle(img, (cx, cy), size // 2, (35, 45, 220), -1)
            cv2.circle(img, (cx, cy), size // 2, (20, 20, 120), 2)
            cv2.rectangle(img, (cx - size // 4, cy - 4), (cx + size // 4, cy + 4), (245, 245, 245), -1)
        elif cls_id == 1:
            cv2.rectangle(img, (x1, y1), (x2, y2), (210, 105, 30), -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (110, 50, 10), 2)
            cv2.rectangle(img, (x1 + 10, y1 + 10), (x2 - 10, y2 - 10), (240, 220, 190), 2)
        else:
            pts = np.array([[cx, y1], [x1, y2], [x2, y2]], np.int32)
            cv2.fillPoly(img, [pts], (45, 175, 55))
            cv2.polylines(img, [pts], True, (20, 95, 25), 2)

        xc = ((x1 + x2) / 2.0) / img_size
        yc = ((y1 + y2) / 2.0) / img_size
        bw = (x2 - x1) / float(img_size)
        bh = (y2 - y1) / float(img_size)
        annotations.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return img, annotations


def build_custom_dataset(base_dir, n_train=48, n_val=12, img_size=320):
    ds_dir = os.path.join(base_dir, "dataset")
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        os.makedirs(os.path.join(ds_dir, sub), exist_ok=True)

    rng = random.Random(42)
    for split, count in [("train", n_train), ("val", n_val)]:
        for idx in range(count):
            img, annos = generate_annotated_scene(img_size=img_size, rng=rng)
            stem = f"{split}_{idx:03d}"
            cv2.imwrite(os.path.join(ds_dir, "images", split, f"{stem}.jpg"), img)
            with open(os.path.join(ds_dir, "labels", split, f"{stem}.txt"), "w") as f:
                f.write("\n".join(annos) + "\n")

    yaml_path = os.path.join(base_dir, "data.yaml")
    yaml_content = (
        f"path: {ds_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"[Part 2] Created custom YOLO dataset at {ds_dir} ({n_train} train, {n_val} val)")
    print(f"[Part 2] Created {yaml_path}")
    return yaml_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--weights", default="/tmp/yolo_cache/yolo11n.pt")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    yaml_path = build_custom_dataset(base_dir, n_train=48, n_val=12, img_size=args.imgsz)

    print(f"\n[Part 3] Training YOLOv11n for {args.epochs} epochs (imgsz={args.imgsz})...")
    model = YOLO(args.weights)
    model.train(
        data=yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=16,
        project=os.path.join(base_dir, "runs", "detect"),
        name="train",
        exist_ok=True,
        verbose=False,
        plots=True,
        workers=0,
    )

    best_pt = os.path.join(base_dir, "runs", "detect", "train", "weights", "best.pt")
    print(f"[Part 3] Training complete. Best weights saved at: {best_pt}")

    print("\n[Part 4] Validating trained model on validation set...")
    trained_model = YOLO(best_pt)
    val_metrics = trained_model.val(
        data=yaml_path,
        imgsz=args.imgsz,
        project=os.path.join(base_dir, "runs", "detect"),
        name="val",
        exist_ok=True,
        verbose=False,
        workers=0,
    )
    mp = float(val_metrics.box.mp)
    mr = float(val_metrics.box.mr)
    map50 = float(val_metrics.box.map50)
    map50_95 = float(val_metrics.box.map)
    print(f"[Part 4] Validation Metrics -> Precision: {mp:.4f}, Recall: {mr:.4f}, mAP@50: {map50:.4f}, mAP@50-95: {map50_95:.4f}")

    rng_test = random.Random(999)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=150)
    test_dir = os.path.join(base_dir, "test_inference")
    os.makedirs(test_dir, exist_ok=True)
    for idx, ax in enumerate(axes):
        test_img, _ = generate_annotated_scene(img_size=args.imgsz, rng=rng_test)
        test_path = os.path.join(test_dir, f"new_image_{idx+1}.jpg")
        cv2.imwrite(test_path, test_img)
        res = trained_model(test_path, conf=0.25, verbose=False)[0]
        annotated = res.plot(font_size=0.4, line_width=2)
        cv2.imwrite(os.path.join(test_dir, f"predicted_{idx+1}.jpg"), annotated)
        ax.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Unseen Test Image {idx+1}\n({len(res.boxes)} detections)", fontsize=10, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Part 4: Custom-Trained YOLOv11n Inference on Unseen Test Images", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    out_fig = os.path.join(base_dir, "part4_custom_detections.png")
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    metrics_out = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "n_train": 48,
        "n_val": 12,
        "classes": CLASSES,
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
    }
    with open(os.path.join(base_dir, "lab06_metrics.json"), "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"Saved Part 4 inference visualization to: {out_fig}")


if __name__ == "__main__":
    main()
