import argparse
import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data
from ultralytics import YOLO


def run_webcam(model_path="yolo11n.pt"):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    print("Press 'q' to quit real-time YOLOv11 detection.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, verbose=False)
        annotated = results[0].plot()
        cv2.imshow("YOLOv11 Real-Time Object Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def run_demo_images(model_path, out_dir):
    model = YOLO(model_path)
    samples = [
        ("astronaut_person.jpg", cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)),
        ("chelsea_cat.jpg", cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2BGR)),
        ("coffee_cup.jpg", cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    summary_lines = []
    for ax, (fname, img_bgr) in zip(axes, samples):
        in_path = os.path.join(out_dir, fname)
        cv2.imwrite(in_path, img_bgr)
        results = model(in_path, verbose=False)
        res = results[0]
        annotated_bgr = res.plot()
        dets = []
        for box in res.boxes:
            cls_name = res.names[int(box.cls[0])]
            conf = float(box.conf[0])
            dets.append(f"{cls_name} ({conf:.2f})")
        det_str = ", ".join(dets) if dets else "No objects detected"
        summary_lines.append(f"{fname}: {det_str}")
        print(f"[Part 1 Pre-trained YOLOv11n] {fname} -> {det_str}")

        ax.imshow(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{fname}\n{det_str}", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Part 1: Pre-Trained YOLOv11n Object Detection on Sample Photographs", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    out_fig = os.path.join(out_dir, "part1_pretrained_detections.png")
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Part 1 detection visualization to: {out_fig}")
    return summary_lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/tmp/yolo_cache/yolo11n.pt")
    parser.add_argument("--demo", action="store_true", help="Run on built-in sample photographs instead of webcam")
    args = parser.parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.demo:
        run_demo_images(args.model, script_dir)
    else:
        run_webcam(args.model)
