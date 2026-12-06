import json
import os
from collections import deque
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data
import torch
import torchvision
from torchvision import transforms


VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


def region_growing(gray, seeds, thresh=18):
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    for (sy, sx) in seeds:
        if mask[sy, sx] > 0:
            continue
        seed_val = float(gray[sy, sx])
        q = deque([(sy, sx)])
        visited = np.zeros((h, w), dtype=bool)
        visited[sy, sx] = True
        while q:
            y, x = q.popleft()
            if abs(float(gray[y, x]) - seed_val) <= thresh:
                mask[y, x] = 255
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
    return mask


def compute_iou_dice(pred_bin, gt_bin):
    pred = pred_bin > 0
    gt = gt_bin > 0
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = float(inter) / float(union) if union > 0 else 0.0
    dice = (2.0 * float(inter)) / float(pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) > 0 else 0.0
    return round(iou, 4), round(dice, 4)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    coins_gray = data.coins()
    h, w = coins_gray.shape
    grad = np.linspace(0.55, 1.35, w, dtype=np.float32)[None, :]
    uneven_gray = np.clip(coins_gray.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "sample_coins_uneven.png"), uneven_gray)

    blur_u = cv2.GaussianBlur(uneven_gray, (5, 5), 0)
    otsu_thresh_val, otsu_mask = cv2.threshold(blur_u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt_mask = cv2.adaptiveThreshold(
        blur_u, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -6
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
    axes[0].imshow(uneven_gray, cmap="gray")
    axes[0].set_title("Grayscale Input\n(Non-Uniform Illumination)", fontweight="bold")
    axes[1].imshow(otsu_mask, cmap="gray")
    axes[1].set_title(f"Global Otsu Thresholding\n(T = {otsu_thresh_val:.0f})", fontweight="bold")
    axes[2].imshow(adapt_mask, cmap="gray")
    axes[2].set_title("Adaptive Gaussian Thresholding\n(block=31, C=-6)", fontweight="bold")
    for ax in axes:
        ax.axis("off")
    plt.suptitle("Part 1: Thresholding Segmentation (Global Otsu vs. Adaptive)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    plt.savefig(os.path.join(out_dir, "01_thresholding_segmentation.png"), bbox_inches="tight")
    plt.close(fig)

    H, W = 320, 400
    gt_mask = np.zeros((H, W), dtype=np.uint8)
    synth_gray = np.full((H, W), 50, dtype=np.uint8)
    centers = [(100, 110, 48), (155, 165, 46), (220, 115, 44), (130, 290, 50), (205, 295, 45)]
    for (cy, cx, r) in centers:
        cv2.circle(gt_mask, (cx, cy), r, 255, -1)
        cv2.circle(synth_gray, (cx, cy), r, 205, -1)
    rng = np.random.RandomState(42)
    synth_noisy = np.clip(synth_gray.astype(np.int16) + rng.normal(0, 12, (H, W)), 0, 255).astype(np.uint8)
    synth_bgr = cv2.cvtColor(synth_noisy, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(os.path.join(out_dir, "sample_touching_objects.png"), synth_noisy)

    seeds = [(cy, cx) for (cy, cx, _) in centers]
    rg_mask = region_growing(cv2.GaussianBlur(synth_noisy, (5, 5), 0), seeds, thresh=38)

    _, bin_ws = cv2.threshold(cv2.GaussianBlur(synth_noisy, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(bin_ws, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.55 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(synth_bgr.copy(), markers)

    ws_vis = synth_bgr.copy()
    ws_vis[markers == -1] = [0, 0, 255]
    ws_mask = np.where(markers > 1, 255, 0).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
    seed_vis = synth_bgr.copy()
    for (sy, sx) in seeds:
        cv2.circle(seed_vis, (sx, sy), 5, (0, 255, 0), -1)
    axes[0].imshow(cv2.cvtColor(seed_vis, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Input with 5 Seed Points\n(Touching Objects)", fontweight="bold")
    axes[1].imshow(rg_mask, cmap="gray")
    axes[1].set_title("Seeded Region Growing\n(Intensity Tolerance = 38)", fontweight="bold")
    axes[2].imshow(cv2.cvtColor(ws_vis, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"Watershed Segmentation\n({num_labels - 1} Separated Objects)", fontweight="bold")
    for ax in axes:
        ax.axis("off")
    plt.suptitle("Part 2: Region-Based Segmentation (Region Growing & Watershed)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    plt.savefig(os.path.join(out_dir, "02_region_based_segmentation.png"), bbox_inches="tight")
    plt.close(fig)

    blur_s = cv2.GaussianBlur(synth_noisy, (5, 5), 0)
    edges = cv2.Canny(blur_s, 60, 150)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge_seg_mask = np.zeros_like(synth_noisy)
    contour_vis = synth_bgr.copy()
    for cnt in contours:
        if cv2.contourArea(cnt) > 200:
            cv2.drawContours(edge_seg_mask, [cnt], -1, 255, thickness=cv2.FILLED)
            cv2.drawContours(contour_vis, [cnt], -1, (0, 255, 255), 2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
    axes[0].imshow(edges, cmap="gray")
    axes[0].set_title("Canny Edge Map\n(Thresholds: 60, 150)", fontweight="bold")
    axes[1].imshow(cv2.cvtColor(contour_vis, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Detected Closed Contours\n({len(contours)} regions)", fontweight="bold")
    axes[2].imshow(edge_seg_mask, cmap="gray")
    axes[2].set_title("Filled Edge-Based Mask", fontweight="bold")
    for ax in axes:
        ax.axis("off")
    plt.suptitle("Part 3: Edge-Based Segmentation (Canny + Closed Contours)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    plt.savefig(os.path.join(out_dir, "03_edge_based_segmentation.png"), bbox_inches="tight")
    plt.close(fig)

    print("Running DeepLabV3-ResNet50 semantic segmentation on real photographs...")
    model = torchvision.models.segmentation.deeplabv3_resnet50(weights="DEFAULT")
    model.eval()
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    scene_imgs = [
        ("Cat (skimage.data.chelsea)", data.chelsea()),
        ("Astronaut (skimage.data.astronaut)", data.astronaut()),
    ]
    palette = plt.get_cmap("tab20")(np.linspace(0, 1, len(VOC_CLASSES)))[:, :3]
    palette[0] = [0.1, 0.1, 0.12]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), dpi=150)
    semantic_summary = []
    with torch.no_grad():
        for row_idx, (label_name, rgb_img) in enumerate(scene_imgs):
            inp = preprocess(rgb_img).unsqueeze(0)
            out = model(inp)["out"][0]
            pred_cls = out.argmax(0).cpu().numpy()
            unique_ids, counts = np.unique(pred_cls, return_counts=True)
            detected_str = ", ".join([
                f"{VOC_CLASSES[cid]} ({100.0 * cnt / pred_cls.size:.1f}%)"
                for cid, cnt in zip(unique_ids, counts)
                if cnt / pred_cls.size > 0.01
            ])
            semantic_summary.append(f"{label_name}: {detected_str}")
            print(f"  [DeepLabV3] {label_name} -> {detected_str}")

            color_mask = (palette[pred_cls] * 255).astype(np.uint8)
            overlay = cv2.addWeighted(rgb_img, 0.55, color_mask, 0.45, 0)

            axes[row_idx, 0].imshow(rgb_img)
            axes[row_idx, 0].set_title(f"Original: {label_name}", fontweight="bold")
            axes[row_idx, 1].imshow(color_mask)
            axes[row_idx, 1].set_title(f"DeepLabV3 Semantic Mask\n{detected_str}", fontsize=9, fontweight="bold")
            axes[row_idx, 2].imshow(overlay)
            axes[row_idx, 2].set_title("Overlay Visualization", fontweight="bold")
            for c in range(3):
                axes[row_idx, c].axis("off")

    plt.suptitle("Part 4: DeepLabV3-ResNet50 Semantic Segmentation on Real Photographs", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(out_dir, "04_semantic_segmentation_deeplabv3.png"), bbox_inches="tight")
    plt.close(fig)

    _, otsu_synth = cv2.threshold(cv2.GaussianBlur(synth_noisy, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt_synth = cv2.adaptiveThreshold(
        cv2.GaussianBlur(synth_noisy, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, -8
    )

    methods = [
        ("Otsu Global Threshold", otsu_synth),
        ("Adaptive Threshold", adapt_synth),
        ("Seeded Region Growing", rg_mask),
        ("Watershed (Region-Based)", ws_mask),
        ("Canny + Closed Contours", edge_seg_mask),
    ]
    eval_rows = []
    print("\n=== Quantitative Segmentation Evaluation (vs. Ground Truth) ===")
    for m_name, m_mask in methods:
        iou, dice = compute_iou_dice(m_mask, gt_mask)
        eval_rows.append({"method": m_name, "iou": iou, "dice": dice})
        print(f"  {m_name:26s} | IoU = {iou:.4f} | Dice = {dice:.4f}")

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    names = [r["method"] for r in eval_rows]
    ious = [r["iou"] for r in eval_rows]
    dices = [r["dice"] for r in eval_rows]
    x = np.arange(len(names))
    w_bar = 0.35
    ax.bar(x - w_bar / 2, ious, w_bar, label="IoU", color="#1E3A8A")
    ax.bar(x + w_bar / 2, dices, w_bar, label="Dice Score", color="#059669")
    for i, (iv, dv) in enumerate(zip(ious, dices)):
        ax.text(i - w_bar / 2, iv + 0.015, f"{iv:.3f}", ha="center", fontsize=8.5)
        ax.text(i + w_bar / 2, dv + 0.015, f"{dv:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Quantitative Comparison Against Ground-Truth Mask (IoU & Dice)", fontsize=11.5, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "05_quantitative_iou_comparison.png"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(out_dir, "lab07_metrics.json"), "w") as f:
        json.dump({"quantitative": eval_rows, "semantic_summary": semantic_summary}, f, indent=2)
    print("Saved all Lab 07 segmentation figures and metrics successfully.")


if __name__ == "__main__":
    main()
