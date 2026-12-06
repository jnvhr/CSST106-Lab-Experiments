import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data


def linear_contrast_stretch(gray_img, low_percentile=2, high_percentile=98):
    p_low, p_high = np.percentile(gray_img, (low_percentile, high_percentile))
    if p_high == p_low:
        return gray_img.copy()
    stretched = np.clip((gray_img.astype(np.float32) - p_low) * 255.0 / (p_high - p_low), 0, 255)
    return stretched.astype(np.uint8)


def image_stats(name, img):
    return f"{name:22s} | min={img.min():3d}, max={img.max():3d}, mean={img.mean():6.2f}, std={img.std():6.2f}"


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    gray_sample_path = os.path.join(out_dir, "sample_low_contrast.png")
    color_sample_path = os.path.join(out_dir, "sample_color.jpg")

    if not os.path.exists(gray_sample_path):
        cv2.imwrite(gray_sample_path, data.moon())
    if not os.path.exists(color_sample_path):
        coffee_bgr = cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR)
        low_contrast_color = cv2.convertScaleAbs(coffee_bgr, alpha=0.65, beta=25)
        cv2.imwrite(color_sample_path, low_contrast_color)

    gray = cv2.imread(gray_sample_path, cv2.IMREAD_GRAYSCALE)
    gray_eq = cv2.equalizeHist(gray)

    color_bgr = cv2.imread(color_sample_path)
    color_yuv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2YUV)
    color_yuv[:, :, 0] = cv2.equalizeHist(color_yuv[:, :, 0])
    color_eq_bgr = cv2.cvtColor(color_yuv, cv2.COLOR_YUV2BGR)

    gray_stretched = linear_contrast_stretch(gray, low_percentile=2, high_percentile=98)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    print("=== Intensity Statistics (Grayscale Low-Contrast Image) ===")
    print(image_stats("Original", gray))
    print(image_stats("Global Equalized", gray_eq))
    print(image_stats("Linear Stretched", gray_stretched))
    print(image_stats("CLAHE (clip=2.5, 8x8)", gray_clahe))

    cv2.imwrite(os.path.join(out_dir, "gray_global_eq.png"), gray_eq)
    cv2.imwrite(os.path.join(out_dir, "gray_linear_stretched.png"), gray_stretched)
    cv2.imwrite(os.path.join(out_dir, "gray_clahe.png"), gray_clahe)
    cv2.imwrite(os.path.join(out_dir, "color_yuv_eq.jpg"), color_eq_bgr)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
    axes[0, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original Low-Contrast Image", fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(gray_eq, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Global Histogram Equalized", fontweight="bold")
    axes[0, 1].axis("off")

    axes[1, 0].hist(gray.ravel(), bins=256, range=(0, 256), color="#1E3A8A", alpha=0.85)
    axes[1, 0].set_title("Original Histogram")
    axes[1, 0].set_xlabel("Pixel Intensity")
    axes[1, 0].set_ylabel("Pixel Count")
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].hist(gray_eq.ravel(), bins=256, range=(0, 256), color="#0F766E", alpha=0.85)
    axes[1, 1].set_title("Equalized Histogram")
    axes[1, 1].set_xlabel("Pixel Intensity")
    axes[1, 1].set_ylabel("Pixel Count")
    axes[1, 1].grid(alpha=0.25)

    plt.suptitle("Part 1A: Grayscale Histogram Equalization", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part1_grayscale_hist_eq.png"), bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
    orig_y = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2YUV)[:, :, 0]
    eq_y = cv2.cvtColor(color_eq_bgr, cv2.COLOR_BGR2YUV)[:, :, 0]

    axes[0, 0].imshow(cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Original Color Image (Low Contrast)", fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(color_eq_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("Color Image (YUV Y-Channel Equalized)", fontweight="bold")
    axes[0, 1].axis("off")

    axes[1, 0].hist(orig_y.ravel(), bins=256, range=(0, 256), color="#B45309", alpha=0.85)
    axes[1, 0].set_title("Original Luminance (Y) Histogram")
    axes[1, 0].set_xlabel("Luminance")
    axes[1, 0].set_ylabel("Pixel Count")
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].hist(eq_y.ravel(), bins=256, range=(0, 256), color="#047857", alpha=0.85)
    axes[1, 1].set_title("Equalized Luminance (Y) Histogram")
    axes[1, 1].set_xlabel("Luminance")
    axes[1, 1].set_ylabel("Pixel Count")
    axes[1, 1].grid(alpha=0.25)

    plt.suptitle("Part 1B: Color Image Histogram Equalization (YUV Luminance)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part1_color_yuv_eq.png"), bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=150)
    items = [
        (gray, "Original", "#334155"),
        (gray_stretched, "Linear Contrast Stretch", "#2563EB"),
        (gray_eq, "Global Histogram Eq", "#DC2626"),
        (gray_clahe, "CLAHE (clip=2.5, 8x8)", "#059669"),
    ]
    for col, (im, label, color) in enumerate(items):
        axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(label, fontsize=10.5, fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].hist(im.ravel(), bins=256, range=(0, 256), color=color, alpha=0.85)
        axes[1, col].set_title(f"{label} Histogram", fontsize=9.5)
        axes[1, col].set_xlabel("Intensity")
        if col == 0:
            axes[1, col].set_ylabel("Pixel Count")
        axes[1, col].grid(alpha=0.25)

    plt.suptitle("Part 2: Contrast Adjustment Comparison (Original, Linear Stretch, Global Eq, CLAHE)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "part2_contrast_comparison.png"), bbox_inches="tight")
    plt.close()
    print("Saved all Lab 03 figures successfully.")


if __name__ == "__main__":
    main()
