import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    sample_path = os.path.join(out_dir, "sample_image.jpg")

    if not os.path.exists(sample_path):
        rgb_sample = data.astronaut()
        cv2.imwrite(sample_path, cv2.cvtColor(rgb_sample, cv2.COLOR_RGB2BGR))

    img_bgr = cv2.imread(sample_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not load image at {sample_path}")

    height, width, channels = img_bgr.shape
    print("=== Part 1: Image Dimensions & Properties ===")
    print(f"Image shape (H, W, C): {img_bgr.shape}")
    print(f"Height: {height} px | Width: {width} px | Channels: {channels} (BGR order)")
    print(f"Data type: {img_bgr.dtype} | Total pixels: {height * width:,}")

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    print(f"Grayscale shape (H, W): {img_gray.shape}")
    cv2.imwrite(os.path.join(out_dir, "01_original.jpg"), img_bgr)
    cv2.imwrite(os.path.join(out_dir, "02_grayscale.jpg"), img_gray)

    coords = [(100, 200), (256, 256), (400, 150)]
    print("\nOriginal BGR pixel values at sample coordinates:")
    for (y, x) in coords:
        print(f"  Pixel (y={y}, x={x}): BGR={img_bgr[y, x].tolist()} | Gray={int(img_gray[y, x])}")

    img_modified = img_bgr.copy()
    original_pixel = img_modified[100, 200].tolist()
    img_modified[100, 200] = [0, 255, 0]
    img_modified[80:120, 180:220] = [0, 255, 0]
    modified_pixel = img_modified[100, 200].tolist()
    print(f"\nModified pixel (y=100, x=200): {original_pixel} -> {modified_pixel} (Pure Green in BGR)")
    cv2.imwrite(os.path.join(out_dir, "03_pixel_modified.jpg"), img_modified)

    print("\n=== Part 2: Basic Image Operations ===")
    roi = img_bgr[20:260, 140:380]
    print(f"Cropped ROI shape: {roi.shape} (y=20:260, x=140:380)")
    cv2.imwrite(os.path.join(out_dir, "04_cropped_roi.jpg"), roi)

    img_small = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    img_large = cv2.resize(img_bgr, (768, 768), interpolation=cv2.INTER_CUBIC)
    print(f"Resized smaller shape: {img_small.shape} | Resized larger shape: {img_large.shape}")
    cv2.imwrite(os.path.join(out_dir, "05_resized_small_256x256.jpg"), img_small)
    cv2.imwrite(os.path.join(out_dir, "06_resized_large_768x768.jpg"), img_large)

    img_rot90 = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    print(f"Rotated 90° clockwise shape: {img_rot90.shape}")
    cv2.imwrite(os.path.join(out_dir, "07_rotated_90_clockwise.jpg"), img_rot90)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), dpi=150)
    panels = [
        (cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), f"Original Color (BGR->RGB)\n{img_bgr.shape}"),
        (img_gray, f"Grayscale Conversion\n{img_gray.shape}"),
        (cv2.cvtColor(img_modified, cv2.COLOR_BGR2RGB), "Pixel Modification\n(Green patch at y=80:120, x=180:220)"),
        (cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), f"Cropped ROI\n{roi.shape}"),
        (cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB), f"Resized (Smaller)\n{img_small.shape}"),
        (cv2.cvtColor(img_rot90, cv2.COLOR_BGR2RGB), f"Rotated 90° Clockwise\n{img_rot90.shape}"),
    ]
    for ax, (im, title) in zip(axes.flat, panels):
        if im.ndim == 2:
            ax.imshow(im, cmap="gray")
        else:
            ax.imshow(im)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Lab Exercise 1: Digital Image Representation & Manipulation", fontsize=13, fontweight="bold")
    plt.tight_layout()
    summary_path = os.path.join(out_dir, "lab01_summary_figure.png")
    plt.savefig(summary_path, bbox_inches="tight")
    plt.close()
    print(f"\nSaved summary visualization to: {summary_path}")


if __name__ == "__main__":
    main()
