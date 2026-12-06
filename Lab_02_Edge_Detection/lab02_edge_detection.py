import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data


def edge_detection(image_path, output_dir):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Image not found or path is incorrect: {image_path}")
        return

    img_blur = cv2.GaussianBlur(img, (3, 3), 0)

    sobelx = cv2.Sobel(img_blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel_combined = cv2.magnitude(sobelx, sobely)

    sobel_uint8 = cv2.normalize(sobel_combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    edges_canny = cv2.Canny(img_blur, 100, 200)

    sobel_nonzero = np.count_nonzero(sobel_uint8 > 50)
    canny_nonzero = np.count_nonzero(edges_canny > 0)
    total_pixels = img.size
    print(f"Image shape: {img.shape} ({total_pixels:,} pixels)")
    print(f"Sobel strong gradient pixels (>50): {sobel_nonzero:,} ({100.0 * sobel_nonzero / total_pixels:.2f}%)")
    print(f"Canny binary edge pixels (=255):    {canny_nonzero:,} ({100.0 * canny_nonzero / total_pixels:.2f}%)")

    cv2.imwrite(os.path.join(output_dir, "sobel_edges.png"), sobel_uint8)
    cv2.imwrite(os.path.join(output_dir, "canny_edges.png"), edges_canny)

    plt.figure(figsize=(13, 4.8), dpi=150)

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image (input.jpg)", fontsize=11, fontweight="bold")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(sobel_combined, cmap="gray")
    plt.title("Sobel Edge Detection\n(Gradient Magnitude)", fontsize=11, fontweight="bold")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(edges_canny, cmap="gray")
    plt.title("Canny Edge Detection\n(Thresholds: 100, 200)", fontsize=11, fontweight="bold")
    plt.axis("off")

    plt.suptitle("Lab Exercise 2: Sobel vs. Canny Edge Detection Comparison", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    comparison_path = os.path.join(output_dir, "edge_detection_comparison.png")
    plt.savefig(comparison_path, bbox_inches="tight")
    plt.close()
    print(f"Saved side-by-side comparison to: {comparison_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, "input.jpg")

    if not os.path.exists(input_path):
        cv2.imwrite(input_path, data.camera())

    edge_detection(input_path, script_dir)
