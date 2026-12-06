import os
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data


def try_create_surf(hessian_threshold=400, upright=False):
    if not hasattr(cv2, "xfeatures2d") or not hasattr(cv2.xfeatures2d, "SURF_create"):
        return None, "cv2.xfeatures2d.SURF_create is unavailable in this OpenCV build."
    try:
        surf = cv2.xfeatures2d.SURF_create(hessianThreshold=hessian_threshold, upright=upright)
        return surf, None
    except cv2.error as e:
        return None, f"SURF unavailable (nonfree/patent-locked in standard wheel): {str(e).splitlines()[0]}"


def match_descriptors(desc1, desc2, norm_type, ratio=0.75):
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return []
    bf = cv2.BFMatcher(norm_type)
    raw_matches = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                good.append(m)
    return sorted(good, key=lambda x: x.distance)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    img1_path = os.path.join(out_dir, "sample_image.jpg")
    img2_path = os.path.join(out_dir, "sample_image_transformed.jpg")

    if not os.path.exists(img1_path):
        cv2.imwrite(img1_path, cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR))

    img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
    h, w = img1.shape

    M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 0.9)
    img2 = cv2.warpAffine(img1, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    img2 = cv2.convertScaleAbs(img2, alpha=1.05, beta=5)
    cv2.imwrite(img2_path, img2)

    surf, surf_err = try_create_surf(hessian_threshold=400, upright=False)
    usurf, _ = try_create_surf(hessian_threshold=400, upright=True)

    detectors = []
    if surf is not None:
        detectors.append(("SURF (Hessian=400)", surf, cv2.NORM_L2))
        detectors.append(("U-SURF (Upright)", usurf, cv2.NORM_L2))
    else:
        print(f"[Note] {surf_err}")
        print("[Note] Proceeding with SIFT, ORB, and AKAZE (free OpenCV alternatives per lab notes).")

    detectors.extend([
        ("SIFT", cv2.SIFT_create(), cv2.NORM_L2),
        ("ORB (n=1000)", cv2.ORB_create(nfeatures=1000), cv2.NORM_HAMMING),
    ])

    results = []
    print("\n=== Feature Detection & Matching Benchmark ===")
    for name, det, norm in detectors:
        t0 = time.perf_counter()
        kp1, des1 = det.detectAndCompute(img1, None)
        t_ms = (time.perf_counter() - t0) * 1000.0
        kp2, des2 = det.detectAndCompute(img2, None)
        good_matches = match_descriptors(des1, des2, norm, ratio=0.75)
        des_shape = des1.shape if des1 is not None else (0, 0)
        print(
            f"{name:24s} | kp1={len(kp1):4d} | kp2={len(kp2):4d} | "
            f"desc={str(des_shape):12s} | time={t_ms:6.2f} ms | good_matches={len(good_matches):4d}"
        )
        results.append({
            "name": name, "kp1": kp1, "kp2": kp2, "des1": des1, "des2": des2,
            "time_ms": t_ms, "good_matches": good_matches
        })

    sift_demo = cv2.SIFT_create()
    kp_r1, d_r1 = sift_demo.detectAndCompute(img1, None)
    kp_r2, d_r2 = sift_demo.detectAndCompute(img2, None)
    kp_u1 = [cv2.KeyPoint(k.pt[0], k.pt[1], k.size, 0.0, k.response, k.octave, k.class_id) for k in kp_r1]
    kp_u2 = [cv2.KeyPoint(k.pt[0], k.pt[1], k.size, 0.0, k.response, k.octave, k.class_id) for k in kp_r2]
    _, d_u1 = sift_demo.compute(img1, kp_u1)
    _, d_u2 = sift_demo.compute(img2, kp_u2)
    m_rot = match_descriptors(d_r1, d_r2, cv2.NORM_L2)
    m_up = match_descriptors(d_u1, d_u2, cv2.NORM_L2)
    print(f"\nUpright vs. Rotation-Invariant (15° rotated view):")
    print(f"  Rotation-Invariant matches: {len(m_rot)} | Upright (fixed 0° orientation, U-SURF concept) matches: {len(m_up)}")

    n_det = len(results)
    fig, axes = plt.subplots(1, n_det, figsize=(5 * n_det, 5), dpi=150)
    if n_det == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        vis = cv2.drawKeypoints(
            img1, r["kp1"][:300], None, (0, 120, 255),
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{r['name']}\n{len(r['kp1'])} keypoints ({r['time_ms']:.1f} ms)", fontsize=10.5, fontweight="bold")
        ax.axis("off")
    plt.suptitle("Lab Exercise 4: Rich Keypoints Visualization Across Feature Detectors", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(os.path.join(out_dir, "keypoints_comparison.png"), bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(n_det, 1, figsize=(12, 4.2 * n_det), dpi=150)
    if n_det == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        match_vis = cv2.drawMatches(
            img1, r["kp1"], img2, r["kp2"], r["good_matches"][:40], None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        ax.imshow(cv2.cvtColor(match_vis, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"{r['name']}: Top 40 of {len(r['good_matches'])} Good Matches (Lowe's Ratio 0.75)",
            fontsize=11, fontweight="bold"
        )
        ax.axis("off")
    plt.suptitle("Lab Exercise 4: Feature Matching Between Original and Transformed Views", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(out_dir, "feature_matching_comparison.png"), bbox_inches="tight")
    plt.close()

    if surf is not None:
        thresholds = [100, 200, 400, 800, 1600, 3200]
        counts = [len(cv2.xfeatures2d.SURF_create(hessianThreshold=t).detect(img1, None)) for t in thresholds]
        xlabel = "SURF Hessian Threshold"
    else:
        thresholds = [0.01, 0.02, 0.04, 0.06, 0.08, 0.12]
        counts = [len(cv2.SIFT_create(contrastThreshold=t).detect(img1, None)) for t in thresholds]
        xlabel = "SIFT Contrast Threshold (Analogous to SURF Hessian Threshold)"

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.plot(thresholds, counts, marker="o", linewidth=2.2, color="#1E3A8A")
    for x, y in zip(thresholds, counts):
        ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_title("Effect of Detection Threshold on Number of Keypoints", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of Detected Keypoints")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "threshold_sensitivity.png"), bbox_inches="tight")
    plt.close()
    print("Saved all Lab 04 figures successfully.")


if __name__ == "__main__":
    main()
