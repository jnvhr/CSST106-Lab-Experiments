import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score


def plot_gallery(images, titles, h, w, save_path, n_row=3, n_col=4, suptitle=None):
    fig = plt.figure(figsize=(2.2 * n_col, 2.7 * n_row + 0.6), dpi=150)
    top_margin = 0.80 if n_row <= 2 else 0.86
    plt.subplots_adjust(bottom=0.03, left=0.02, right=0.98, top=top_margin, hspace=0.45, wspace=0.20)
    for i in range(min(n_row * n_col, len(images))):
        plt.subplot(n_row, n_col, i + 1)
        plt.imshow(images[i].reshape((h, w)), cmap=plt.cm.gray)
        plt.title(titles[i], size=9.5, fontweight="bold", pad=6)
        plt.xticks(())
        plt.yticks(())
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.97)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("Loading LFW dataset (min_faces_per_person=70, resize=0.4)...")
    lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)

    n_samples, h, w = lfw_people.images.shape
    X = lfw_people.data
    y = lfw_people.target
    target_names = lfw_people.target_names
    n_classes = target_names.shape[0]

    print(f"Total dataset size:")
    print(f"  n_samples:  {n_samples}")
    print(f"  n_features: {X.shape[1]} ({h}x{w} pixels)")
    print(f"  n_classes:  {n_classes} ({list(target_names)})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train set:  {X_train.shape[0]} | Test set: {X_test.shape[0]}")

    n_components = 150
    print(f"\nExtracting the top {n_components} eigenfaces from {X_train.shape[0]} faces...")
    t0 = time.time()
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        whiten=True,
        random_state=42,
    ).fit(X_train)
    pca_time = time.time() - t0
    print(f"Done in {pca_time:.3f}s")

    X_train_pca = pca.transform(X_train)
    X_test_pca = pca.transform(X_test)
    print(f"Reduced shapes -> X_train_pca: {X_train_pca.shape}, X_test_pca: {X_test_pca.shape}")

    eigenfaces = pca.components_.reshape((n_components, h, w))
    eigenface_titles = [f"Eigenface {i}" for i in range(eigenfaces.shape[0])]
    plot_gallery(
        eigenfaces[:12],
        eigenface_titles[:12],
        h, w,
        save_path=os.path.join(out_dir, "eigenfaces_first12.png"),
        n_row=3, n_col=4,
        suptitle="Task 3: Top 12 Principal Components (Eigenfaces)",
    )

    first3_last3 = np.concatenate([eigenfaces[:3], eigenfaces[-3:]], axis=0)
    f3l3_titles = [
        f"Eigenface 0\n(var: {pca.explained_variance_ratio_[0]*100:.2f}%)",
        f"Eigenface 1\n(var: {pca.explained_variance_ratio_[1]*100:.2f}%)",
        f"Eigenface 2\n(var: {pca.explained_variance_ratio_[2]*100:.2f}%)",
        f"Eigenface 147\n(var: {pca.explained_variance_ratio_[147]*100:.3f}%)",
        f"Eigenface 148\n(var: {pca.explained_variance_ratio_[148]*100:.3f}%)",
        f"Eigenface 149\n(var: {pca.explained_variance_ratio_[149]*100:.3f}%)",
    ]
    plot_gallery(
        first3_last3,
        f3l3_titles,
        h, w,
        save_path=os.path.join(out_dir, "eigenfaces_first3_vs_last3.png"),
        n_row=2, n_col=3,
        suptitle="Post-Lab Q2: First 3 Eigenfaces (Global Structure) vs. Last 3 Eigenfaces (Fine Detail/Noise)",
    )

    print("\nFitting the SVM classifier (kernel='rbf', class_weight='balanced')...")
    t0 = time.time()
    clf = SVC(kernel="rbf", class_weight="balanced", random_state=42)
    clf.fit(X_train_pca, y_train)
    svm_time = time.time() - t0
    print(f"Done in {svm_time:.3f}s")

    print("\nPredicting people's names on the test set...")
    y_pred = clf.predict(X_test_pca)
    acc = accuracy_score(y_test, y_pred)
    report_str = classification_report(y_test, y_pred, target_names=target_names)
    print(f"Overall Test Accuracy: {acc * 100:.2f}%\n")
    print(report_str)

    pca_no_whiten = PCA(n_components=n_components, svd_solver="randomized", whiten=False, random_state=42).fit(X_train)
    clf_nw = SVC(kernel="rbf", class_weight="balanced", random_state=42).fit(pca_no_whiten.transform(X_train), y_train)
    acc_nw = accuracy_score(y_test, clf_nw.predict(pca_no_whiten.transform(X_test)))
    print(f"Comparison -> Accuracy with whiten=True: {acc*100:.2f}% vs. whiten=False: {acc_nw*100:.2f}%")

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_90 = int(np.argmax(cum_var >= 0.90) + 1)
    total_var_150 = float(cum_var[-1])
    print(f"\nPost-Lab Q1: Components required for >=90% variance: {n_90} (exact: {cum_var[n_90-1]*100:.2f}%)")
    print(f"Total variance retained by 150 components: {total_var_150*100:.2f}%")

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    comps = np.arange(1, n_components + 1)
    ax.plot(comps, cum_var * 100, color="#1E3A8A", linewidth=2.2, label="Cumulative Explained Variance")
    ax.axhline(90, color="#DC2626", linestyle="--", linewidth=1.4, label="90% Variance Threshold")
    ax.axvline(n_90, color="#059669", linestyle="--", linewidth=1.4, label=f"n = {n_90} components ({cum_var[n_90-1]*100:.2f}%)")
    ax.scatter([n_90], [cum_var[n_90 - 1] * 100], color="#DC2626", zorder=5, s=55)
    ax.set_title("Post-Lab Q1: Cumulative Explained Variance vs. Number of Principal Components", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_xlim(1, n_components)
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cumulative_explained_variance.png"), bbox_inches="tight")
    plt.close(fig)

    mis_idx = np.where(y_pred != y_test)[0]
    print(f"\nPost-Lab Q4: Total misclassified test images: {len(mis_idx)} / {len(y_test)}")
    n_show = min(8, len(mis_idx))
    failed_imgs = X_test[mis_idx[:n_show]]
    failed_titles = [
        f"Pred: {target_names[y_pred[i]].split()[-1]}\nTrue: {target_names[y_test[i]].split()[-1]}"
        for i in mis_idx[:n_show]
    ]
    plot_gallery(
        failed_imgs,
        failed_titles,
        h, w,
        save_path=os.path.join(out_dir, "failure_analysis.png"),
        n_row=2, n_col=4,
        suptitle="Post-Lab Q4: Sample Misclassified Test Faces (Failure Analysis)",
    )

    metrics = {
        "n_samples": int(n_samples),
        "h": int(h),
        "w": int(w),
        "n_features": int(X.shape[1]),
        "n_classes": int(n_classes),
        "target_names": list(target_names),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_components": int(n_components),
        "pca_time_s": round(pca_time, 3),
        "svm_time_s": round(svm_time, 3),
        "accuracy_whiten": round(acc * 100, 2),
        "accuracy_no_whiten": round(acc_nw * 100, 2),
        "n_90_variance": int(n_90),
        "var_at_n90_pct": round(float(cum_var[n_90 - 1] * 100), 2),
        "var_at_150_pct": round(total_var_150 * 100, 2),
        "n_misclassified": int(len(mis_idx)),
        "classification_report": report_str,
        "failed_examples": [
            {"pred": target_names[y_pred[i]], "true": target_names[y_test[i]]}
            for i in mis_idx[:n_show]
        ],
    }
    with open(os.path.join(out_dir, "lab05_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved Lab 05 plots and metrics JSON successfully.")


if __name__ == "__main__":
    main()
