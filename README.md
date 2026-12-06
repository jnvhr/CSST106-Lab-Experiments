# CSST106 — Computer Vision Laboratory Compilation

**Author:** Janvher Lucas Sarmiento  
**Course:** CSST106 — Computer Vision  
**Web UI Entry:** [`index.html`](./index.html)

---

## Laboratory Directory & Deliverables (01–07)

| Lab | Directory | Source Script(s) | Hard-Copy Report | Key Outputs & Metrics |
|---|---|---|---|---|
| **01** | [`Lab_01_Images/`](./Lab_01_Images) | `lab01_image_manipulation.py` | `Lab_01_Images_Report.docx` | `512×512×3` astronaut · 7 saved transforms (`lab01_summary_figure.png`) |
| **02** | [`Lab_02_Edge_Detection/`](./Lab_02_Edge_Detection) | `lab02_edge_detection.py` | `Lab_02_Edge_Detection_Report.docx` | `3×3` Gaussian + Sobel (`CV_64F`) & Canny `(100, 200)` (`edge_detection_comparison.png`) |
| **03** | [`Lab_03_Histogram/`](./Lab_03_Histogram) | `lab03_histogram_equalization.py` | `Lab_03_Histogram_Report.docx` | 4 contrast pipelines · YUV & `8×8` CLAHE (`part2_contrast_comparison.png`) |
| **04** | [`Lab_04_SURF_Feature_Detection/`](./Lab_04_SURF_Feature_Detection) | `lab04_surf_feature_detection.py` | `Lab_04_SURF_Feature_Detection_Report.docx` | `15° / 0.9×` warp · Lowe's ratio `0.75` (`feature_matching_comparison.png`) |
| **05** | [`Lab_05_PCA_in_CV/`](./Lab_05_PCA_in_CV) | `lab05_pca_eigenfaces.py` | `Lab_05_PCA_Report.pdf` | `84.88%` test acc · 85 PCs for 90% variance (`eigenfaces_first12.png`) |
| **06** | [`Lab_06_YOLOv11_Object_Detection/`](./Lab_06_YOLOv11_Object_Detection) | `part1_realtime_yolo11.py`, `part2_and_3_dataset_and_train.py` | `Lab_06_YOLOv11_Report.docx` | `mAP@50 1.00` · `mAP@50-95 0.9428` (`part4_custom_detections.png`) |
| **07** | [`Lab_07_Segmentation/`](./Lab_07_Segmentation) | `lab07_segmentation.py` | `Lab_07_Segmentation_Report.docx` | Otsu IoU `0.9993` · Watershed `0.9777` + DeepLabV3 (`04_semantic_segmentation_deeplabv3.png`) |

---

## Running Locally

Serve the repository root over HTTP so interactive lab previews, saved figures, and JSON assets load properly:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/`.
