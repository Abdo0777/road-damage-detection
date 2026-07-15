# 🛣️ Road Damage Object Detection

An end-to-end computer vision project that trains, compares, and deploys YOLO-based
object detection models to identify and localize road surface damage from images
and video — built as a full ML pipeline from raw dataset to a live deployment app.

## Objective

Detect and classify six types of road damage using YOLO object detection:

- Alligator cracking
- Block cracking
- Crack (general)
- Longitudinal crack
- Pothole
- Transverse crack

## Dataset

- Source: [Road Damage Dataset](https://universe.roboflow.com/trafficsignssafeway/road-damage-l1ju7) (Roboflow, CC BY 4.0)
- 6,768 images across train / valid / test splits
- Originally 7 classes; the `edge` class was dropped due to extreme scarcity
  (21 train / 1 valid / 0 test instances — not enough data to train or evaluate reliably)
- Class distribution is imbalanced: `pothole` and `alligator` dominate, while `block`
  and `transverse` are comparatively rare — noted as a limitation in the analysis below

## Models Compared

Three YOLO architectures were trained and evaluated under identical conditions
(25 epochs, imgsz=416, batch=32) for a fair baseline comparison:

| Model | mAP50 | mAP50-95 | Precision | Recall | Params | Size | Inference |
|---|---|---|---|---|---|---|---|
| YOLOv8n | 0.464 | 0.271 | 0.533 | 0.446 | 3.01M | 5.93 MB | ~0.9 ms |
| YOLO11n | 0.463 | 0.272 | 0.575 | 0.430 | 2.58M | 5.19 MB | ~2.2 ms |
| YOLOv9t | 0.470 | 0.277 | 0.566 | 0.454 | 1.97M | 4.60 MB | ~1.3 ms |

**YOLOv9t** was selected for hyperparameter tuning based on the strongest baseline
mAP, recall, and parameter efficiency.

## Hyperparameter Tuning

YOLOv9t was retrained with more epochs and a larger input resolution
(50 epochs, imgsz=640, batch=16):

| Model | mAP50 | mAP50-95 | Precision | Recall | Inference |
|---|---|---|---|---|---|
| YOLOv9t (baseline) | 0.470 | 0.277 | 0.566 | 0.454 | ~1.3 ms |
| **YOLOv9t (tuned)** | **0.496** | **0.293** | 0.575 | **0.476** | ~5.1 ms |

The tuned configuration improved mAP50, mAP50-95, and recall across the board, at
the cost of slower per-image inference — a direct effect of the larger 640px input
resolution rather than architectural inefficiency. This is the final model used in
the deployment app.

### Per-class performance (tuned YOLOv9t)

| Class | mAP50 |
|---|---|
| Block | 0.794 |
| Pothole | 0.605 |
| Transverse | 0.588 |
| Alligator | 0.373 |
| Crack | 0.342 |
| Longitudinal | 0.277 |

`Longitudinal` and `alligator` remain the weakest classes across all models tested —
likely due to thin, low-contrast crack patterns that are harder to localize precisely
than potholes or block cracking, which have more distinct visual boundaries.

## Deployment App

Built with **Gradio**, styled with a dark navy / lime green theme. Supports:

- 📷 **Image Detection** — upload a single image, get annotated results + a class-count summary
- 🎬 **Video Detection** — upload a video for frame-by-frame damage detection
- 🔴 **Live Webcam Detection** — real-time detection from a live camera feed

### Running locally

```bash
pip install -r requirements.txt
python app.py
```

The app opens at `http://127.0.0.1:7860`.

## Project Structure

```
road_damage/
├── app.py                  # Gradio deployment app
├── requirements.txt
├── road_damage_best.pt     # Final trained model (YOLOv9t, tuned)
└── results_*/               # Training curves & confusion matrices per model
```

## Limitations & Notes

- The `edge` class was removed from the dataset due to insufficient data (see above);
  all reported metrics reflect the remaining six classes.
- mAP50-95 (averaged across IoU thresholds 0.5–0.95) is reported in place of a single
  fixed IoU metric, consistent with standard object detection benchmarking practice.
- Video and webcam detection run on CPU by default; per-frame inference speed will
  be substantially faster with a CUDA-enabled GPU.

## Dataset Attribution

Road Damage Dataset by TrafficSignsSafeway, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via
[Roboflow Universe](https://universe.roboflow.com/trafficsignssafeway/road-damage-l1ju7).
