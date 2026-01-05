# Document Layout Detection – YOLO + DETR Ensemble

This project provides a high‑performance **document layout detection** pipeline that ensembles:

- **DocLayout YOLO (YOLOv10)** – CNN‑based object detector (via `doclayout-yolo`)
- **DETR Layout Model** – Transformer‑based detector (`cmarkea/detr-layout-detection`)

The system runs both models on each page, fuses their predictions using a **confidence + consensus** strategy, performs **automatic preprocessing** (blur/sharpen + skew correction), and optionally runs **OCR with Mistral** to export Markdown.

---

## ✨ Key Features

### 1. Ensemble of Two Strong Layout Models

- [`models.doclayout_yolo_runner.DoclayoutYOLORunner`](models/doclayout_yolo_runner.py) (DocLayout YOLO)
- [`models.detr_runner.DETRRunner`](models/detr_runner.py) (DETR segmentation model)

Both are mapped to a unified label set:

```text
1: Text
2: Title
3: List
4: Table
5: Figure
```

### 2. Smart Model Selection (Confidence + Consensus Fusion)

For each image, both models produce predictions.  
[`utils.evaluator.Evaluator`](utils/evaluator.py) computes:

- **Average confidence** of predictions per model
- **Consensus score** between models:
  - Box‑level IoU using $ \text{IoU} \ge \text{iou\_threshold} $
  - Matching labels
- **Combined score**:
  
  $$\text{score} = w_c \cdot \text{avg\_conf} + w_s \cdot \text{consensus}$$

where $w_c$ and $w_s$ are user‑configurable weights that sum to $1$.

The model with the highest combined score is selected per image, and its detections are saved.

### 3. Advanced Preprocessing

[`utils.preprocessor.ImagePreprocessor`](utils/preprocessor.py):

- Detects blur using FFT and sharpens when needed
- Estimates skew angle via `deskew.determine_skew`
- Rotates and saves a **preprocessed** copy in a `preprocessed_<folder>` directory
- All inference (YOLO + DETR) uses the preprocessed image, but outputs are still named after the original file

### 4. Batch & Single‑Image Inference

- [`main.py`](main.py) exposes:
  - **Batch mode** for entire directories
  - **Single‑image** mode
- Efficient micro‑batching inside each runner to reduce VRAM usage:
  - [`models.doclayout_yolo_runner.DoclayoutYOLORunner.run_batch`](models/doclayout_yolo_runner.py)
  - [`models.detr_runner.DETRRunner.run_batch`](models/detr_runner.py)

### 5. Output Saving

[`utils.saver.JSONSaver`](utils/saver.py):

- Saves results in a simple COCO‑style JSON:
  - `file_name`
  - `annotations: [{bbox: [x, y, w, h], category_id: int}, ...]`
- One JSON per image in the chosen `--output_dir`

Low‑confidence images (average confidence $\le 0.8$ for any model) are logged to:

- `LowConfidenceImages.txt`

### 6. Visualization

[`utils.visualizer.Visualizer`](utils/visualizer.py):

- Draws bounding boxes and scores on the selected model’s output
- Saves a PNG alongside the JSON (same stem, `_output.png`) when `--visualize` is enabled

### 7. OCR to Markdown (Mistral)

[`utils.ocr.OCR`](utils/ocr.py):

- Uses **Mistral OCR** (`mistral-ocr-latest` model) via the `mistralai` SDK
- Converts the preprocessed (or original) image to a **Markdown file**
- Extracts inline figures as image files and rewrites Markdown image links
- Output is stored in `<output_dir>/ocr/` when `--ocr` is passed

---

## 📂 Project Structure

```text
├── main.py                     # CLI entrypoint (YOLO + DETR ensemble)
├── app.py                      # Streamlit demo (optional, ensemble UI)
├── models/
│   ├── doclayout_yolo_runner.py  # Doclayout YOLO runner (batched)
│   ├── detr_runner.py            # DETR runner (batched)
├── utils/
│   ├── evaluator.py              # Confidence + consensus fusion logic
│   ├── preprocessor.py           # Blur detection, sharpening, skew correction
│   ├── saver.py                  # COCO-style JSON writer
│   ├── visualizer.py             # Bounding box overlay & PNG export
│   ├── ocr.py                    # OCR to Markdown via Mistral API
├── publaynet_best.pt           # DocLayout YOLO weights (example)
├── ensemble_output/            # Default output folder (JSON + PNG + OCR)
├── Dockerfile                  # GPU-optimized container for batch inference
├── requirements.txt
└── README.md
```

---

## 🔧 Installation

### 1. Clone Repository

```bash
git clone <your-repo-url>
cd <project-folder>
```

### 2. Create and Activate Virtual Environment

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows
# .venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Key libraries:

- `torch`, `torchvision`, `torchmetrics`, `pycocotools`
- `ultralytics`, `doclayout-yolo`
- `transformers`, `huggingface_hub`
- `opencv-python-headless`, `scikit-image`, `deskew`
- `tqdm`, `numpy`, `mistralai`, `python-dotenv`, `python-datauri`

### 4. Model Weights

Place your DocLayout YOLO weights in the project root (default):

- `publaynet_best.pt`

Or pass a custom path via `--doclayoutmodel`.

### 5. Environment Variables (OCR)

OCR requires a Mistral API key. Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key_here
```

`utils/ocr.py` loads it with `python-dotenv`.  
If `MISTRAL_API_KEY` is missing and you run with `--ocr`, the code will raise a runtime error.

---

## 🚀 Usage (CLI)

The main entrypoint is [`main.py`](main.py).  
Supported image formats: `.png`, `.jpg`, `.jpeg`.

### 1. Run on a Single Image

```bash
python main.py \
  --image path/to/image.png \
  --doclayoutmodel publaynet_best.pt \
  --output_dir ensemble_output \
  --confidence_weight 0.6 \
  --consensus_weight 0.4 \
  --iou_threshold 0.5 \
  --batch_size 1 \
  --visualize \
  --ocr
```

### 2. Run on a Dataset Directory (Batch Mode)

```bash
python main.py \
  --dataset path/to/images_dir \
  --doclayoutmodel publaynet_best.pt \
  --output_dir ensemble_output \
  --batch_size 16 \
  --confidence_weight 0.6 \
  --consensus_weight 0.4 \
  --iou_threshold 0.5 \
  --visualize \
  --ocr
```

### 3. CLI Arguments

| Argument                | Description                                    | Default              |
|-------------------------|------------------------------------------------|----------------------|
| `-i --image`            | Process a single image                         | —                    |
| `-d --dataset`          | Directory of images                            | —                    |
| `--doclayoutmodel`      | Path to DocLayout YOLO model                   | `publaynet_best.pt`  |
| `--output_dir`          | Output directory for JSON / PNG / OCR         | `ensemble_output/`   |
| `--confidence_weight`   | Weight for average confidence                  | `0.6`                |
| `--consensus_weight`    | Weight for consensus score                     | `0.4`                |
| `--iou_threshold`       | IoU threshold for consensus matching           | `0.5`                |
| `--batch_size`          | External batch size over images                | `16`                 |
| `-v --visualize`        | Save PNGs with drawn bounding boxes            | `False`              |
| `--ocr`                 | Run OCR and export Markdown                    | `False`              |

**Note:** `confidence_weight + consensus_weight` must equal `1.0`. The assertion is enforced in [`utils.evaluator.Evaluator.confidence_consensus`](utils/evaluator.py).

---

## 🧠 How the Ensemble Works

1. For each image:
   - Run **DocLayout YOLO** via [`models.doclayout_yolo_runner.DoclayoutYOLORunner.run_batch`](models/doclayout_yolo_runner.py)
   - Run **DETR** via [`models.detr_runner.DETRRunner.run_batch`](models/detr_runner.py)
2. Both models output:
   - `img` (RGB numpy array)
   - `boxes` ($N \times 4$ tensor, `xyxy`)
   - `scores` ($N$)
   - `labels` ($N$, mapped to `{1..5}`)
3. [`utils.evaluator.Evaluator.confidence_consensus`](utils/evaluator.py) computes:
   - For each model:
     - `avg_conf` = mean of all scores
     - `consensus` = fraction of boxes that have at least one match (IoU + same label) in the other model(s)
     - `combined_score` as weighted sum
4. The model with the highest `combined_score` is selected; its boxes and labels are:
   - Saved as COCO‑style JSON via [`utils.saver.JSONSaver.save`](utils/saver.py)
   - Optionally visualized via [`utils.visualizer.Visualizer.visualize`](utils/visualizer.py)
   - Optionally used as input for OCR via [`utils.ocr.OCR.ocr_image_to_markdown`](utils/ocr.py)

---

## 📤 Output Format

For each input image `image_001.png`, the pipeline writes:

- JSON: `ensemble_output/image_001.json`

  ```json
  {
    "file_name": "image_001.png",
    "annotations": [
      {
        "bbox": [x, y, w, h],
        "category_id": 1
      }
      // ...
    ]
  }
  ```

- Optional visualization (if `--visualize`):

  ```text
  ensemble_output/image_001_output.png
  ```

- Optional OCR (if `--ocr`):

  ```text
  ensemble_output/ocr/image_001.md
  ensemble_output/ocr/image_001_fig_1.png
  ensemble_output/ocr/image_001_fig_2.png
  ...
  ```

- Global log of low‑confidence images:

  ```text
  LowConfidenceImages.txt
  ```

---

## 🐳 Docker Usage

A production‑oriented GPU Dockerfile is provided in [`Dockerfile`](Dockerfile).

Build:

```bash
docker build -t layout-ensemble .
```

Run on a folder of images (GPU required, CUDA 12.1):

```bash
docker run --gpus all --rm \
  -v /path/to/images:/workspace/input \
  -v /path/to/output:/workspace/output \
  -e MISTRAL_API_KEY=$MISTRAL_API_KEY \
  layout-ensemble
```

The container entrypoint runs:

```bash
python main.py \
  -d /workspace/input \
  --doclayoutmodel /workspace/publaynet_best.pt \
  --output_dir /workspace/output
```

---