## Prithvi Soil / Crop Backend Documentation

This document describes the **backend, data pipeline, model training, and evaluation** used in this project. It focuses on the Python backend under `Backend/`, the EuroSAT multispectral dataset, the Prithvi-based model, and the FastAPI service that exposes inference.

---

## High-Level Overview

- **Core task**: Multispectral (Sentinel‑2) crop/land-cover classification on **EuroSAT** with an additional **crop health score**.
- **Backbone**: `Prithvi_EO_V1_100M.pt` self-supervised encoder (IBM‑NASA Prithvi-EO 100M).
- **Dataset**: 13‑band EuroSAT (Sentinel‑2) loaded via `torchgeo.datasets.EuroSAT`.
- **Training script**: `Model/Training.py`.
- **Inference & grid analysis**: `Model/infer.py`.
- **API service**: `API/app.py` (FastAPI).
- **Helper utilities**:
  - `Data/Get_data.py` – download multispectral EuroSAT locally.
  - `download_rgb.py` – generate RGB PNG from a multispectral scene.
  - `Model/view_sample.py` – visualize a sample EuroSAT tile.

---

## Dataset and Data Management

### Dataset: EuroSAT Multispectral

- **Source**: `torchgeo.datasets.EuroSAT` (multispectral 13‑band Sentinel‑2 variant).
- **Classes** (10-way classification, shared across training and inference):
  - `AnnualCrop`
  - `Forest`
  - `HerbaceousVegetation`
  - `Highway`
  - `Industrial`
  - `Pasture`
  - `PermanentCrop`
  - `Residential`
  - `River`
  - `SeaLake`
- **Image characteristics**:
  - Tile size: \(64 \times 64\) pixels.
  - Channels: 13 spectral bands in original `.tif` scenes.
  - Data type: typically integer reflectance values.

### Data Directory Layout

The project expects the EuroSAT data to live under `Data/eurosat_data`, with the `torchgeo`-generated `ds` folder when downloaded by `Get_data.py`:

- `Data/`
  - `eurosat_data/`
    - `ds/` (created by `torchgeo` when downloading)
      - `images/remote_sensing/otherDatasets/sentinel_2/tif/<ClassName>/*.tif`
    - `eurosat-train.txt` – list of (RGB) sample image filenames (used for convenience / experiments).

The model code automatically probes several possible locations for the dataset root; the primary expected path (when running from project root) is:

- `Data/eurosat_data`
- or `Data/eurosat_data/ds` (depending on how `torchgeo` stored data).

### Data Acquisition Script (`Data/Get_data.py`)

- **Purpose**: Download and locally cache the 13‑band EuroSAT dataset.
- Implementation highlights:
  - Uses `torchgeo.datasets.EuroSAT(root=<local_dir>, download=True)`.
  - Default `local_dir`: `"eurosat_data"`, relative to `Data/Get_data.py`.

Usage example:

```bash
cd Backend/..
python Data/Get_data.py
```

After this step, the training code can automatically find the dataset.

### RGB Convenience Exports

- `download_rgb.py`:
  - Loads the first `AnnualCrop` `.tif` tile from the EuroSAT directory.
  - Extracts **Red (B4, index 3)**, **Green (B3, index 2)**, **Blue (B2, index 1)** bands.
  - Performs **min‑max normalization** to `[0, 255]` and saves an `annual_crop_rgb.png` to the project root.
- `Data/eurosat-train.txt`:
  - Plain text list of `.jpg` filenames (e.g. `Residential_2029.jpg`, `Highway_1535.jpg`, …).
  - Useful for referencing or sampling RGB exports, not used directly by the main training loop.

---

## Model Architecture

### Backbone: Prithvi-EO 100M

- Implementation: `Backend/prithvi_model/prithvi_mae.py` and `config.json`.
- Model: `PrithviMAE` with a **ViT-style encoder**:
  - 3D patch embedding over space and time.
  - Transformer encoder with depth 12, embed dim 768, multi-head attention.
  - Positional, temporal, and (optionally) location encodings.
- In this project we use **encoder-only** mode:
  - Encoder is loaded from `Prithvi_EO_V1_100M.pt`.
  - Decoder used for masked autoencoding pretraining is not needed for fine-tuning; we only keep the encoder for feature extraction.

### Fine-Tuned Head: `PrithviSoilClassifier` (Training)

Defined in `Model/Training.py`:

- **Backbone**: `PrithviMAE.encoder` loaded from local weights:
  - Searches for `prithvi_model/Prithvi_EO_V1_100M.pt` relative to `Model/Training.py` and project root.
  - Loads encoder weights (filters out decoder keys, strips `encoder.` prefix).
- **Classification head**:
  - `Linear(768 → 512) → LayerNorm → GELU → Dropout(0.3)`
  - `Linear(512 → 256) → LayerNorm → GELU → Dropout(0.2)`
  - `Linear(256 → num_classes)` with `num_classes = 10`.
- **Crop health regression head**:
  - Similar multi-layer MLP:
  - `Linear(768 → 512) → LayerNorm → GELU → Dropout(0.3)`
  - `Linear(512 → 256) → LayerNorm → GELU → Dropout(0.2)`
  - `Linear(256 → 1) → Sigmoid()` to output health score in \([0, 1]\).
- **Freezing strategy**:
  - By default: `freeze_backbone = True`, `unfreeze_last_n_layers = 2`.
  - All encoder params are frozen, except the **last N transformer blocks** and the final normalization layer which are unfrozen to adapt to EuroSAT.
- **Parameter groups** (`get_param_groups`):
  - Backbone parameters (trainable subset) with learning rate scaled by `backbone_lr_multiplier` (default `0.1`).
  - Head parameters with base learning rate (`base_lr`).

### Inference Model: `PrithviSoilClassifier` (Inference)

Defined again (lightweight version) in `Model/infer.py`:

- Architecture matches `Training.py` (encoder + classification head + health head).
- Used to:
  - Load trained weights from `Model/checkpoints/prithvi_soil_best.pth`.
  - Support both **classification logits** and **health scores** at inference time.
  - Provide `get_features()` for feature extraction if needed.

---

## Data Preprocessing and Band Handling

### Band Selection (`BandSelector`)

Both training (`Training.py`) and inference (`infer.py`) share a `BandSelector` class with consistent band usage and normalization:

- **Selected bands** (Sentinel‑2 indices):
  - `BAND_INDICES = [1, 2, 3, 8, 11, 12]`
    - 1 → B2 (Blue)
    - 2 → B3 (Green)
    - 3 → B4 (Red)
    - 8 → B8A (Narrow NIR)
    - 11 → B11 (SWIR1)
    - 12 → B12 (SWIR2)
- **Normalization statistics** (approximate, expressed as PyTorch tensors):
  - `MEAN = [1370, 1370, 1370, 2630, 2630, 2630]`
  - `STD  = [700,  700,  700,  1100, 1100, 1100]`
- Given an input batch `batch` of shape `[B, 13, H, W]`:
  - Select the 6-band subset and normalize:
    - \(x = (batch[:, BAND\_INDICES] - \text{MEAN}) / \text{STD}\).

### Training-Time Data Loading (`get_dataloaders`)

Located in `Model/Training.py`:

- Auto-detects dataset root (trying multiple candidate paths under project root).
- Loads dataset:
  - `dataset = EuroSAT(root=root)` (multispectral).
- Deterministic train/validation split:
  - `val_split = 0.2` (20% validation).
  - Uses `torch.Generator().manual_seed(seed)` to ensure reproducible splits.
- Dataloaders:
  - `train_loader`:
    - `batch_size = Config.batch_size` (default 16).
    - `shuffle = True`.
    - `drop_last = True` for consistent batch sizes.
  - `val_loader`:
    - `batch_size = batch_size * 2` (default 32).
    - `shuffle = False`.
  - `NUM_WORKERS = 0` on Windows for compatibility, `4` on non‑Windows.
  - `pin_memory=True` when CUDA is available.

Within the training and validation loops, **raw images** from the dataset are passed through `BandSelector` before going into the model.

### RGB to 13‑Band Reconstruction (Inference)

`Model/infer.py` supports both multispectral `.tif` and RGB images:

- **Multispectral path**: `load_multispectral_image(image_path)`:
  - Reads 13 bands directly with `rasterio.open(...).read()`.
- **RGB path**: `load_rgb_image(image_path)`:
  - Reads an RGB (or grayscale / RGBA) image with PIL.
  - Resizes to \(64 \times 64\) to match EuroSAT training resolution.
  - **Critical step**: reconstructs a **pseudo 13‑band tensor**:
    - If a reference Sentinel‑2 tile is available:
      - Reverses the RGB min‑max normalization applied by `download_rgb.py`.
      - Recreates bands B2, B3, B4 and infers or copies NIR/SWIR bands from the reference.
    - Else:
      - Applies a fallback scaling to approximately match training data ranges for visible and NIR/SWIR bands.
  - Returns an array shaped `[13, H, W]`.
- All paths converge at `preprocess_image(img_13band, band_selector)`:
  - Converts to tensor → applies `BandSelector` → moves to correct device → returns `[1, 6, H, W]` ready for the model.

---

## Training Configuration and Procedure

### Config (`class Config` in `Model/Training.py`)

Key hyperparameters:

- **Model / fine-tuning**:
  - `num_classes = 10`.
  - `freeze_backbone = True`.
  - `unfreeze_last_n_layers = 2`.
- **Training**:
  - `batch_size = 16`.
  - `epochs = 25` (upper bound; early stopping may cut earlier).
  - `base_lr = 1e-4`.
  - `backbone_lr_multiplier = 0.1`.
  - `weight_decay = 0.01`.
  - `warmup_epochs = 3` (for LR scheduling).
  - `grad_clip_norm = 1.0`.
  - `grad_accumulation_steps = 2` (effective batch size = `batch_size * grad_accumulation_steps`).
- **Early stopping**:
  - `patience = 5`.
  - `min_delta = 0.001` (minimum improvement in validation loss to be considered).
- **Paths**:
  - `save_dir = "checkpoints"` (relative to `Model/`).
  - `best_model_name = "prithvi_soil_best.pth"`.
  - `final_model_name = "prithvi_soil_final.pth"`.

### Optimization and Scheduler

- **Optimizer**: `torch.optim.AdamW` with:
  - Different LR for backbone vs. head (via `get_param_groups`).
  - Weight decay `0.01`.
- **Learning-rate schedule**: `get_lr_scheduler`:
  - Linear warmup for `warmup_epochs * steps_per_epoch`.
  - Cosine decay over the remaining steps.
  - Implemented as a `LambdaLR` over global step index.
- **Loss**:
  - `nn.CrossEntropyLoss(label_smoothing=0.1)` – improves robustness.
- **Precision and stability**:
  - Mixed precision via `torch.amp.autocast('cuda', enabled=torch.cuda.is_available())`.
  - `torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())` for safe scaling.
  - Gradient clipping with `torch.nn.utils.clip_grad_norm_(..., max_norm=grad_clip_norm)`.

### Early Stopping

- `EarlyStopping` tracks **validation loss**:
  - If validation loss improves more than `min_delta`, the best loss is updated and the counter resets.
  - If not improved for `patience` consecutive epochs, `early_stopping.should_stop` is set and training exits early.

### Training Loop (`train_model`)

Per epoch:

1. **Training phase**:
   - Model in `train()` mode.
   - For each batch:
     - Read batch dict with keys `"image"` and `"label"`.
     - Apply `BandSelector` to `batch["image"]`.
     - Run forward pass in autocast.
     - Compute cross-entropy loss (scaled by `grad_accumulation_steps`).
     - Backpropagate with gradient scaling.
     - Every `grad_accumulation_steps`:
       - Unscale, clip gradients, optimizer step, scaler update, `optimizer.zero_grad(set_to_none=True)`.
       - Scheduler step.
   - Track **running training loss** and **accuracy**.
2. **Validation phase**:
   - Model in `eval()` mode (`validate` function):
     - No grad, uses the same `BandSelector` and loss criterion.
     - Computes **mean validation loss** and **validation accuracy**.
3. **Logging** (per epoch):
   - `Train: loss (acc%) | Val: loss (acc%) | LR | VRAM | elapsed`.
   - For CUDA, prints allocated and reserved GPU memory.
4. **Checkpointing**:
   - If `val_acc > best_acc`:
     - Saves a checkpoint at `checkpoints/prithvi_soil_best.pth` containing:
       - `model_state_dict`
       - `optimizer_state_dict`
       - `val_acc`, `val_loss`, `epoch`
   - At the end of training (or after early stopping), saves `prithvi_soil_final.pth` (model weights only).

### Training Script Entry Point

At the bottom of `Model/Training.py`:

- Instantiates `Config`.
- Calls `get_dataloaders(batch_size=config.batch_size)`.
- Builds `PrithviSoilClassifier(...)` and moves it to `DEVICE`.
- Optionally compiles the model with `torch.compile` on non‑Windows CUDA setups.
- Prints:
  - Model device.
  - Total vs. trainable parameters and their ratio.
  - GPU memory info (if CUDA).
- Calls `train_model(...)` and prints the **best validation accuracy** summary at the end.

> **Note**: Exact numeric metrics (e.g. final best validation accuracy) are determined at runtime and saved alongside the best checkpoint; they depend on random seed, hardware, and training duration.

---

## Evaluation and Metrics

### Training-Time Metrics

During training, the following metrics are computed per epoch:

- **Training metrics**:
  - `train_loss`: mean cross-entropy over the epoch.
  - `train_acc`: classification accuracy over training batches.
- **Validation metrics**:
  - `val_loss`: mean cross-entropy on the validation set.
  - `val_acc`: classification accuracy on validation set.
- **System metrics**:
  - Current learning rate (from scheduler).
  - Approximate GPU VRAM usage (allocated and reserved).
  - Epoch duration in seconds.

The **best validation accuracy** is recorded in the best checkpoint (`val_acc` field).

### Inference-Time Metrics and Outputs

At inference (via `infer.py` and the API):

- For each image:
  - **Overall class prediction**:
    - Class index \( \hat{y} \) and probability \( p(\hat{y}) \).
  - **Grid-level predictions**:
    - For a \(R \times C\) grid, each cell has:
      - `class_index`, `class_name`, `confidence`, `health_score`.
  - **Class distribution**:
    - For each class:
      - `cell_count`, `percentage` over all cells.
  - **Top classes**:
    - Top 5 classes by cell count, with their percentages.
  - **Health scores**:
    - `health_scores` grid:
      - If the health head is trained:
        - model-level scalar in \([0, 1]\) per cell.
      - Else (fallback path in `infer.py`):
        - NDVI-based proxy when possible.

These metrics are exposed to the frontend via the FastAPI `/analyze` endpoint as part of the `AnalysisResponse` model.

---

## Backend API (FastAPI)

### Application Setup (`API/app.py`)

- Framework: `FastAPI`.
- CORS:
  - `allow_origins=["*"]` (relax this for production).
  - `allow_methods=["*"]`, `allow_headers=["*"]`.
- Model management:
  - Singleton model instance stored in `_model`.
  - Loaded on demand by `get_model()` from `Model/checkpoints/prithvi_soil_best.pth`.
  - Device: `cuda` if available, else `cpu`.

### Pydantic Schemas

- `GridCellPrediction`:
  - `row: int`
  - `col: int`
  - `class_name: str`
  - `class_index: int`
  - `confidence: float`
  - `health_score: float`
- `ClassDistribution`:
  - `class_name: str`
  - `cell_count: int`
  - `percentage: float`
- `AnalysisResponse`:
  - `overall_prediction: str`
  - `overall_confidence: float`
  - `average_health_score: float`
  - `grid_size: List[int]` (e.g. `[32, 32]`).
  - `total_cells: int`
  - `grid_predictions: List[GridCellPrediction]`
  - `class_distribution: List[ClassDistribution]`
  - `top_classes: List[Dict[str, Any]]`
  - `image_info: Dict[str, Any]` (filename, image shape, RGB/multispectral flags).
- `HealthResponse`:
  - `status: str` (e.g. `"ok"` or `"error"`).
  - `model_loaded: bool`
  - `device: str`
  - `classes: List[str]` (the 10 EuroSAT class names).

### Endpoints

- **GET `/`**:
  - Health check, returns `HealthResponse`.
  - Attempts to load the model; if unsuccessful, `model_loaded=False`.
- **GET `/health`**:
  - Similar to `/` but `status="ok"` only if the model loads successfully.
- **POST `/analyze`**:
  - Inputs:
    - `file: UploadFile` – required; `.tif`/`.tiff` (multispectral) or standard RGB formats.
    - `grid_rows: int` – default 32, allowed range `[32, 64]`.
    - `grid_cols: int` – default 32, allowed range `[32, 64]`.
    - `is_rgb: Optional[bool]` – override for auto-detection:
      - If `None`, `.tif`/`.tiff` treated as multispectral; others as RGB.
  - Behavior:
    - Saves upload to a temporary file.
    - Infers `detected_is_rgb` based on extension or explicit override.
    - Calls `analyze_image_grid(...)` from `Model/infer.py`.
    - Computes **overall prediction** by running the model on the full image.
    - Converts raw arrays to JSON with `process_analysis_results(...)`.
    - Enriches with `image_info` metadata.
  - Responses:
    - `200 OK` with `AnalysisResponse`.
    - `404` if the model checkpoint is missing.
    - `500` for other unexpected failures.
- **POST `/analyze/batch`**:
  - Inputs:
    - `files: List[UploadFile]` – list of images.
    - `grid_rows`, `grid_cols`, `is_rgb` – as above.
  - Behavior:
    - Loops over each file, performs the same analysis logic as `/analyze`.
    - For each file, saves individual success/error result.
  - Response:
    - JSON with:
      - `results`: list of `{ filename, success, result | error }`.
      - `total`: number of files.
      - `successful`: count of successful analyses.

### Example Requests and Responses

#### Health Check (Single)

```bash
curl -X GET "http://localhost:8000/health" -H "accept: application/json"
```

Example response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cuda",
  "classes": [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
  ]
}
```

#### Analyze Single Image (Multispectral TIF)

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@Data/eurosat_data/ds/images/remote_sensing/otherDatasets/sentinel_2/tif/AnnualCrop/AnnualCrop_1.tif" \
  -F "grid_rows=32" \
  -F "grid_cols=32"
```

High-level response structure (truncated):

```json
{
  "overall_prediction": "AnnualCrop",
  "overall_confidence": 0.87,
  "average_health_score": 0.74,
  "grid_size": [32, 32],
  "total_cells": 1024,
  "grid_predictions": [
    {
      "row": 0,
      "col": 0,
      "class_name": "AnnualCrop",
      "class_index": 0,
      "confidence": 0.91,
      "health_score": 0.80
    }
    // ...
  ],
  "class_distribution": [
    {
      "class_name": "AnnualCrop",
      "cell_count": 900,
      "percentage": 87.89
    }
    // ...
  ],
  "top_classes": [
    {
      "class_name": "AnnualCrop",
      "cell_count": 900,
      "percentage": 87.89
    }
    // up to 5 entries
  ],
  "image_info": {
    "filename": "AnnualCrop_1.tif",
    "image_shape": [13, 64, 64],
    "is_rgb": false,
    "auto_detected": true
  }
}
```

> **Note**: The numeric values above are illustrative; actual numbers depend on the trained weights.

#### Analyze RGB Image

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@annual_crop_rgb.png" \
  -F "grid_rows=32" \
  -F "grid_cols=32" \
  -F "is_rgb=true"
```

This triggers the RGB-branch preprocessing, reconstructs pseudo‑multispectral bands, and returns the same response schema.

#### Batch Analysis

```bash
curl -X POST "http://localhost:8000/analyze/batch" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "files=@annual_crop_rgb.png" \
  -F "files=@another_image.tif" \
  -F "grid_rows=32" \
  -F "grid_cols=32"
```

Response example (structure):

```json
{
  "results": [
    {
      "filename": "annual_crop_rgb.png",
      "success": true,
      "result": {
        "...": "AnalysisResponse fields"
      }
    },
    {
      "filename": "another_image.tif",
      "success": false,
      "error": "Detailed error message"
    }
  ],
  "total": 2,
  "successful": 1
}
```

---

## Local Testing and Reproducibility

### Running Training

From project root:

```bash
cd Backend/Model
python Training.py
```

Expected behavior:

- Automatically finds `Data/eurosat_data` or `Data/eurosat_data/ds`.
- Initializes Prithvi encoder and heads.
- Logs:
  - GPU/CPU usage and device.
  - Model parameter counts.
  - Per-epoch training/validation loss and accuracy.
  - Best checkpoint saves (`prithvi_soil_best.pth`) and final weights (`prithvi_soil_final.pth`).

### Running Inference Script

```bash
cd Backend/Model
python infer.py --image <path_to_image> --grid 8 8
```

Examples:

- Multispectral:

```bash
python infer.py \
  --image ../../Data/eurosat_data/ds/images/remote_sensing/otherDatasets/sentinel_2/tif/AnnualCrop/AnnualCrop_1.tif \
  --grid 8 8
```

- RGB:

```bash
python infer.py --image ../../annual_crop_rgb.png --rgb --grid 8 8
```

This generates a visualization PNG `analysis_<image_stem>.png` and prints class predictions and distribution.

### Running the API

```bash
cd Backend/API
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Then:

- Open the interactive docs at `http://localhost:8000/docs`.
- Use `/health` and `/analyze` endpoints from the Swagger UI.

---

## Known Limitations and Considerations

- **Checkpoint management**:
  - The backend expects `Backend/Model/checkpoints/prithvi_soil_best.pth` to exist.
  - If missing, API requests to `/analyze` will return `404` indicating model file not found.
- **Training metrics tracking**:
  - Metrics are currently logged to stdout and best values are stored inside the checkpoint.
  - For richer analysis (confusion matrices, per-class accuracy), extend `Training.py` to log to CSV, TensorBoard, or another tracking tool.
- **Health score behavior**:
  - If the health head is not fully trained or partially missing from the checkpoint, inference gracefully falls back to an NDVI-based proxy for multispectral inputs.
- **RGB reconstruction**:
  - The RGB → pseudo‑13‑band reconstruction is heuristically designed to approximately invert the min‑max normalization and match training statistics.
  - For highest fidelity, prefer multispectral `.tif` inputs when available.

This documentation should be kept in sync with changes to `Training.py`, `infer.py`, and `app.py` as the backend evolves (e.g. new metrics, new endpoints, or new datasets).

