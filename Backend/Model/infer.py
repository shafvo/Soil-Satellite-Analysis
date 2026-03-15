"""
Inference script for Prithvi Soil/Crop Classifier
Supports both multi-spectral (13-band) and RGB images
"""
import torch
import torch.nn as nn
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from PIL import Image
import os
import sys
import json
from pathlib import Path

try:
    from scipy.ndimage import zoom
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    import warnings
    warnings.warn("scipy not available, using torch interpolation for grid cells")

# ==========================================
# 1. SETUP & MODEL LOADING
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Update paths to work from Backend directory
MODEL_DIR = Path(__file__).parent
CHECKPOINT_PATH = MODEL_DIR / "checkpoints" / "prithvi_soil_best.pth"
CLASSES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

class PrithviSoilClassifier(nn.Module):
    """
    Prithvi-100M Fine-Tuned for Geospatial Crop/Soil Analysis
    Matches the architecture from Training.py
    """
    def __init__(self, num_classes=10):
        super().__init__()
        
        # Find prithvi_model directory (from Backend directory)
        script_dir = Path(__file__).parent.parent  # Backend directory
        possible_paths = [
            script_dir / "prithvi_model",  # Backend/prithvi_model
            MODEL_DIR.parent / "prithvi_model",  # Alternative path
            Path("prithvi_model"),
            Path("../prithvi_model"),
        ]
        
        prithvi_model_dir = None
        for path in possible_paths:
            if path.exists() and (path / "Prithvi_EO_V1_100M.pt").exists():
                prithvi_model_dir = path
                break
        
        if prithvi_model_dir is None:
            raise FileNotFoundError("Could not find prithvi_model directory")
        
        # Add to path and import
        if str(prithvi_model_dir) not in sys.path:
            sys.path.insert(0, str(prithvi_model_dir))
        
        from prithvi_mae import PrithviMAE
        
        # Load config
        config_path = prithvi_model_dir / "config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        pretrained_cfg = config['pretrained_cfg']
        
        # Create encoder
        prithvi_model = PrithviMAE(
            img_size=pretrained_cfg['img_size'],
            patch_size=pretrained_cfg['patch_size'],
            num_frames=pretrained_cfg['num_frames'],
            in_chans=pretrained_cfg['in_chans'],
            embed_dim=pretrained_cfg['embed_dim'],
            depth=pretrained_cfg['depth'],
            num_heads=pretrained_cfg['num_heads'],
            decoder_embed_dim=pretrained_cfg['decoder_embed_dim'],
            decoder_depth=pretrained_cfg['decoder_depth'],
            decoder_num_heads=pretrained_cfg['decoder_num_heads'],
            mlp_ratio=pretrained_cfg['mlp_ratio'],
            encoder_only=True
        )
        
        # Load encoder weights
        checkpoint_path = prithvi_model_dir / "Prithvi_EO_V1_100M.pt"
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
        else:
            state_dict = checkpoint
        
        encoder_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('encoder.'):
                encoder_state_dict[k.replace('encoder.', '')] = v
            elif not k.startswith('decoder.'):
                encoder_state_dict[k] = v
        
        prithvi_model.encoder.load_state_dict(encoder_state_dict, strict=False)
        self.backbone = prithvi_model.encoder
        
        # Classification head (matches Training.py)
        self.head = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        # Crop health regression head (predicts health score 0-1)
        self.health_head = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()  # Output between 0 and 1
        )
    
    def forward(self, x, return_health=False):
        if len(x.shape) == 4:  # [B, C, H, W]
            x = x.unsqueeze(2)  # Add temporal dimension
        
        features_list = self.backbone.forward_features(x)
        final_features = features_list[-1]
        cls_features = final_features[:, 0, :]
        
        classification = self.head(cls_features)
        if return_health:
            health = self.health_head(cls_features)
            return classification, health
        return classification
    
    def get_features(self, x):
        """Extract features for health prediction"""
        if len(x.shape) == 4:  # [B, C, H, W]
            x = x.unsqueeze(2)  # Add temporal dimension
        
        features_list = self.backbone.forward_features(x)
        final_features = features_list[-1]
        cls_features = final_features[:, 0, :]
        return cls_features

class BandSelector:
    """Select and normalize bands for Prithvi model (matches Training.py)"""
    BAND_INDICES = [1, 2, 3, 8, 11, 12]  # Blue, Green, Red, Narrow-NIR(B8A), SWIR1, SWIR2
    
    # Normalization stats (from Training.py)
    MEAN = torch.tensor([1370., 1370., 1370., 2630., 2630., 2630.])
    STD = torch.tensor([700., 700., 700., 1100., 1100., 1100.])
    
    @classmethod
    def __call__(cls, batch):
        """Extract and normalize bands"""
        x = batch[:, cls.BAND_INDICES, :, :]
        mean = cls.MEAN.view(1, 6, 1, 1).to(x.device)
        std = cls.STD.view(1, 6, 1, 1).to(x.device)
        return (x - mean) / std

def load_trained_model(checkpoint_path=None):
    """Load the trained model"""
    if checkpoint_path is None:
        checkpoint_path = CHECKPOINT_PATH
    
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    model = PrithviSoilClassifier(num_classes=len(CLASSES)).to(DEVICE)
    
    # Load checkpoint (handle both state_dict and full checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        # Load with strict=False to allow missing health_head weights (if not trained yet)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print(f"[OK] Loaded model from {checkpoint_path}")
        if 'val_acc' in checkpoint:
            print(f"   Validation Accuracy: {checkpoint['val_acc']:.2f}%")
    else:
        # Try loading with strict=False for health_head compatibility
        try:
            model.load_state_dict(checkpoint, strict=False)
        except:
            # If that fails, try loading only classification head
            state_dict = {k: v for k, v in checkpoint.items() if not k.startswith('health_head')}
            model.load_state_dict(state_dict, strict=False)
        print(f"[OK] Loaded model from {checkpoint_path}")
    
    # Initialize health_head if not loaded (use random init)
    # Health head will use NDVI as proxy during inference if not trained
    model.eval()
    return model

# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

def load_multispectral_image(image_path):
    """Load 13-band Sentinel-2 image"""
    # Resolve path (handle relative paths)
    image_path = Path(image_path)
    if not image_path.is_absolute():
        # If relative, try from script directory or current directory
        script_dir = Path(__file__).parent.parent
        possible_paths = [
            image_path,  # Try as-is first
            script_dir / image_path,  # From project root
            Path.cwd() / image_path,  # From current working directory
        ]
        for path in possible_paths:
            if path.exists():
                image_path = path
                break
        else:
            raise FileNotFoundError(f"Image not found. Tried: {possible_paths}")
    
    with rasterio.open(str(image_path)) as src:
        img = src.read()  # [13, H, W]
    return img

def load_rgb_image(image_path):
    """Load RGB image and convert to 13-band format matching Sentinel-2 structure.
    
    Uses empirical spectral relationships between Sentinel-2 bands to reconstruct
    pseudo-multispectral data from RGB. This is inherently approximate but uses
    well-established remote sensing relationships:
    
    - Visible bands (B2, B3, B4) map directly from Blue, Green, Red
    - NIR (B8A) is estimated from vegetation indices and green/red ratio
    - SWIR bands (B11, B12) are estimated from brightness and vegetation characteristics
    
    BandSelector uses indices [1, 2, 3, 8, 11, 12] = [B2, B3, B4, B8A, B11, B12]
    with MEAN = [1370, 1370, 1370, 2630, 2630, 2630]
    and STD = [700, 700, 700, 1100, 1100, 1100]
    """
    # Resolve path (handle relative paths)
    image_path = Path(image_path)
    if not image_path.is_absolute():
        script_dir = Path(__file__).parent.parent
        possible_paths = [
            image_path,
            script_dir / image_path,
            Path.cwd() / image_path,
        ]
        for path in possible_paths:
            if path.exists():
                image_path = path
                break
        else:
            raise FileNotFoundError(f"Image not found. Tried: {possible_paths}")
    
    # Load RGB image
    img = np.array(Image.open(str(image_path)))
    
    # Handle different formats
    if len(img.shape) == 2:  # Grayscale
        img = np.stack([img, img, img], axis=-1)
    
    if len(img.shape) == 3 and img.shape[2] == 4:  # RGBA
        img = img[:, :, :3]
    
    # Convert to [H, W, 3] if needed
    if len(img.shape) == 3 and img.shape[0] == 3:  # [3, H, W]
        img = np.transpose(img, (1, 2, 0))
    
    # Get original dimensions
    H, W = img.shape[:2]
    
    # Resize to 64x64 to match training data size
    TARGET_SIZE = 64  # EuroSAT training size
    if H != TARGET_SIZE or W != TARGET_SIZE:
        from PIL import Image as PILImage
        img_pil = PILImage.fromarray(img.astype(np.uint8))
        img_pil = img_pil.resize((TARGET_SIZE, TARGET_SIZE), PILImage.Resampling.LANCZOS)
        img = np.array(img_pil)
        H, W = TARGET_SIZE, TARGET_SIZE
    
    # Convert RGB to float [0, 255]
    img_float = img.astype(np.float32)
    
    # === EMPIRICAL SPECTRAL RECONSTRUCTION ===
    # Scale RGB from [0, 255] to approximate Sentinel-2 visible band reflectance values
    # Typical Sentinel-2 visible reflectance range: 200-4000
    # We use a well-calibrated scaling based on EuroSAT statistics
    
    r = img_float[:, :, 0]  # Red channel
    g = img_float[:, :, 1]  # Green channel
    b = img_float[:, :, 2]  # Blue channel
    
    # Scale RGB to Sentinel-2 reflectance range
    # EuroSAT visible bands typically range 0-4000, median ~1000-1500
    scale = 4000.0 / 255.0  # ~15.7
    
    # Map to Sentinel-2 bands (bands are ordered as 0-indexed):
    # B2 (Blue, idx 1), B3 (Green, idx 2), B4 (Red, idx 3)
    restored_b2 = b * scale  # Blue
    restored_b3 = g * scale  # Green  
    restored_b4 = r * scale  # Red
    
    # === NIR ESTIMATION (B8A, idx 8) ===
    # Key remote sensing principle: vegetation has HIGH NIR reflectance
    # NIR/Red ratio for vegetation ~ 2-6x, for bare soil ~ 1-1.5x
    # Use Green-Red ratio as vegetation indicator
    intensity = (r + g + b) / 3.0  # Mean brightness [0-255]
    
    # Vegetation index from RGB (excess green: 2G - R - B)
    excess_green = np.clip((2.0 * g - r - b) / (r + g + b + 1e-8), -1, 1)
    
    # For vegetated pixels (high green ratio), NIR is much higher than visible
    # For non-vegetated pixels, NIR is similar to visible
    nir_veg_factor = 1.0 + np.clip(excess_green * 3.0, 0, 4.0)  # 1x to 5x for vegetation
    nir_base = intensity * scale  # Same scale as visible
    restored_b8a = nir_base * nir_veg_factor
    # Clamp to realistic Sentinel-2 B8A range
    restored_b8a = np.clip(restored_b8a, 100, 8000)
    
    # === SWIR ESTIMATION (B11, B12, idx 11, 12) ===
    # SWIR bands are sensitive to moisture content
    # Dry/bare soil: SWIR ~ similar to NIR
    # Wet vegetation: SWIR < NIR (water absorption)
    # Use brightness as proxy, reduce for vegetated areas
    swir_moisture_factor = 1.0 - np.clip(excess_green * 0.5, 0, 0.5)  # Reduce for vegetation
    restored_b11 = intensity * scale * swir_moisture_factor * 1.3  # SWIR1 slightly higher than visible
    restored_b12 = intensity * scale * swir_moisture_factor * 1.1  # SWIR2 slightly lower than SWIR1
    
    # Clamp to realistic ranges
    restored_b11 = np.clip(restored_b11, 50, 6000)
    restored_b12 = np.clip(restored_b12, 50, 5000)
    
    # Create 13-band image
    img_13band = np.zeros((13, H, W), dtype=np.float32)
    
    # Fill bands used by BandSelector: indices [1, 2, 3, 8, 11, 12]
    img_13band[1] = restored_b2    # B2 (Blue)
    img_13band[2] = restored_b3    # B3 (Green)
    img_13band[3] = restored_b4    # B4 (Red)
    img_13band[8] = restored_b8a   # B8A (Narrow NIR)
    img_13band[11] = restored_b11  # B11 (SWIR1)
    img_13band[12] = restored_b12  # B12 (SWIR2)
    
    # Fill unused bands (approximate, not critical for inference)
    img_13band[0] = restored_b2 * 0.85   # B1 (Coastal aerosol, similar to blue)
    img_13band[4] = (restored_b3 + restored_b4) * 0.5  # B5 (Red Edge 1)
    img_13band[5] = restored_b4 * 0.9 + restored_b8a * 0.1  # B6 (Red Edge 2)
    img_13band[6] = restored_b4 * 0.5 + restored_b8a * 0.5  # B7 (Red Edge 3)
    img_13band[7] = restored_b8a * 0.95  # B8 (NIR, slightly less than B8A)
    img_13band[9] = restored_b8a * 0.5   # B9 (Water Vapour)
    img_13band[10] = restored_b11 * 0.3  # B10 (Cirrus)
    
    print(f"[OK] RGB reconstructed to 13-band (empirical spectral model)")
    print(f"   Visible range: B2[{restored_b2.min():.0f}-{restored_b2.max():.0f}], "
          f"B3[{restored_b3.min():.0f}-{restored_b3.max():.0f}], "
          f"B4[{restored_b4.min():.0f}-{restored_b4.max():.0f}]")
    print(f"   NIR B8A[{restored_b8a.min():.0f}-{restored_b8a.max():.0f}], "
          f"SWIR B11[{restored_b11.min():.0f}-{restored_b11.max():.0f}], "
          f"B12[{restored_b12.min():.0f}-{restored_b12.max():.0f}]")
    
    return img_13band

def preprocess_image(img_13band, band_selector):
    """Preprocess image for model input"""
    # Select and normalize bands
    img_tensor = torch.from_numpy(img_13band).float().unsqueeze(0)  # [1, 13, H, W]
    img_6band = band_selector(img_tensor).to(DEVICE)
    return img_6band

# ==========================================
# 3. GRID ANALYSIS
# ==========================================

def analyze_image_grid(image_path, model, grid_size=(4, 4), is_rgb=False):
    """
    Analyze image by dividing into grid and predicting each cell.
    Uses GPU batching for significantly faster inference.
    """
    # Ensure model is in eval mode (critical for correct inference)
    model.eval()
    
    # Load image
    if is_rgb:
        img_13band = load_rgb_image(image_path)
    else:
        img_13band = load_multispectral_image(image_path)
    
    H, W = img_13band.shape[1], img_13band.shape[2]
    cell_h, cell_w = H // grid_size[0], W // grid_size[1]
    
    band_selector = BandSelector()
    
    # === Collect all cells first, then batch predict on GPU ===
    total_cells = grid_size[0] * grid_size[1]
    cells_list = []
    
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            y_start, y_end = i * cell_h, (i + 1) * cell_h
            x_start, x_end = j * cell_w, (j + 1) * cell_w
            cell = img_13band[:, y_start:y_end, x_start:x_end]
            
            # Resize cell to 64x64 if needed
            if cell.shape[1] != 64 or cell.shape[2] != 64:
                if HAS_SCIPY:
                    zoom_factors = (1.0, 64.0 / cell.shape[1], 64.0 / cell.shape[2])
                    cell = zoom(cell, zoom_factors, order=1)
                else:
                    cell_tensor = torch.from_numpy(cell).float().unsqueeze(0)
                    cell_tensor = torch.nn.functional.interpolate(
                        cell_tensor, size=(64, 64), mode='bilinear', align_corners=False
                    )
                    cell = cell_tensor.squeeze(0).numpy()
            
            cells_list.append(cell)
    
    # Batch inference for speed
    BATCH_SIZE = 64  # Process 64 cells at a time on GPU
    all_preds = []
    all_confs = []
    all_health = []
    
    # Progress bar for larger grids
    use_progress = total_cells > 16
    if use_progress:
        from tqdm import tqdm
        pbar = tqdm(total=total_cells, desc="Analyzing grid cells", leave=False)
    
    for batch_start in range(0, total_cells, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total_cells)
        batch_cells = cells_list[batch_start:batch_end]
        
        # Stack into batch tensor [B, 13, 64, 64]
        batch_np = np.stack(batch_cells, axis=0)
        batch_tensor = torch.from_numpy(batch_np).float().unsqueeze(0)  # Need [1, 13, H, W] per cell
        
        # Process each cell through band selector and stack
        processed = []
        for cell_np in batch_cells:
            cell_tensor = torch.from_numpy(cell_np).float().unsqueeze(0)  # [1, 13, 64, 64]
            cell_6band = band_selector(cell_tensor)  # [1, 6, 64, 64]
            processed.append(cell_6band)
        
        batch_input = torch.cat(processed, dim=0).to(DEVICE)  # [B, 6, 64, 64]
        
        with torch.no_grad():
            output = model(batch_input, return_health=True)
            if isinstance(output, tuple):
                classification_output, health_output = output
                batch_health = health_output[:, 0].cpu().numpy()
            else:
                classification_output = output
                batch_health = np.full(len(batch_cells), 0.5)
            
            probs = torch.softmax(classification_output, dim=1)
            pred_indices = torch.argmax(probs, dim=1).cpu().numpy()
            batch_confidences = probs[torch.arange(len(batch_cells)), pred_indices].cpu().numpy()
        
        all_preds.extend(pred_indices.tolist())
        all_confs.extend(batch_confidences.tolist())
        all_health.extend(batch_health.tolist())
        
        if use_progress:
            pbar.update(batch_end - batch_start)
    
    if use_progress:
        pbar.close()
    
    # Reshape to grid
    predictions = np.array(all_preds).reshape(grid_size)
    confidences = np.array(all_confs).reshape(grid_size)
    health_scores = np.array(all_health).reshape(grid_size)
    
    # If health scores look untrained (very low variance), fall back to NDVI proxy
    health_std = health_scores.std()
    if health_std < 0.02:  # Nearly constant = untrained health head
        print("[INFO] Health head appears untrained (std=%.4f), using NDVI proxy" % health_std)
        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                y_start, y_end = i * cell_h, (i + 1) * cell_h
                x_start, x_end = j * cell_w, (j + 1) * cell_w
                cell = img_13band[:, y_start:y_end, x_start:x_end]
                
                red = cell[3, :, :].astype(float)
                nir = cell[8, :, :].astype(float)  # Use B8A (index 8) not B8 (index 7)
                ndvi = (nir - red) / (nir + red + 1e-10)
                health_scores[i, j] = float(np.clip((ndvi.mean() + 1) / 2, 0, 1))
    
    return predictions, confidences, img_13band, health_scores

# ==========================================
# 4. VISUALIZATION
# ==========================================

def visualize_analysis(image_path, model, is_rgb=False, grid_size=(4, 4)):
    """Complete analysis with visualization"""
    print(f"\n🔍 Analyzing: {image_path}")
    print(f"   Grid size: {grid_size[0]}x{grid_size[1]}")
    
    # Ensure model is in eval mode
    model.eval()
    
    # Get grid predictions
    predictions, confidences, img_13band, health_scores = analyze_image_grid(image_path, model, grid_size, is_rgb)
    
    # Overall prediction
    overall_tensor = preprocess_image(img_13band, BandSelector())
    with torch.no_grad():
        overall_output = model(overall_tensor, return_health=False)
        overall_probs = torch.softmax(overall_output, dim=1)
        overall_pred = torch.argmax(overall_probs).item()
        overall_conf = overall_probs[0][overall_pred].item()
    
    # Create visualization
    fig = plt.figure(figsize=(16, 8))
    
    # Original RGB view
    ax1 = plt.subplot(2, 3, 1)
    if is_rgb:
        rgb = img_13band[[2, 1, 0], :, :]  # B, G, R -> R, G, B
    else:
        rgb = np.stack([img_13band[3], img_13band[2], img_13band[1]], axis=0)  # R, G, B
    rgb = np.transpose(rgb, (1, 2, 0))
    rgb_norm = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-10)
    ax1.imshow(rgb_norm)
    ax1.set_title(f"Original Image\nOverall: {CLASSES[overall_pred]} ({overall_conf:.1%})", fontsize=11)
    ax1.axis('off')
    
    # Grid prediction map
    ax2 = plt.subplot(2, 3, 2)
    pred_map = np.zeros((*grid_size, 3))
    colors = plt.cm.tab10(np.linspace(0, 1, len(CLASSES)))
    
    # Debug: Print predictions to verify (only for smaller grids to avoid clutter)
    if grid_size[0] * grid_size[1] <= 64:  # Only print for grids up to 8x8
        print(f"\n   Grid Predictions:")
        for i in range(min(grid_size[0], 8)):  # Limit to first 8 rows
            row_str = " ".join([f"{CLASSES[predictions[i, j]]:4s}" for j in range(min(grid_size[1], 8))])
            print(f"   Row {i}: {row_str}")
        if grid_size[0] > 8 or grid_size[1] > 8:
            print(f"   ... (showing first 8x8, total grid: {grid_size[0]}x{grid_size[1]})")
    
    # Create color map - ensure correct mapping
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            class_idx = int(predictions[i, j])
            pred_map[i, j] = colors[class_idx][:3]
    
    # Upsample to image size for visualization
    pred_map_upsampled = np.repeat(np.repeat(pred_map, img_13band.shape[1]//grid_size[0], axis=0), 
                                   img_13band.shape[2]//grid_size[1], axis=1)
    ax2.imshow(pred_map_upsampled)
    ax2.set_title("Grid Classification Map", fontsize=11)
    ax2.axis('off')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[i][:3], label=CLASSES[i]) 
                       for i in np.unique(predictions)]
    ax2.legend(handles=legend_elements, loc='upper left', fontsize=7, ncol=2)
    
    # Confidence heatmap
    ax3 = plt.subplot(2, 3, 3)
    conf_map_upsampled = np.repeat(np.repeat(confidences, img_13band.shape[1]//grid_size[0], axis=0),
                                   img_13band.shape[2]//grid_size[1], axis=1)
    im = ax3.imshow(conf_map_upsampled, cmap='viridis', vmin=0, vmax=1)
    ax3.set_title("Confidence Heatmap", fontsize=11)
    ax3.axis('off')
    plt.colorbar(im, ax=ax3, fraction=0.046)
    
    # Crop Health Map (predicted health scores)
    ax4 = plt.subplot(2, 3, 4)
    if health_scores is not None:
        # Upsample health scores to image size
        health_map_upsampled = np.repeat(
            np.repeat(health_scores, img_13band.shape[1]//grid_size[0], axis=0),
            img_13band.shape[2]//grid_size[1], axis=1
        )
        im2 = ax4.imshow(health_map_upsampled, cmap='RdYlGn', vmin=0, vmax=1)
        ax4.set_title("Crop Health (Predicted)", fontsize=11)
        ax4.axis('off')
        plt.colorbar(im2, ax=ax4, fraction=0.046, label='Health Score')
    elif not is_rgb:
        # Fallback to NDVI if health scores not available
        red = img_13band[3, :, :].astype(float)
        nir = img_13band[7, :, :].astype(float)
        ndvi = (nir - red) / (nir + red + 1e-10)
        im2 = ax4.imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
        ax4.set_title("Vegetation Health (NDVI)", fontsize=11)
        ax4.axis('off')
        plt.colorbar(im2, ax=ax4, fraction=0.046)
    
    # NDVI comparison (if multispectral)
    if not is_rgb:
        # Add NDVI as a 7th subplot or replace one
        # For now, we'll keep it in the same position but add a note
        pass
    
    # Class distribution
    ax5 = plt.subplot(2, 3, 5)
    unique, counts = np.unique(predictions, return_counts=True)
    class_counts = {CLASSES[i]: counts[unique == i][0] if i in unique else 0 for i in range(len(CLASSES))}
    bars = ax5.barh(list(class_counts.keys()), list(class_counts.values()))
    ax5.set_xlabel("Grid Cells")
    ax5.set_title("Class Distribution in Grid", fontsize=11)
    plt.setp(ax5.get_yticklabels(), fontsize=8)
    
    # Top predictions table with health summary
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    top_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    table_data = [["Class", "Cells", "%"]]
    total_cells = grid_size[0] * grid_size[1]
    for cls, count in top_classes:
        if count > 0:
            table_data.append([cls, str(count), f"{100*count/total_cells:.1f}%"])
    
    # Add average health score if available
    if health_scores is not None:
        avg_health = health_scores.mean()
        table_data.append(["", "", ""])  # Empty row
        table_data.append(["Avg Health", f"{avg_health:.3f}", ""])
    
    table = ax6.table(cellText=table_data[1:], colLabels=table_data[0], 
                      cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    ax6.set_title("Top 5 Classes" + (" + Health" if health_scores is not None else ""), fontsize=11)
    
    plt.suptitle(f"Geospatial Analysis: {Path(image_path).name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = f"analysis_{Path(image_path).stem}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[OK] Saved analysis to: {output_path}")
    plt.show()
    
    return predictions, confidences

# ==========================================
# 5. MAIN
# ==========================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prithvi Soil/Crop Classifier Inference")
    parser.add_argument("--image", type=str, help="Path to image (TIF or RGB)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--grid", type=int, nargs=2, default=[8, 8], help="Grid size (rows cols). Higher = finer detail (e.g., 8x8, 16x16)")
    parser.add_argument("--rgb", action="store_true", help="Input is RGB image (not multispectral)")
    args = parser.parse_args()
    
    # Load model
    model = load_trained_model(args.checkpoint)
    
    # Default: test on first dataset image
    if args.image is None:
        # Try multiple possible paths (project root is 2 levels up from Backend/Model/infer.py)
        project_root = Path(__file__).parent.parent.parent  # Go to project root
        possible_paths = [
            project_root / "Data" / "eurosat_data" / "ds" / "images" / "remote_sensing" / "otherDatasets" / "sentinel_2" / "tif" / "AnnualCrop" / "AnnualCrop_1.tif",
            Path(__file__).parent.parent / "Data" / "eurosat_data" / "ds" / "images" / "remote_sensing" / "otherDatasets" / "sentinel_2" / "tif" / "AnnualCrop" / "AnnualCrop_1.tif",
        ]
        
        test_file = None
        for path in possible_paths:
            if path.exists():
                test_file = path
                break
        
        if test_file and test_file.exists():
            print(f"[INFO] Using default test image: {test_file}")
            visualize_analysis(str(test_file.absolute()), model, is_rgb=False, grid_size=tuple(args.grid))
        else:
            print(f"[ERROR] No image provided and default test image not found.")
            print(f"   Tried paths:")
            for path in possible_paths:
                print(f"     - {path}")
            print("\nUsage: python infer.py --image <path> [--rgb] [--grid 4 4]")
    else:
        visualize_analysis(args.image, model, is_rgb=args.rgb, grid_size=tuple(args.grid))
