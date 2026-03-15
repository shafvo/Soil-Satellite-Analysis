FROM python:3.10-slim

# System dependencies required by rasterio/GDAL and PyTorch
RUN apt-get update && apt-get install -y \
    gdal-bin \
    libgdal-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (maximises layer cache)
COPY Backend/API/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model architecture + config (small, code-only)
COPY Backend/prithvi_model/prithvi_mae.py ./prithvi_model/
COPY Backend/prithvi_model/config.json    ./prithvi_model/

# Copy application source
COPY Backend/API/        ./API/
COPY Backend/Model/infer.py ./Model/

# Model weights (Prithvi_EO_V1_100M.pt + prithvi_soil_best.pth) are NOT baked
# into the image. Mount them via Docker volumes at runtime (see docker-compose.yml).

EXPOSE 8000

CMD ["uvicorn", "API.app:app", "--host", "0.0.0.0", "--port", "8000"]
