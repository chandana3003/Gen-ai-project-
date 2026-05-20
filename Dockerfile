# Use the slim Python image for minimal footprint
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Set critical environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_CACHE=/app/cache \
    HF_HOME=/app/cache \
    TORCH_HOME=/app/cache

# Install system dependencies (e.g., GCC if FAISS needs compiling)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Upgrade pip and install dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Ensure the cache directory exists and has proper permissions
RUN mkdir -p /app/cache && chmod 777 /app/cache

# Expose backend port
EXPOSE 8000

# Perform healthcheck verifying the models have loaded and API is active
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Start the optimized uvicorn runner (NO RELOAD for production)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
