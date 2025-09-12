FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# native lib for numpy/torch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# copy requirements only
COPY requirements.txt .  

# install dependencies (CPU torch wheel)
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# copy app files only (CSV fetched from Firebase URL in code)
COPY . .

# pre-cache model + stopwords
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2'); import nltk; nltk.download('stopwords'); print('Cache ready')"

EXPOSE 8080
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "300", "-b", ":8080", "app:app"]
FROM python:3.11-slim

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FIREBASE_URL="https://firebasestorage.googleapis.com/v0/b/vvsamajapp.firebasestorage.app/o/aitools%2FChatbot_dataset.csv?alt=media&token=348a65c7-3ced-4347-8aeb-d4fdc8ec0ec4"

WORKDIR /app

# Install native libs for numpy/torch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy app files (Flask + Python code)
COPY . .

# Pre-download model + NLTK stopwords to speed up container start
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2'); import nltk; nltk.download('stopwords'); print('Cache ready')"

EXPOSE 8080

# Use Cloud Run PORT environment variable
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "300", "-b", "0.0.0.0:$PORT", "app:app"]
