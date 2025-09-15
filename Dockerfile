# Base image
FROM python:3.11-slim

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FIREBASE_URL="https://firebasestorage.googleapis.com/v0/b/vvsamajapp.firebasestorage.app/o/aitools%2FChatbot_dataset.csv?alt=media&token=348a65c7-3ced-4347-8aeb-d4fdc8ec0ec4"

# Set working directory
WORKDIR /app

# Install native libraries for numpy/torch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Pre-download SentenceTransformer model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Pre-download Firebase CSV
RUN curl -o chatbot_dataset.csv "$FIREBASE_URL"

# Copy app files
COPY . .

# Pre-download NLTK stopwords
RUN python -c "import nltk; nltk.download('stopwords')"

# Expose Cloud Run port
EXPOSE 8080

# Start the app using shell form so $PORT is expanded
CMD gunicorn --workers 1 --threads 4 --timeout 300 -b 0.0.0.0:$PORT app:app
