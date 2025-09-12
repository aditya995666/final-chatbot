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
