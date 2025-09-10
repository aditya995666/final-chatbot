import os
import re
import time
import threading
from io import BytesIO
# test
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer, util
from flask import Flask, request, jsonify

# Optional deps (used only if configured)
try:
    from google.cloud import storage
except Exception:
    storage = None

try:
    import requests
except Exception:
    requests = None

# ------------------ Config via env ------------------
GCS_BUCKET = os.getenv("GCS_BUCKET", "")          # e.g. vvsamajapp.firebasestorage.app
GCS_BLOB   = os.getenv("GCS_BLOB", "")            # e.g. aitools/chatbot_dataset.xlsx
DATA_URL   = os.getenv("DATA_URL", "")            # public download URL (alt=media&token=...)
LOCAL_PATH = os.getenv("LOCAL_PATH", "chatbot_dataset.xlsx")  # local fallback

MODEL_NAME = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")
THRESHOLD  = float(os.getenv("INTENT_THRESHOLD", "0.65"))
RELOAD_SECONDS = int(os.getenv("RELOAD_SECONDS", "0"))        # 0 = no periodic reload
# ---------------------------------------------------

app = Flask(__name__)
from flask import Flask, request, jsonify
from flask_cors import CORS   # <-- add this import

app = Flask(__name__)

# ✅ Enable CORS for your frontend domain
# ✅ Enable CORS (works for browser + Postman)
CORS(
    app,
    resources={r"/*": {"origins": "*"}},   # allow all origins
    methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"]
)
# NLTK stopwords
def ensure_stopwords():
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
ensure_stopwords()
STOP_WORDS = set(stopwords.words("english"))

# Globals
_model = None
_df = None
_query_embeddings = None
_intent_list = None
_responses = None
_lock = threading.Lock()
_last_loaded = 0


def clean_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(w for w in text.split() if w not in STOP_WORDS)


def _load_model():
    global _model
    if _model is None:
        print(f"Loading embedding model: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
        print("Model loaded.")


def _read_excel_from_gcs(bucket_name: str, blob_name: str) -> pd.DataFrame:
    if storage is None:
        raise RuntimeError("google-cloud-storage not installed; can't read from GCS.")
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    data = blob.download_as_bytes()
    return pd.read_excel(BytesIO(data), engine="openpyxl")


def _read_excel_from_url(url: str) -> pd.DataFrame:
    if requests is None:
        raise RuntimeError("requests not installed; can't read from URL.")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    return pd.read_excel(BytesIO(resp.content), engine="openpyxl")


def _read_excel_local(path: str) -> pd.DataFrame:
    return pd.read_excel(path, engine="openpyxl")


def _load_dataset() -> pd.DataFrame:
    """Priority: DATA_URL > GCS_BUCKET/GCS_BLOB > LOCAL_PATH"""
    if DATA_URL:
        print(f"Loading dataset from URL: {DATA_URL}")
        df = _read_excel_from_url(DATA_URL)
    elif GCS_BUCKET and GCS_BLOB:
        print(f"Loading dataset from GCS: gs://{GCS_BUCKET}/{GCS_BLOB}")
        df = _read_excel_from_gcs(GCS_BUCKET, GCS_BLOB)
    else:
        print(f"Loading dataset from local file: {LOCAL_PATH}")
        if not os.path.exists(LOCAL_PATH):
            raise FileNotFoundError(
                f"{LOCAL_PATH} not found. Set DATA_URL or GCS_BUCKET/GCS_BLOB env vars."
            )
        df = _read_excel_local(LOCAL_PATH)

    required = {"Intent", "Query", "Response"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df[~df["Intent"].astype(str).str.startswith("Generated_Intent", na=False)]
    df["Intent"] = df["Intent"].astype(str).replace(
        {r"^Greeting\d*$": "Greeting", r"^Welcome\d*$": "Welcome"}, regex=True
    )
    df["CleanedQuery"] = df["Query"].astype(str).apply(clean_text)
    return df


def _build_index(df: pd.DataFrame):
    global _query_embeddings, _intent_list, _responses
    print("Building embedding index...")
    query_list = df["CleanedQuery"].tolist()
    _intent_list = df["Intent"].tolist()
    _responses = df.groupby("Intent")["Response"].first().to_dict()
    _query_embeddings = _model.encode(query_list, convert_to_tensor=True)
    print(f"Indexed {len(query_list)} queries.")


def load_or_reload(force=False):
    global _df, _last_loaded
    with _lock:
        now = time.time()
        if not force and RELOAD_SECONDS and (now - _last_loaded) < RELOAD_SECONDS:
            return
        _load_model()
        _df = _load_dataset()
        _build_index(_df)
        _last_loaded = now


# Load once on startup
load_or_reload(force=True)


@app.get("/")
def root():
    return "Chatbot API up!", 200


@app.get("/healthz")
def healthz():
    return "ok", 200


@app.post("/reload")
def reload_endpoint():
    load_or_reload(force=True)
    return jsonify({"reloaded": True, "rows": int(len(_df))})


@app.post("/get_answer")
def get_answer():
    data = request.get_json(silent=True) or {}
    user_query = str(data.get("query", "")).strip()
    if not user_query:
        return jsonify({"intent": None, "answer": "Please enter a question."})

    if RELOAD_SECONDS:
        load_or_reload(force=False)

    cleaned = clean_text(user_query)
    user_emb = _model.encode(cleaned, convert_to_tensor=True)
    scores = util.cos_sim(user_emb, _query_embeddings)[0]

    best_idx = scores.argmax().item()
    best_score = scores[best_idx].item()
    intent = _intent_list[best_idx]

    if best_score < THRESHOLD:
        intent = "Unknown"
        answer = "Please ask me a correct question."
    else:
        answer = _responses.get(intent, "Please ask me a correct question.")

    return jsonify({"intent": intent, "score": round(float(best_score), 4), "answer": answer})


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
