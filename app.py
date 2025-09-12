import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer, util
from flask import Flask, request, jsonify
from flask_cors import CORS   

##
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = (text or "").lower()
    text = re.sub(r'[^\w\s]', '', text)     # Remove punctuation
    text = re.sub(r'\d+', '', text)          # Remove digits
    text = re.sub(r'\s+', ' ', text).strip() # Remove extra spaces
    return ' '.join([w for w in text.split() if w not in stop_words])

try:
    df = pd.read_csv("Chatbot_dataset.csv")   
except FileNotFoundError:
    raise Exception("Chatbot_dataset.csv not found. Please upload it to your project folder.")

#
df = df[~df['Intent'].str.startswith('Generated_Intent')]
df['Intent'] = df['Intent'].replace({
    r'^Greeting\d*$': 'Greeting',
    r'^Welcome\d*$': 'Welcome'
}, regex=True)
# changes
df['CleanedQuery'] = df['Query'].astype(str).apply(clean_text)

responses = df.groupby('Intent')['Response'].first().to_dict()
query_list = df['CleanedQuery'].tolist()
intent_list = df['Intent'].tolist()

print("Loading model, please wait...")
model = SentenceTransformer("all-MiniLM-L6-v2")
query_embeddings = model.encode(query_list, convert_to_tensor=True)
print("Model loaded!")


app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  

# Home route
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Welcome to the Chatbot API!",
        "usage": {
            "POST /get_answer": {"query": "your question here"}
        }
    })

# Chatbot endpoint
@app.route("/get_answer", methods=["POST"])
def get_answer():
    data = request.json or {}
    user_query = str(data.get("query", "")).strip()
    
    if not user_query:
        return jsonify({"intent": None, "answer": "Please enter a question."})

    cleaned = clean_text(user_query)
    user_embedding = model.encode(cleaned, convert_to_tensor=True)
    scores = util.cos_sim(user_embedding, query_embeddings)[0]

    best_idx = scores.argmax().item()
    best_score = scores[best_idx].item()
    intent = intent_list[best_idx]

    threshold = 0.65
    if best_score < threshold:
        response = "Please ask me a correct question."
        intent = "Unknown"
    else:
        response = responses.get(intent, "Please ask me a correct question.")
########
    return jsonify({"intent": intent, "answer": response})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
