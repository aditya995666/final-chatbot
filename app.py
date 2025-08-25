import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer, util
from flask import Flask, request, jsonify
# test
# Ensure stopwords are available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = (text or "").lower()
    text = re.sub(r'[^\w\s]', '', text)      # remove punctuation
    text = re.sub(r'\d+', '', text)          # remove numbers
    text = re.sub(r'\s+', ' ', text).strip() # remove extra spaces
    return ' '.join([w for w in text.split() if w not in stop_words])

try:
    df = pd.read_excel("Chatbot_dataset.xlsx")
except FileNotFoundError:
    raise Exception("❌ Chatbot_dataset.xlsx not found. Please upload it to your project folder.")

df = df[~df['Intent'].str.startswith('Generated_Intent')]
df['Intent'] = df['Intent'].replace({
    r'^Greeting\d*$': 'Greeting',
    r'^Welcome\d*$': 'Welcome'
}, regex=True)
df['CleanedQuery'] = df['Query'].astype(str).apply(clean_text)

responses = df.groupby('Intent')['Response'].first().to_dict()
query_list = df['CleanedQuery'].tolist()
intent_list = df['Intent'].tolist()

print("Loading model... please wait")
model = SentenceTransformer("all-MiniLM-L6-v2")
query_embeddings = model.encode(query_list, convert_to_tensor=True)
print(" Model loaded!")
# test
app = Flask(__name__)
# Simple chatbot logic
def chatbot_response(user_input):
    user_input = user_input.lower()
    if "hello" in user_input:
        return "Hi there! How can I help you today?"
    elif "bye" in user_input:
        return "Goodbye! Have a great day!"
    elif "help" in user_input:
        return "Sure, I'm here to help! What do you need?"
    else:
        response = responses.get(intent, "Please ask me a correct question.")

    return jsonify({"intent": intent, "answer": response})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
