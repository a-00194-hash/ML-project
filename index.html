from flask import Flask, request, jsonify, render_template
import joblib
import re
import os

app = Flask(__name__)
model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "Text khali hai!"})
    cleaned = clean_text(text)
    text_tfidf = tfidf.transform([cleaned])
    prediction = model.predict(text_tfidf)[0]
    probability = model.predict_proba(text_tfidf)[0]
    if prediction == 1:
        result = "REAL NEWS"
        confidence = round(probability[1] * 100, 2)
    else:
        result = "FAKE NEWS"
        confidence = round(probability[0] * 100, 2)
    return jsonify({"result": result, "confidence": confidence})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
