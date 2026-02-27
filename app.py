from flask import Flask, request, jsonify
from transformers import pipeline

app = Flask(__name__)

# load sentiment model once
sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

@app.route("/")
def home():
    return """
    <h2>Sentiment Analyzer</h2>
    <form action="/analyze" method="post">
        <input type="text" name="text" placeholder="Enter text"/>
        <button type="submit">Analyze</button>
    </form>
    """

@app.route("/analyze", methods=["POST"])
def analyze():
    text = request.form.get("text")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    result = sentiment_model(text)[0]
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)