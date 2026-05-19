from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model/model.pkl", "rb"))
vector = pickle.load(open("model/vector.pkl", "rb"))

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction page
@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    news_vector = vector.transform([news])

    probability = model.predict_proba(news_vector)

    confidence = round(np.max(probability) * 100, 2)

    prediction = model.predict(news_vector)

    if prediction[0] == 0:
        result = f"Fake News ({confidence}% Confidence)"
    else:
        result = f"Real News ({confidence}% Confidence)"

    return render_template('index.html', prediction_text=result)

# Run app
if __name__ == "__main__":
    app.run(debug=True)