from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------
# Load environment variables
# ---------------------------
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

# ---------------------------
# Initialize Gemini client
# ---------------------------
client = genai.Client(api_key=API_KEY)

# ---------------------------
# Load ML model
# ---------------------------
with open("gboost_model.pkl", "rb") as f:
    model_data = pickle.load(f)
    model = model_data["model"]
    feature_names = model_data["features"]  # 25 features

# ---------------------------
# Define 10 features for the HTML form
# ---------------------------
form_features = [
    "lag_7_cases",
    "lag_14_cases",
    "stringency_index",
    "stringency_index_lag_21",
    "people_fully_vaccinated_per_hundred",
    "vaccinated_lag_28",
    "day_of_year_sin",
    "day_of_year_cos",
    "rolling_mean_cases",
    "rolling_std_7"
]

# ---------------------------
# Chat helper function
# ---------------------------
def ask_gemini(question, context=""):
    """
    Ask Gemini a question with optional context.
    """
    prompt = context + "\n" + question if context else question

    # Create chat session
    chat = client.chats.create(
        model="gemini-2.5-pro",  # <- Replace with model available for your API key
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful COVID prediction assistant."
        )
    )

    # Send user message and get response
    response = chat.send_message(prompt)
    return response.text

# ---------------------------
# Prediction helper function
# ---------------------------
def predict_cases_from_input(user_input):
    input_dict = {f: 0 for f in feature_names}  # 25 features
    for feature in form_features:
        input_dict[feature] = float(user_input.get(feature, 0))
    input_df = pd.DataFrame([input_dict])
    prediction = model.predict(input_df)[0]
    return prediction

# ---------------------------
# Flask app
# ---------------------------
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', form_features=form_features)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_dict = {f: 0 for f in feature_names}  # 25 features

        # JSON request (Postman)
        if request.is_json:
            data = request.get_json()
            for feature in form_features:
                input_dict[feature] = float(data.get(feature, 0))
        else:
            # HTML form submission
            for feature in form_features:
                input_dict[feature] = float(request.form.get(feature, 0))

        input_df = pd.DataFrame([input_dict])
        prediction = model.predict(input_df)[0]

        # Return JSON if API call
        if request.is_json:
            return jsonify({"predicted_cases": prediction})

        # Else render HTML
        return render_template('index.html', form_features=form_features,
                               prediction_text=f"📈 Predicted new cases: {prediction:.2f}")

    except Exception as e:
        if request.is_json:
            return jsonify({"error": str(e)})
        return render_template('index.html', form_features=form_features,
                               prediction_text=f"⚠️ Error: {str(e)}")

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_question = data.get("question", "")

        # Ask Gemini without including predicted cases
        gemini_response = ask_gemini(user_question)  # remove context

        return jsonify({
            "gemini_response": gemini_response
        })

    except Exception as e:
        return jsonify({"error": str(e)})


@app.route('/get_features', methods=['GET'])
def get_features():
    return jsonify({
        "model_name": "GradientBoostingRegressor",
        "expected_features": feature_names,
        "form_features": form_features,
        "feature_count": len(feature_names)
    })

if __name__ == '__main__':
    app.run(debug=True)
