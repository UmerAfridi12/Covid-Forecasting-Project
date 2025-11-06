# COVID-19 7-Day Case Forecaster for Pakistan

This project is an end-to-end Machine Learning application that forecasts the number of new COVID-19 cases in Pakistan for the next 7 days.

It includes the complete data science pipeline: from data cleaning and advanced feature engineering (using the OWID dataset) to training and evaluating multiple ensemble models. The best-performing model, a **Gradient Boosting Regressor**, is deployed in a simple web application powered by a Flask API. The app also features a Google Gemini-powered chatbot for data-related queries.

## 🚀 Features

* **7-Day Forecasting:** Predicts new COVID-19 cases (`new_cases_smoothed`) for the upcoming week.
* **Optimized ML Model:** Uses a `GradientBoostingRegressor` (saved as `gboost_model.pkl`), which outperformed Random Forest, XGBoost, LightGBM, and CatBoost.
* **Interactive Dashboard:** A user-friendly web interface (HTML/CSS/JS) to display the forecast.
* **AI Chatbot:** An integrated Google Gemini API chatbot to answer user queries.
* **Flask Backend:** The ML model is served via a lightweight Flask API with JSON endpoints.

## 💻 Technologies Used

* **Backend & Data Science:** Python, Pandas, NumPy, Scikit-Learn
* **Machine Learning:** `GradientBoostingRegressor`
* **Web Framework:** Flask
* **Frontend:** HTML, CSS, JavaScript
* **AI:** Google Gemini API
* **Deployment:** Model persistence via `pickle`

## ⚙️ Setup and Running the Project

Follow these instructions to get the project running on your local machine.

### 1. Prerequisites

* Python 3.8 or newer
* A Google Gemini API Key. You can get one from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 2. Installation

1.  **Clone the repository:**
    git clone https://github.com/UmerAfridi12/Covid-Forecasting-Project.git


2.  **Set up Environment Variables:**
    Create a file named `.env` in the root directory and add your API key:
    ```
    GOOGLE_API_KEY="YOUR_API_KEY_HERE"
    ```

### 3. Running the Application

1.  **Start the Flask server:**
    ```bash
    python app.py
    ```

2.  **View the application:**
    Open your web browser and navigate to:
    `http://127.0.0.1:5000`

## 📁 Project Structure
├── app.py # Main Flask application file 
├── gradient_boost_model.pkl # Serialized (pickled) Gradient Boost model 
├── notebooks/ │ └── Covid Data.ipynb # Jupyter Notebook with all analysis and training 
├── templates/ │ └── index.html # Frontend HTML file 
├── owid-covid-data.csv # The raw dataset 


## 🧠 The Machine Learning Pipeline

The model was trained as documented in `notebooks/Covid Data.ipynb`.

1.  **Data Loading & Filtering:** The `owid-covid-data.csv` dataset is loaded and filtered for `location == 'Pakistan'`.
2.  **Data Cleaning:** The target variable `new_cases_smoothed` and other features like `stringency_index` are interpolated. `people_fully_vaccinated_per_hundred` is filled with 0 and then forward-filled.
3.  **Feature Engineering:** A rich set of time-series features are created to capture trends, seasonality, and external factors. The key features used for training are:
    * **Lag Features:** `lag_7_cases`, `lag_14_cases`, `stringency_index_lag_21`, `vaccinated_lag_28`
    * **Seasonal Features:** `day_of_year_sin`, `day_of_year_cos` (to capture yearly cycles)
    * **Trend Features:** `rolling_mean_cases` (7-day window), `growth_rate_cases`, `vaccination_growth_rate`
    * **Exogenous Features:** `mobility_index` (derived from stringency), `test_positivity`
4.  **Model Training:** Several tree-based ensemble models (Random Forest, XGBoost, LightGBM, CatBoost) were trained and evaluated. The **`GradientBoostingRegressor`** from Scikit-Learn was selected as the best-performing model based on evaluation metrics.
5.  **Model Evaluation:** The model's performance is validated on a test set using:
    * **Mean Absolute Error (MAE)**
    * **Mean Squared Error (MSE)**
    * **R-squared (R2 Score)**
6.  **Model Serialization:** The final trained Gradient Boost model is saved to `gradient_boost_model.pkl` using `pickle` to be loaded by the Flask app.

* **Dataset:** [Our World in Data (OWID) COVID-19 Dataset](https://github.com/owid/covid-19-data/tree/master/public/data)


## 🤖 API Endpoints

The Flask server provides several API endpoints for programmatic access.

### 1. `POST /predict`

Runs a prediction using the 10 key input features. This endpoint accepts both `application/x-www-form-urlencoded` (from the HTML form) and `application/json` (for API calls).

**JSON Request Example (`curl`):**
```bash
curl -X POST [http://127.0.0.1:5000/predict](http://127.0.0.1:5000/predict) \
-H "Content-Type: application/json" \
-d '{
    "lag_7_cases": 1500,
    "lag_14_cases": 1400,
    "stringency_index": 65.0,
    "stringency_index_lag_21": 60.0,
    "people_fully_vaccinated_per_hundred": 45.5,
    "vaccinated_lag_28": 42.0,
    "day_of_year_sin": 0.5,
    "day_of_year_cos": -0.866,
    "rolling_mean_cases": 1450,
    "rolling_std_7": 100
}'
