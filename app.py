from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import numpy as np
import traceback

app = Flask(__name__)

# Load original dataset for historical visualization
try:
    history_df = pd.read_csv("dataset/CPI_dataset_cleaned.csv")
    history_df.replace(['error', ' error', 'error '], np.nan, inplace=True)
    history_df.dropna(inplace=True)
    history_df['consumer_price_index_item'] = history_df['consumer_price_index_item'].astype(str).str.strip().str.lower()
    history_df['attribute'] = history_df['attribute'].astype(str).str.strip().str.lower()
    history_df['year_of_forecast'] = pd.to_numeric(history_df['year_of_forecast'], errors='coerce')
    history_df['forecast_percent_change'] = pd.to_numeric(history_df['forecast_percent_change'], errors='coerce')
    history_df.dropna(subset=['year_of_forecast', 'forecast_percent_change'], inplace=True)
except Exception as e:
    print(f"Error loading historical dataset: {e}")
    history_df = None

# Load model pipeline and unique values
try:
    with open("model/model_pipeline.pkl", "rb") as f:
        pipeline = pickle.load(f)
    with open("model/unique_values.pkl", "rb") as f:
        unique_values = pickle.load(f)
except Exception as e:
    print(f"Error loading model: {e}")
    pipeline = None
    unique_values = {'items': [], 'months': [], 'attributes': []}

@app.route("/")
def index():
    return render_template("index.html", unique_values=unique_values)

@app.route("/predict", methods=["POST"])
def predict():
    if not pipeline:
        return render_template("index.html", unique_values=unique_values, prediction_text="Error: Model not loaded")
    
    try:
        # Extract features from form
        item = request.form.get("consumer_price_index_item").strip().lower()
        month = request.form.get("month_of_forecast").strip().lower()
        year_forecast = float(request.form.get("year_of_forecast"))
        year_being_forecast = float(request.form.get("year_being_forecast"))
        attribute = request.form.get("attribute").strip().lower()

        # Create DataFrame for pipeline
        input_data = pd.DataFrame({
            "consumer_price_index_item": [item],
            "month_of_forecast": [month],
            "year_of_forecast": [year_forecast],
            "year_being_forecast": [year_being_forecast],
            "attribute": [attribute]
        })

        prediction = pipeline.predict(input_data)
        return render_template("index.html", unique_values=unique_values, prediction_text=f"Predicted Percent Change: {prediction[0]:.2f}%")
    except Exception as e:
        print(traceback.format_exc())
        return render_template("index.html", unique_values=unique_values, prediction_text="Error: Invalid Input or missing data")

@app.route("/predict_api", methods=["POST"])
def predict_api():
    if not pipeline:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.json
        item = data.get("consumer_price_index_item").strip().lower()
        month = data.get("month_of_forecast").strip().lower()
        year_forecast = float(data.get("year_of_forecast"))
        year_being_forecast = float(data.get("year_being_forecast"))
        attribute = data.get("attribute").strip().lower()

        input_data = pd.DataFrame({
            "consumer_price_index_item": [item],
            "month_of_forecast": [month],
            "year_of_forecast": [year_forecast],
            "year_being_forecast": [year_being_forecast],
            "attribute": [attribute]
        })

        prediction = pipeline.predict(input_data)
        pred_val = prediction[0]

        # Calculate historical average for insight
        insight = "No historical data available for comparison."
        insight_type = "neutral"
        if history_df is not None:
            hist_filtered = history_df[
                (history_df['consumer_price_index_item'] == item) & 
                (history_df['attribute'] == attribute)
            ]
            if not hist_filtered.empty:
                hist_avg = hist_filtered['forecast_percent_change'].mean()
                diff = pred_val - hist_avg
                if diff > 1.5:
                    insight = f"Warning: The predicted {pred_val:.2f}% is significantly higher than the historical average of {hist_avg:.2f}%."
                    insight_type = "warning"
                elif diff < -1.5:
                    insight = f"Notice: The predicted {pred_val:.2f}% is noticeably lower than the historical average of {hist_avg:.2f}%."
                    insight_type = "success"
                else:
                    insight = f"The predicted {pred_val:.2f}% is in line with the historical average of {hist_avg:.2f}%."
                    insight_type = "neutral"

        return jsonify({
            'prediction': f"{pred_val:.2f}",
            'insight': insight,
            'insight_type': insight_type
        })
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 400

@app.route("/history_api", methods=["POST"])
def history_api():
    if history_df is None:
        return jsonify({'error': 'Historical data not available'}), 500
    
    try:
        data = request.json
        item = data.get("consumer_price_index_item").strip().lower()
        attribute = data.get("attribute").strip().lower()

        # Filter dataset
        filtered = history_df[
            (history_df['consumer_price_index_item'] == item) & 
            (history_df['attribute'] == attribute)
        ]

        if filtered.empty:
            return jsonify({'years': [], 'changes': []})

        # Group by year to get average forecast percent change for that year
        grouped = filtered.groupby('year_of_forecast')['forecast_percent_change'].mean().reset_index()
        grouped = grouped.sort_values('year_of_forecast')

        years = grouped['year_of_forecast'].astype(int).tolist()
        changes = grouped['forecast_percent_change'].tolist()

        return jsonify({'years': years, 'changes': changes})
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
