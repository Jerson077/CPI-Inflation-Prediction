import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Load dataset
df = pd.read_csv("dataset/CPI_dataset_cleaned.csv")

# Clean the dataset
df.replace(['error', ' error', 'error '], np.nan, inplace=True)
df.dropna(inplace=True)

# Clean string columns
string_cols = ['consumer_price_index_item', 'month_of_forecast', 'attribute']
for col in string_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()

# Convert numeric columns
numeric_cols = ['year_of_forecast', 'year_being_forecast', 'forecast_percent_change']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df.dropna(inplace=True)

# Drop unnecessary columns and choose features/target
X = df.drop("forecast_percent_change", axis=1)
y = df["forecast_percent_change"]

# Preprocessing for categorical and numerical data
categorical_features = ['consumer_price_index_item', 'month_of_forecast', 'attribute']
numerical_features = ['year_of_forecast', 'year_being_forecast']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Create a full pipeline
pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                           ('model', RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
print("Training model...")
pipeline.fit(X_train, y_train)
print("Model trained successfully!")

# Save the full pipeline
os.makedirs("model", exist_ok=True)
with open("model/model_pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

# Note: We save the unique values for the UI forms
unique_values = {
    'items': sorted(df['consumer_price_index_item'].unique().tolist()),
    'months': sorted(df['month_of_forecast'].unique().tolist()),
    'attributes': sorted(df['attribute'].unique().tolist())
}
with open("model/unique_values.pkl", "wb") as f:
    pickle.dump(unique_values, f)

