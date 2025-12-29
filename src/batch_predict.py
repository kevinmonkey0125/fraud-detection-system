import requests
import pandas as pd
import json
import os

# 1. Define API Endpoint URL
# Ensure your API server (uvicorn) is running before executing this script
API_URL = "http://127.0.0.1:8000/predict"

# 2. Load Test Data
# We load the raw CSV to simulate real-world input.
# 'nrows=5' limits the data to the first 5 rows for testing purposes.
print("Loading test data...")
df_test = pd.read_csv('../data/raw/test_transaction.csv', nrows=5)

# 3. Initialize list to store predictions
results = []

print("Starting batch prediction...")
for index, row in df_test.iterrows():
    # Convert the dataframe row to a dictionary for the API payload.
    # We must convert NaN values to None, otherwise JSON serialization will fail.
    data_payload = row.where(pd.notnull(row), None).to_dict()
    
    try:
        # --- Critical Step: Send POST request to the API ---
        response = requests.post(API_URL, json=data_payload)
        
        # Check if the request was successful (HTTP Status Code 200)
        if response.status_code == 200:
            prediction = response.json()
            results.append(prediction)
            
            # Print the result to the console
            print(f"Transaction {row['TransactionID']}: {prediction['fraud_probability']:.4f}")
        else:
            print(f"Error on Transaction {row['TransactionID']}: {response.text}")
            
    except Exception as e:
        print(f"Connection Failed: {e}")

# 4. Save Results to Files
print("Saving results...")

# Ensure the output directory exists
if not os.path.exists('../models'):
    os.makedirs('../models')

# Save as JSON (Structured data)
with open('../models/predictions.json', 'w') as f:
    json.dump(results, f, indent=4)

# Save as CSV (Tabular data, easy to view in Excel)
df_result = pd.DataFrame(results)
df_result.to_csv('../models/predictions.csv', index=False)

print("Batch prediction completed successfully.")
print("Please check 'predictions.json' and 'predictions.csv' in the models directory.")