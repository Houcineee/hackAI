import pandas as pd
import numpy as np
import ast
from sklearn.ensemble import IsolationForest

def detect_anomalies(csv_file):
    print(f"Loading data from {csv_file}...")
    df = pd.read_csv(csv_file)
    
    # We need to extract the temperature values from the dictionary string saved in the CSV
    def parse_temp(row, key):
        if pd.isna(row) or row == 'None':
            return 0.0
        try:
            # Safely evaluate the string representation of a dictionary
            temp_dict = ast.literal_eval(row)
            return temp_dict.get(key, 0.0)
        except:
            return 0.0
            
    df['avg_temp'] = df['thermal'].apply(lambda x: parse_temp(x, 'avg_temp'))
    df['max_temp'] = df['thermal'].apply(lambda x: parse_temp(x, 'max_temp'))
    
    # Define the features we want the ML model to learn the "Baseline" from
    features = ['body_size_index', 'activity_transitions', 'avg_temp', 'max_temp']
    X = df[features]
    
    print("Training Isolation Forest Model on the data...")
    # contamination=0.1 means we tell the model we expect roughly 10% of the data to be outliers/anomalies
    model = IsolationForest(contamination=0.1, random_state=42)
    
    # The model automatically clusters the data and learns what "normal" looks like
    model.fit(X)
    
    # Predict anomalies: 1 is normal, -1 is an anomaly
    df['is_anomaly'] = model.predict(X)
    df['is_anomaly'] = df['is_anomaly'].map({1: False, -1: True})
    
    # Filter and display the anomalies
    anomalies = df[df['is_anomaly'] == True]
    
    print("\n" + "="*50)
    print(f"ANALYSIS COMPLETE: Found {len(anomalies)} anomalies out of {len(df)} records.")
    print("="*50)
    
    if len(anomalies) > 0:
        print("\n🚨 Anomalous Records Detected:")
        print(anomalies[['prefix', 'posture', 'activity_transitions', 'avg_temp', 'max_temp']])
    
    # Save the final results
    output_file = csv_file.replace('.csv', '_with_anomalies.csv')
    df.to_csv(output_file, index=False)
    print(f"\nSaved full report to {output_file}")

if __name__ == "__main__":
    detect_anomalies("farm_ai_full_results.csv")
