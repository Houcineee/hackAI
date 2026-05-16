import os
import pandas as pd
import ast
from google import genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

def detect_anomalies_with_gemini(csv_file):
    print(f"Loading data from {csv_file}...")
    df = pd.read_csv(csv_file)

    def parse_thermal(row):
        if pd.isna(row) or row == 'None':
            return "No data"
        try:
            d = ast.literal_eval(row)
            return f"Avg Temp: {d.get('avg_temp', 0):.3f}, Max Temp: {d.get('max_temp', 0):.3f}, Var: {d.get('variance', 0):.5f}"
        except:
            return "Invalid data"

    df['thermal_summary'] = df['thermal'].apply(parse_thermal)

    data_summary = ""
    for _, row in df.iterrows():
        data_summary += f"Cow: {row['cow_id']}, {row['day']} at {row['timestamp']}, Posture: {row['posture']}, Body Size Index: {row['body_size_index']}, Transitions: {row['activity_transitions']}, {row['thermal_summary']}\n"

    prompt = f"""
    You are an expert veterinary AI specializing in precision livestock farming. 
    Below is a chronological sequence of data for several cows. 
    Analyze this data for anomalies or strange behavior that could indicate illness (like mastitis, lameness, or bloat).

    Rules of thumb:
    - Normal behavior: Frequent transitions between postures, consistent body size, and stable average temperatures.
    - Anomaly: Sudden drop in transitions (lethargy), sudden spike in body size (bloat), sustained high temperature (fever), or a cow 'stuck' in one posture for a long time.

    Data:
    {data_summary}

    Task:
    1. Identify any records that look suspicious or anomalous.
    2. Identify the cow by its 'Cow ID' and the specific 'Day/Time' of the incident.
    3. For each anomaly, provide a brief 'Medical Diagnosis' explaining why it was flagged.
    4. If everything looks normal, state that the herd appears healthy.

    Output format:
    ANOMALY REPORT:
    - Cow [ID] on [Day] at [Time]: [Diagnosis/Reason]
    """

    print("Sending data to Gemini for expert analysis...")
    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )

    print("\n" + "="*50)
    print("GEMINI HEALTH & ANOMALY REPORT")
    print("="*50)
    print(response.text)
    print("="*50)

if __name__ == "__main__":
    detect_anomalies_with_gemini("farm_ai_full_results.csv")
