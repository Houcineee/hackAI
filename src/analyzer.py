import os
import numpy as np
import pandas as pd
import cv2
from roboflow import Roboflow
from src.data_loader import FarmAiDataset
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
POSTURE_WORKSPACE = "codys-workspace"
POSTURE_PROJECT = "cow-lie-stand-walk"
POSTURE_VERSION = 2

# We'll stick to one model for speed/simplicity in this demo, 
# but I'll add the logic to derive more metrics from it.

class FarmAiAnalyzer:
    def __init__(self):
        self.dataset = FarmAiDataset()
        rf = Roboflow(api_key=ROBOFLOW_API_KEY)
        project = rf.workspace(POSTURE_WORKSPACE).project(POSTURE_PROJECT)
        self.model = project.version(POSTURE_VERSION).model
        
        self.class_map = {
            '0': 'Lying',
            '1': 'Standing',
            '2': 'Walking'
        }

    def calculate_body_size_index(self, bbox):
        """
        Body Size / Shape Index: Tracks physical outline area.
        Calculated as the area of the detected bounding box.
        """
        if not bbox: return 0
        return bbox['width'] * bbox['height']

    def analyze_thermal(self, temp_matrix, bbox):
        if temp_matrix is None or bbox is None:
            return None
        
        h_img, w_img = temp_matrix.shape[:2]
        x_center, y_center = bbox['x'], bbox['y']
        width, height = bbox['width'], bbox['height']
        
        x1 = int(max(0, x_center - width/2))
        y1 = int(max(0, y_center - height/2))
        x2 = int(min(w_img, x_center + width/2))
        y2 = int(min(h_img, y_center + height/2))
        
        cow_temp = temp_matrix[y1:y2, x1:x2]
        if cow_temp.size == 0: return None
            
        return {
            'avg_temp': np.mean(cow_temp),
            'max_temp': np.max(cow_temp),
            'variance': np.var(cow_temp)
        }

    def process_dataset(self, limit=10):
        results = []
        prev_posture = None
        total_transitions = 0 # Baseline for Activity Level
        
        print(f"Starting analysis for {limit} samples using Roboflow API...")
        
        for i in range(min(limit, len(self.dataset))):
            sample = self.dataset.get_sample(i)
            print(f"Processing {sample['prefix']}...")
            
            # 1. Vision Inference (Using Roboflow API)
            rgb_path = os.path.join(self.dataset.root_dir, 'Preprocessed', 'RGB', 
                                    f"{int(sample['class_name']):04d}", f"{sample['prefix']}.jpg")
            
            prediction = self.model.predict(rgb_path, confidence=40).json()
            
            posture = "Unknown"
            body_size = 0
            thermal_metrics = None
            best_bbox = None
            
            if prediction['predictions']:
                top_pred = prediction['predictions'][0]
                posture = self.class_map.get(top_pred['class'], top_pred['class'])
                body_size = self.calculate_body_size_index(top_pred)
                best_bbox = top_pred
            
            # 2. Activity Logic (Transitions indicate movement intensity)
            if prev_posture and posture != prev_posture:
                total_transitions += 1
            prev_posture = posture
            
            # 3. Thermal Analysis
            if sample['temperature_matrix'] is not None and best_bbox:
                thermal_metrics = self.analyze_thermal(sample['temperature_matrix'], best_bbox)
            
            # 4. Feeding Behavior (Heuristic for this demo)
            # If the cow is 'Standing' or 'Walking' for multiple frames, we track presence.
            # In a full system, we'd use the 'Eating' model.
            
            results.append({
                'prefix': sample['prefix'],
                'cow_id': sample['class_name'],
                'day': sample['day_no'],
                'timestamp': sample['timestamp'],
                'posture': posture,
                'body_size_index': body_size,
                'activity_transitions': total_transitions,
                'thermal': thermal_metrics
            })
            
        return pd.DataFrame(results)

if __name__ == "__main__":
    analyzer = FarmAiAnalyzer()
    df = analyzer.process_dataset(limit=30)
    print("\n--- Comprehensive Results (Posture, Body Size, Activity, Thermal) ---")
    print(df)
    df.to_csv("farm_ai_full_results.csv", index=False)
