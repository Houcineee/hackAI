import os
import pandas as pd
import numpy as np
import cv2

class FarmAiDataset:
    def __init__(self, root_dir='dataset'):
        self.root_dir = root_dir
        self.timestamp_df = pd.read_excel(os.path.join(root_dir, 'timestamp.xlsx'))
        self.preprocess_df()
        
    def preprocess_df(self):
        # Clean up Day no to be an integer
        self.timestamp_df['day_idx'] = self.timestamp_df['Day no'].str.extract('(\d+)').astype(int)
        
        # Create a mapping for the file names
        # Group by Class name and Day no to get the sequence index
        self.timestamp_df['seq_idx'] = self.timestamp_df.groupby(['Class name', 'Day no']).cumcount() + 1
        
        # Construct the file prefix: {Class name:04d}_{day_idx}_{seq_idx}
        self.timestamp_df['file_prefix'] = self.timestamp_df.apply(
            lambda row: f"{int(row['Class name']):04d}_{row['day_idx']}_{row['seq_idx']}", 
            axis=1
        )
        
    def get_sample(self, index):
        row = self.timestamp_df.iloc[index]
        prefix = row['file_prefix']
        class_folder = f"{int(row['Class name']):04d}"
        
        rgb_path = os.path.join(self.root_dir, 'Preprocessed', 'RGB', class_folder, f"{prefix}.jpg")
        thermal_path = os.path.join(self.root_dir, 'Preprocessed', 'Thermal', class_folder, f"{prefix}.jpg")
        temp_path = os.path.join(self.root_dir, 'Temperature', class_folder, f"{prefix}.npy")
        
        data = {
            'timestamp': row['Timestamp'],
            'class_name': row['Class name'],
            'day_no': row['Day no'],
            'prefix': prefix
        }
        
        if os.path.exists(rgb_path):
            data['rgb'] = cv2.imread(rgb_path)
        else:
            data['rgb'] = None
            
        if os.path.exists(thermal_path):
            data['thermal'] = cv2.imread(thermal_path)
        else:
            data['thermal'] = None
            
        if os.path.exists(temp_path):
            data['temperature_matrix'] = np.load(temp_path)
        else:
            data['temperature_matrix'] = None
            
        return data

    def __len__(self):
        return len(self.timestamp_df)

if __name__ == "__main__":
    dataset = FarmAiDataset()
    print(f"Dataset size: {len(dataset)}")
    sample = dataset.get_sample(0)
    print(f"Sample 0: {sample['prefix']}, Timestamp: {sample['timestamp']}")
    if sample['rgb'] is not None:
        print(f"RGB Shape: {sample['rgb'].shape}")
    if sample['temperature_matrix'] is not None:
        print(f"Temp Matrix Shape: {sample['temperature_matrix'].shape}")
