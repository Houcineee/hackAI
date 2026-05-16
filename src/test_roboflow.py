import os
from roboflow import Roboflow
import cv2

# Hardcoded for now, can be moved to env/config
ROBOFLOW_API_KEY = "ExH5K9yBjjNiOQrLlt20"
WORKSPACE = "codys-workspace"
PROJECT = "cow-lie-stand-walk"
VERSION = 2

def test_roboflow_inference(image_path):
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    model = project.version(VERSION).model
    
    # Infer on a local image
    prediction = model.predict(image_path, confidence=40, overlap=30).json()
    return prediction

if __name__ == "__main__":
    # Test on the first image in the dataset
    test_image = "dataset/Preprocessed/RGB/0086/0086_1_1.jpg"
    if os.path.exists(test_image):
        print(f"Testing inference on {test_image}...")
        results = test_roboflow_inference(test_image)
        print("Inference results:")
        print(results)
    else:
        print(f"Test image {test_image} not found.")
