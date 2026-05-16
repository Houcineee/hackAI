import os
from roboflow import Roboflow

ROBOFLOW_API_KEY = "ExH5K9yBjjNiOQrLlt20"
WORKSPACE = "codys-workspace"
PROJECT = "cow-lie-stand-walk"

def list_info():
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    print(f"Project: {PROJECT}")
    print(f"Classes: {project.classes}")
    versions = project.versions()
    for v in versions:
        print(f"Version: {v.version}, Type: {v.type}")

if __name__ == "__main__":
    list_info()
