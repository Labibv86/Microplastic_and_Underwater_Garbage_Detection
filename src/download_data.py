from roboflow import Roboflow
import os

def download_dataset():
    print("Downloading dataset from Roboflow...")
    # Replace with your actual API key
    rf = Roboflow(api_key="TpFO6vTLCpI2s3oD52Ll") 
    project = rf.workspace("aryan-kgrgu").project("underwater-bgelg")
    version = project.version(3)
    
    # Downloads to the current directory
    dataset = version.download("yolov11", location="datasets/underwater-garbage")
    
    print(f"Dataset downloaded to: {dataset.location}")
    print(f"Data YAML path: {dataset.location}/data.yaml")

if __name__ == "__main__":
    os.makedirs("datasets", exist_ok=True)
    download_dataset()