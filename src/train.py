from ultralytics import YOLO
import torch

def train():
    # Check if CUDA (GPU) is available
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cpu":
        print("WARNING: Running on CPU. This will be very slow. Check your CUDA installation.")

    # Define the path to your data.yaml
    data_yaml_path = "datasets/underwater-garbage/data.yaml"

    # Load the YOLOv11 Nano model (You can change to yolo11s.pt for better accuracy if you want)
    model = YOLO("yolo11n.pt")

    print("Starting training on RTX 3060...")
    results = model.train(
        data=data_yaml_path,
        epochs=50,          # You can increase this to 100 since your GPU is fast
        imgsz=640,          # Standard image size
        batch=16,           # RTX 3060 12GB can easily handle batch size 16 or 32
        device=device,      # Uses your GPU
        workers=0,          # Speed up data loading
        plots=True          # Generates confusion matrix, F1 curve, etc.
    )
    
    print("Training complete. Best weights saved in runs/detect/train/weights/best.pt")

if __name__ == "__main__":
    train()