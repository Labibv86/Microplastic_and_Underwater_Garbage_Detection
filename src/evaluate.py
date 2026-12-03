from ultralytics import YOLO

def evaluate():
    # Load your custom trained weights
    model = YOLO("runs/detect/train/weights/best.pt")
    
    print("Evaluating model...")
    metrics = model.val()
    
    print("\n=== FINAL METRICS ===")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

if __name__ == "__main__":
    evaluate()