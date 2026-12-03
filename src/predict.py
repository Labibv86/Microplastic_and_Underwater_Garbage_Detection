import cv2
import os
import glob
from ultralytics import YOLO

def predict_image(image_path=None):
    model_path = "runs/detect/train/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at {model_path}. Please train the model first.")
        return

    model = YOLO(model_path)
    
    # If no image is provided, grab the first image from the test set
    if image_path is None:
        test_images = glob.glob("datasets/underwater-garbage/test/images/*.jpg")
        if not test_images:
            print("Error: No test images found.")
            return
        image_path = test_images[0]
        print(f"No image provided. Using a random test image: {image_path}")

    print(f"Running inference on: {image_path}")
    results = model(image_path)

    # Save the image with bounding boxes
    for r in results:
        im_array = r.plot()
        output_path = "prediction_result.jpg"
        cv2.imwrite(output_path, im_array)
        
    print(f"Saved prediction to {output_path}. You can use this in your report!")

if __name__ == "__main__":
    # You can pass a specific image path here if you want
    # predict_image("path/to/your/image.jpg") 
    predict_image()