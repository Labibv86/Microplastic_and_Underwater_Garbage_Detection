# Microplastic and Underwater Garbage Detection

An object detection pipeline using YOLOv11 to identify and localize underwater debris and microplastics in real time.

## Overview
Underwater pollution is a critical environmental issue. This project fine tunes a pretrained YOLOv11n model to detect multiple classes of underwater garbage including plastic bags bottles nets and electronic waste. The goal is to provide a scalable automated solution for environmental monitoring using computer vision.

## Dataset
The dataset is sourced from Roboflow Universe and contains 1000 training images with 1891 annotated instances across 14 classes. The data presents real world challenges such as variable water turbidity color distortion and partial occlusion. The classes include Mask can cellphone electronics gbottle glove metal misc net pbag pbottle plastic rod sunglasses and tire.

## Methodology
- **Model** YOLOv11n chosen for its excellent balance between inference speed and accuracy making it suitable for edge deployment on underwater robots
- **Training** Fine tuned for 50 epochs at 640 by 640 resolution with a batch size of 32
- **Hardware** NVIDIA RTX 3060 GPU using Automatic Mixed Precision AMP for accelerated training
- **Augmentation** Mosaic augmentation used during the first 40 epochs to improve generalization and disabled for the final 10 epochs to stabilize the model on the true data distribution
- **Transfer Learning** Pretrained COCO weights used as the starting point for faster convergence and better performance on the small dataset

## Future Work
Future work could involve expanding the dataset with more diverse underwater environments and testing the model on an actual underwater drone for live detection. Another direction would be to experiment with larger YOLOv11 variants such as YOLOv11m or YOLOv11l which have more parameters and could potentially achieve higher accuracy at the cost of slower inference speed.