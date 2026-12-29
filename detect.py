from ultralytics import YOLO

# Load a pretrained YOLO26n model
model = YOLO("yolo26n-seg.pt")

# Perform object detection on an image
results = model.predict(source= "human.jpg", classes = [0])  # Predict on an image
results[0].show()  # Display results
boxes = results[0].boxes
print(boxes.xywhn)  # Normalized [x_center, y_center, width, height]
print(boxes.xywh)   # Pixel [x_center, y_center, width, height]
print(boxes.xyxy) 
print(f"---------------------results are {results}")
# Export the model to ONNX format for deployment
path = model.export(format="onnx")  # Returns the path to the exported model
