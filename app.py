import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

model = YOLO("yolov8n.pt")

st.title("YOLO Object Detection")

option = st.selectbox("Choose Option", ["Upload Image", "Camera"])

# IMAGE
if option == "Upload Image":
    file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])
    
    if file:
        image = Image.open(file)
        img = np.array(image)

        results = model(img)
        st.image(results[0].plot(), caption="Detected Image")

# CAMERA
elif option == "Camera":
    if st.button("Start Camera"):
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            cv2.imshow("YOLO Detection", results[0].plot())

            if cv2.waitKey(1) == 27:
                break

        cap.release()
        cv2.destroyAllWindows()