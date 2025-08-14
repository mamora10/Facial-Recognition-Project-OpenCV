import cv2
import numpy as np

class FaceRecognizer:
    def __init__(self):
        # Load OpenCV's pre-trained Haar Cascade face detector
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def train_model(self, training_data):
        # No training needed for Haar Cascade
        pass

    def recognize_face(self, image):
        # Convert PIL image to numpy array (OpenCV format)
        image_np = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        results = []
        for (x, y, w, h) in faces:
            results.append({"x": int(x), "y": int(y), "width": int(w), "height": int(h)})
        return results if results else ["No faces detected"]