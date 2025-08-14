import cv2
from utils.image_processing import load_image
from models.face_recognizer import FaceRecognizer

def main():
    # Initialize the facial recognition system
    face_recognizer = FaceRecognizer()

    # Load the model (assuming a pre-trained model is available)
    face_recognizer.train_model(None)  # Pass None or actual training data

    # Load an image for recognition
    image_path = "C:\\Users\\Matthew Mora\\Pictures\\matthew2.jpg"
    image = load_image(image_path)

    # Recognize faces in the image
    recognized_faces = face_recognizer.recognize_face(image)

    # Draw rectangles on the image and display it
    import numpy as np
    image_np = np.array(image.convert("RGB"))
    for face in recognized_faces:
        if isinstance(face, dict):
            x, y, w, h = face["x"], face["y"], face["width"], face["height"]
            cv2.rectangle(image_np, (x, y), (x + w, y + h), (255, 0, 0), 2)

    # Resize image for display (e.g., width=800, keep aspect ratio)
    display_width = 800
    h, w, _ = image_np.shape
    scale = display_width / w
    display_height = int(h * scale)
    image_np_resized = cv2.resize(image_np, (display_width, display_height))

    cv2.imshow("Detected Faces", cv2.cvtColor(image_np_resized, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Output the results
    print("Recognized Faces:", recognized_faces)

if __name__ == "__main__":
    main()