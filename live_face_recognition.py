import cv2
from models.face_recognizer import FaceRecognizer

def main():
    face_recognizer = FaceRecognizer()
    cap = cv2.VideoCapture(0)  # 0 is the default webcam

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to RGB and then to PIL Image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # If you want to use PIL functions, uncomment below:
        # from PIL import Image
        # pil_image = Image.fromarray(frame_rgb)
        # faces = face_recognizer.recognize_face(pil_image)
        # Otherwise, use frame_rgb directly:
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        faces = face_recognizer.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        cv2.imshow("Live Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()