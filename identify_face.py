import face_recognition
import os

# Load known faces
known_face_encodings = []
known_face_names = []

for filename in os.listdir("known_faces"):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        image = face_recognition.load_image_file(f"known_faces/{filename}")
        encoding = face_recognition.face_encodings(image)[0]
        known_face_encodings.append(encoding)
        known_face_names.append(os.path.splitext(filename)[0])

# Load an unknown image
unknown_image = face_recognition.load_image_file("test.jpg")
unknown_encodings = face_recognition.face_encodings(unknown_image)

for unknown_encoding in unknown_encodings:
    results = face_recognition.compare_faces(known_face_encodings, unknown_encoding)
    if True in results:
        first_match_index = results.index(True)
        name = known_face_names[first_match_index]
        print(f"Found {name}!")
    else:
        print("Unknown person")