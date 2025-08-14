import os
import time
import cv2
import atexit
from flask import Flask, Response
import face_recognition

app = Flask(__name__)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# ---- Camera open with backends fallback (Windows 11 safe) ----
def open_camera():
    # Try indices 0, 1, 2 with both DSHOW and MSMF backends
    for idx in range(3):
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]:
            if backend is not None:
                cap = cv2.VideoCapture(idx, backend)
            else:
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                app.logger.info(f"Camera opened with index {idx} and backend: {backend}")
                return cap
            cap.release()
    return None

cap = open_camera()
if cap is None:
    raise RuntimeError("Could not open webcam. Try closing apps using the camera (Zoom/Teams), "
                       "or change the device index in VideoCapture(0).")

# Ensure camera releases on exit
atexit.register(lambda: cap.release())

# ---- Load known faces ----
known_face_encodings = []
known_face_names = []

os.makedirs("known_faces", exist_ok=True)
for filename in os.listdir("known_faces"):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join("known_faces", filename)
        image = face_recognition.load_image_file(path)
        encodings = face_recognition.face_encodings(image)
        if encodings:
            known_face_encodings.append(encodings[0])
            known_face_names.append(os.path.splitext(filename)[0])

app.logger.info(f"Loaded known faces: {known_face_names}")

def gen_frames():
    process_this_frame = 0
    face_locations = []
    face_encodings = []
    face_names = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Only process every 5th frame for face recognition
        if process_this_frame % 5 == 0:
            small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small = small[:, :, ::-1]
            face_locations = face_recognition.face_locations(rgb_small, model="hog")
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)
            face_names = []
            for enc in face_encodings:
                matches = face_recognition.compare_faces(known_face_encodings, enc)
                name = "Unknown"
                if True in matches:
                    name = known_face_names[matches.index(True)]
                face_names.append(name)

        process_this_frame += 1

        # Draw results back on full-size frame (scale coords)
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top, right, bottom, left = top*2, right*2, bottom*2, left*2
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, max(0, top - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

@app.route("/video_feed")
def video_feed():
    resp = Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp


@app.route("/")
def index():
    return """
    <html>
      <head><title>Live Face Recognition</title></head>
      <body>
        <h1>Live Face Recognition</h1>
        <img src="/video_feed" id="video" />
        <br />
        <button onclick="capture()">Capture Photo</button>
        <script>
          function capture() {
            fetch('/capture', {method: 'POST'})
              .then(r => r.text())
              .then(alert)
              .catch(e => alert('Capture failed: ' + e));
          }
        </script>
      </body>
    </html>
    """

@app.route("/capture", methods=["POST"])
def capture():
    ok, frame = cap.read()
    if not ok:
        return ("Failed to capture photo", 500)
    os.makedirs("captures", exist_ok=True)
    filename = f"captures/captured_{int(time.time())}.jpg"
    cv2.imwrite(filename, frame)
    return f"Photo saved as {filename}"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, use_reloader=False)

