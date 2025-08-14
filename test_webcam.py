import cv2
from flask import Flask, Response

app = Flask(__name__)
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

def gen_frames():
    while True:
        success, frame = cap.read()
        if not success:
            cap.release()
            break
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return '<img src="/video_feed">'

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)