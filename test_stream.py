# test_stream.py
import os, sys, time, atexit, threading, logging
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"  # avoid MSMF issues on Win11

# ---- Silence noisy logs (optional) ----
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("werkzeug").setLevel(logging.ERROR)

# ---- Imports ----
import cv2
import numpy as np
from PIL import Image
from flask import Flask, Response, abort
from werkzeug.serving import WSGIRequestHandler

# Suppress dlib/face_recognition C++ prints only during import
orig_out, orig_err = sys.stdout, sys.stderr
sys.stdout = open(os.devnull, 'w'); sys.stderr = open(os.devnull, 'w')
import face_recognition
sys.stdout.close(); sys.stderr.close()
sys.stdout, sys.stderr = orig_out, orig_err

# ---- Flask setup ----
app = Flask(__name__)
log = app.logger

class QuietHandler(WSGIRequestHandler):
    def log(self, type, message, *args):  # Flask/Werkzeug <=3
        pass
    def log_request(self, code='-', size='-'):  # Flask/Werkzeug >=3
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_DIR = os.path.join(BASE_DIR, "known_faces")
CAPTURES_DIR = os.path.join(BASE_DIR, "captures")
os.makedirs(KNOWN_DIR, exist_ok=True)
os.makedirs(CAPTURES_DIR, exist_ok=True)

# ---- Camera open (prefer DirectShow; avoid MSMF) ----
def open_camera(idx=0):
    for backend in (cv2.CAP_DSHOW, None):  # DirectShow first, then default
        cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
        if cap.isOpened():
            log.info(f"Camera opened (index={idx}, backend={'CAP_DSHOW' if backend==cv2.CAP_DSHOW else 'default'})")
            return cap
        cap.release()
    return None

cap = open_camera(0) or open_camera(1)
if cap is None:
    raise RuntimeError("Could not open webcam. Close Zoom/Teams/OBS and retry. Try index 2 if needed.")
atexit.register(lambda: cap.release())

# ---- Utility: force to RGB uint8 (3-channel) ----
def to_rgb_uint8_array(path_or_bgr):
    """
    If given a string path, load via PIL and convert to RGB uint8.
    If given a BGR numpy image (from cv2), convert -> RGB uint8.
    """
    if isinstance(path_or_bgr, str):
        pil = Image.open(path_or_bgr).convert("RGB")
        arr = np.array(pil, dtype=np.uint8)
        return arr
    arr = path_or_bgr
    # ensure uint8
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    # grayscale -> BGR
    if len(arr.shape) == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    # BGRA -> BGR
    if arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    # BGR -> RGB
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr

# ---- Load known faces (sanitized) ----
known_face_encodings, known_face_names = [], []
for fn in os.listdir(KNOWN_DIR):
    if fn.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(KNOWN_DIR, fn)
        try:
            image_rgb = to_rgb_uint8_array(path)  # 3-channel RGB uint8
            encs = face_recognition.face_encodings(image_rgb)
            if encs:
                known_face_encodings.append(encs[0])
                known_face_names.append(os.path.splitext(fn)[0])
        except Exception as e:
            log.warning(f"Skipping {fn}: {e}")
log.info(f"Loaded known faces: {known_face_names if known_face_names else '[NONE]'}")

# ---- Background capture thread with polling snapshot ----
latest_jpeg = None
lock = threading.Lock()
stop_flag = False
process_every = 5  # run recognition every N frames
frame_i = 0
last_locs, last_names = [], []

def capture_loop():
    global latest_jpeg, frame_i, last_locs, last_names
    while not stop_flag:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            time.sleep(0.02)
            continue

        # Sanitize live frame -> RGB uint8 for face_recognition
        frame_rgb = to_rgb_uint8_array(frame_bgr)

        frame_i += 1
        if frame_i % process_every == 0:
            # downscale for speed
            small_rgb = cv2.resize(frame_rgb, (0, 0), fx=0.5, fy=0.5)
            try:
                locs = face_recognition.face_locations(small_rgb, model="hog")
                names = []
                if locs:
                    encs = face_recognition.face_encodings(small_rgb, locs)
                    for enc in encs:
                        matches = face_recognition.compare_faces(known_face_encodings, enc)
                        name = "Unknown"
                        if True in matches:
                            name = known_face_names[matches.index(True)]
                        names.append(name)
                    last_locs, last_names = locs, names
                else:
                    last_locs, last_names = [], []
            except TypeError:
                # Belt-and-suspenders: ensure 3-channel RGB uint8
                small_rgb = small_rgb[:, :, :3].astype(np.uint8)
                locs = face_recognition.face_locations(small_rgb, model="hog")
                names = []
                if locs:
                    encs = face_recognition.face_encodings(small_rgb, locs)
                    for enc in encs:
                        matches = face_recognition.compare_faces(known_face_encodings, enc)
                        name = "Unknown"
                        if True in matches:
                            name = known_face_names[matches.index(True)]
                        names.append(name)
                    last_locs, last_names = locs, names
                else:
                    last_locs, last_names = [], []

        # Draw last detections on the current BGR frame for display
        # Scale locs back up by 2 (because fx=fy=0.5)
        frame_draw = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)  # back to BGR to draw with cv2
        if last_locs and last_names:
            for (t, r, b, l), name in zip(last_locs, last_names):
                t, r, b, l = t*2, r*2, b*2, l*2
                cv2.rectangle(frame_draw, (l, t), (r, b), (0, 255, 0), 2)
                cv2.putText(frame_draw, name, (l, max(0, t - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        ok, buf = cv2.imencode(".jpg", frame_draw, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with lock:
                latest_jpeg = buf.tobytes()

        time.sleep(0.001)  # gentle pacing

thread = threading.Thread(target=capture_loop, daemon=True)
thread.start()

# ---- Routes (polling, no MJPEG) ----
@app.after_request
def no_cache(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp

@app.route("/")
def index():
    return """
<!doctype html><html><head><meta charset="utf-8"><title>Live Face Recognition (Polling)</title>
<style>body{font-family:system-ui,Segoe UI,Roboto,Helvetica,Arial,sans-serif;padding:16px}
img{max-width:100%;height:auto;display:block;border-radius:8px}
.row{margin-top:12px;display:flex;gap:8px;align-items:center}
button{padding:8px 12px;border-radius:8px;border:1px solid #ccc;background:#f5f5f5;cursor:pointer}</style>
</head><body>
<h1>Live Face Recognition</h1>
<img id="view" src="/snapshot?t=0" alt="camera">
<div class="row"><button onclick="capture()">Capture Photo</button><span id="status" style="color:#666"></span></div>
<script>
const img=document.getElementById('view'); const statusEl=document.getElementById('status'); let t=0;
function tick(){ t++; img.src='/snapshot?t='+t; } setInterval(tick,120); // ~8 FPS
async function capture(){ statusEl.textContent='Capturing...';
  try{const r=await fetch('/capture',{method:'POST'}); const txt=await r.text(); alert(txt);}
  catch(e){alert('Capture failed: '+e);} finally{statusEl.textContent='';}}
</script></body></html>
"""

@app.route("/snapshot")
def snapshot():
    if not cap.isOpened():
        return abort(500, description="Camera not available.")
    # tiny wait if first frame not ready yet
    for _ in range(3):
        with lock:
            data = latest_jpeg
        if data:
            return Response(data, mimetype="image/jpeg")
        time.sleep(0.02)
    return abort(503, description="No frame yet.")

@app.route("/capture", methods=["POST"])
def capture():
    with lock:
        data = latest_jpeg
    if not data:
        return ("No frame available", 500)
    ts = int(time.time())
    path = os.path.join(CAPTURES_DIR, f"captured_{ts}.jpg")
    with open(path, "wb") as f:
        f.write(data)
    return f"Photo saved as {path}"

# ---- Run server (no reloader; quiet handler; threaded) ----
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False,
        request_handler=QuietHandler,
    )
