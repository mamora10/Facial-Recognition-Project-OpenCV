# live_webcam_client.py  — turbo edition
import cv2, time, threading, json
import numpy as np
import requests

API_URL = "http://127.0.0.1:5000/api/identify"  # change if needed

# Tunables
SEND_EVERY_N_FRAMES = 4         # send every Nth frame (raise to 5–6 for slower CPUs)
MAX_WIDTH_TO_SEND    = 640      # 480–720 is a good range
JPEG_QUALITY         = 65       # 50–80 trades size vs quality
ONLY_ENROLLED        = True     # toggle with 'o'
THRESHOLD            = 0.60     # tweak with '-' / '='
TIMEOUT_SEC          = 3.0

# Camera prefs
CAM_INDEX = 0
TARGET_W, TARGET_H = 1280, 720   # preview capture target; we still downscale before sending

# State
last_json = None
last_latency_ms = None
last_status = "idle"
inflight = False

session = requests.Session()

def set_cam_props(cap):
    # Try to set a reasonable resolution/fps; ignore failures
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_H)
    cap.set(cv2.CAP_PROP_FPS, 30)

def encode_jpeg(img_bgr, quality=JPEG_QUALITY):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()

def resize_max_w(img_bgr, max_w):
    h, w = img_bgr.shape[:2]
    if w <= max_w:
        return img_bgr
    s = max_w / float(w)
    return cv2.resize(img_bgr, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)

def async_post(image_bgr, only_enrolled, threshold):
    """Fire-and-forget request; updates globals when done."""
    global inflight, last_json, last_latency_ms, last_status
    inflight = True
    try:
        to_send = resize_max_w(image_bgr, MAX_WIDTH_TO_SEND)
        jpeg = encode_jpeg(to_send, JPEG_QUALITY)
        files = {"image": ("frame.jpg", jpeg, "image/jpeg")}
        data = {
            "only_enrolled": "true" if only_enrolled else "false",
            "threshold": f"{threshold:.2f}",
        }
        t0 = time.time()
        r = session.post(API_URL, files=files, data=data, timeout=TIMEOUT_SEC)
        dt = (time.time() - t0) * 1000.0
        last_latency_ms = dt
        try:
            js = r.json()
        except Exception:
            js = {"ok": False, "error": f"HTTP {r.status_code}", "body": r.text[:200]}
        last_json = js
        last_status = "ok" if js.get("ok") else f"error: {js.get('error')}"
    except requests.exceptions.RequestException as e:
        last_status = f"net: {e.__class__.__name__}"
    except Exception as e:
        last_status = f"err: {type(e).__name__}: {e}"
    finally:
        inflight = False

def draw_results(frame, js):
    if not js or not js.get("ok"): return
    res = js.get("results", [])
    for r in res:
        x, y, w, h = [int(v) for v in r.get("box", [0,0,0,0])]
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        label = r.get("name") or ("Guest" if not r.get("opted_in") else "")
        if label:
            cv2.putText(frame, label, (x+4, max(12, y-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2, cv2.LINE_AA)

def main():
    global ONLY_ENROLLED, SEND_EVERY_N_FRAMES, MAX_WIDTH_TO_SEND, JPEG_QUALITY, THRESHOLD
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Try changing CAM_INDEX (0 → 1).")
        return
    set_cam_props(cap)

    print("[q] quit  [o] only_enrolled  [-/=] threshold  [1] send more  [2] send fewer  [9/0] width  [,[.] jpeg quality")
    print(f"API: {API_URL}")

    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok: break

        # Draw last results over the *current* preview
        draw_results(frame, last_json)

        # HUD
        hud = f"only_enrolled={ONLY_ENROLLED} thr={THRESHOLD:.2f} N={SEND_EVERY_N_FRAMES} w={MAX_WIDTH_TO_SEND} q={JPEG_QUALITY}"
        if last_latency_ms is not None: hud += f" | {last_latency_ms:.0f}ms"
        hud += f" | {last_status}"
        cv2.putText(frame, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

        cv2.imshow("Live Identify (Turbo)", frame)

        # Dispatch async request every Nth frame if none in flight
        if (frame_id % SEND_EVERY_N_FRAMES == 0) and (not inflight):
            # Use a smaller copy for upload (we already downscale inside async_post too)
            preview_small = resize_max_w(frame, MAX_WIDTH_TO_SEND)
            threading.Thread(target=async_post, args=(preview_small, ONLY_ENROLLED, THRESHOLD), daemon=True).start()

        frame_id += 1
        key = cv2.waitKey(1) & 0xFF
        if   key == ord('q'): break
        elif key == ord('o'): ONLY_ENROLLED = not ONLY_ENROLLED
        elif key == ord('-'): THRESHOLD = max(0.30, THRESHOLD - 0.02)
        elif key == ord('=') or key == ord('+'): THRESHOLD = min(0.90, THRESHOLD + 0.02)
        elif key == ord('1'): SEND_EVERY_N_FRAMES = max(1, SEND_EVERY_N_FRAMES - 1)
        elif key == ord('2'): SEND_EVERY_N_FRAMES = min(10, SEND_EVERY_N_FRAMES + 1)
        elif key == ord('9'): MAX_WIDTH_TO_SEND = max(320, MAX_WIDTH_TO_SEND - 80)
        elif key == ord('0'): MAX_WIDTH_TO_SEND = min(1280, MAX_WIDTH_TO_SEND + 80)
        elif key == ord(','): JPEG_QUALITY = max(40, JPEG_QUALITY - 5)
        elif key == ord('.'): JPEG_QUALITY = min(90, JPEG_QUALITY + 5)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
