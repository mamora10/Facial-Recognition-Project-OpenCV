# webcam_app.py
import os, re, time, sqlite3, warnings, traceback
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from functools import wraps
import numpy as np, cv2, face_recognition
from itsdangerous import URLSafeSerializer, BadSignature

warnings.filterwarnings("ignore", category=DeprecationWarning, module="pkg_resources")

# ------------------------ Setup ------------------------
load_dotenv()
app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-fallback")
APP_HOST = os.getenv("APP_HOST", "http://127.0.0.1:5000")
_signer = URLSafeSerializer(app.secret_key, salt="magic-link")

# Thresholds
# FACE_DISTANCE_THRESHOLD is the usual 0.60 (lower = stricter)
FACE_DISTANCE_THRESHOLD = float(os.getenv("FACE_DISTANCE_THRESHOLD", "0.60"))

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

DB_PATH = os.path.join(os.path.dirname(__file__), "faces.sqlite3")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db(); c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL,
        created_at INTEGER NOT NULL, deleted_at INTEGER)""")
    c.execute("""CREATE TABLE IF NOT EXISTS profiles(
        user_id INTEGER PRIMARY KEY, display_name TEXT NOT NULL, tagline TEXT,
        origin TEXT, job_title TEXT, is_opted_in INTEGER NOT NULL DEFAULT 0,
        updated_at INTEGER NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE)""")
    c.execute("""CREATE TABLE IF NOT EXISTS embeddings(
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
        embedding BLOB NOT NULL, created_at INTEGER NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE)""")
    c.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_user_id ON embeddings(user_id)")
    c.execute("""CREATE TABLE IF NOT EXISTS consents(
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
        version TEXT NOT NULL, accepted_at INTEGER NOT NULL, ip TEXT,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE)""")
    conn.commit(); conn.close()
init_db()

# ------------------------ Auth helpers ------------------------
def current_user_id():
    return session.get("uid")

def login_required(fn):
    @wraps(fn)
    def _wrap(*a, **k):
        if not current_user_id():
            return redirect(url_for("login_page"))
        return fn(*a, **k)
    return _wrap

# ------------------------ CV helpers ------------------------
def read_image_from_request(field="image"):
    if field not in request.files:
        return None, "Missing file field 'image'"
    data = np.frombuffer(request.files[field].read(), np.uint8)
    img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None, "Could not decode image"
    return img_bgr, None

def detect_faces_bgr(img_bgr, upsample=1):
    """Reliable HOG detector; returns [(x,y,w,h), ...]."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(
        rgb, number_of_times_to_upsample=max(1, upsample), model="hog"
    )
    boxes = []
    for (top, right, bottom, left) in locs:
        x, y, w, h = left, top, right - left, bottom - top
        boxes.append((x, y, w, h))
    return boxes

def compute_embedding(img_bgr, box):
    (x, y, w, h) = box
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    top, right, bottom, left = y, x + w, y + h, x
    encs = face_recognition.face_encodings(rgb, known_face_locations=[(top, right, bottom, left)])
    if not encs:
        return None
    return encs[0].astype("float32")

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))

def best_match_db_distance(embedding: np.ndarray):
    """
    Return (best_distance, profile_dict or None) with Euclidean distance.
    profile_dict: {"name": str, "tagline": str, "is_opted_in": bool}
    """
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT user_id, embedding FROM embeddings")
    rows = c.fetchall()

    best_dist = 10.0
    best_user = None
    for r in rows:
        emb = np.frombuffer(r["embedding"], dtype="float32")
        d = euclidean_distance(embedding, emb)
        if d < best_dist:
            best_dist = d
            best_user = r["user_id"]

    prof = None
    if best_user is not None:
        c.execute("SELECT display_name, tagline, is_opted_in FROM profiles WHERE user_id=?", (best_user,))
        p = c.fetchone()
        if p:
            prof = {"name": p["display_name"], "tagline": p["tagline"] or "", "is_opted_in": bool(p["is_opted_in"])}

    conn.close()
    return best_dist, prof

# ------------------------ Pages ------------------------
@app.route("/")
def index():
    return ('<h2>AR Opt-In Demo</h2>'
            '<p><a href="/login">Login</a> • <a href="/me">My Profile</a> • <a href="/identify-test">Identify Test</a></p>'
            '<p>POST an image to <code>/api/identify</code> with form field <b>image</b>.</p>')

@app.route("/debug/routes")
def debug_routes():
    return {"routes": [str(r) for r in app.url_map.iter_rules()]}

@app.route("/login", methods=["GET"])
def login_page():
    return render_template("login.html")

@app.route("/auth/start", methods=["POST"])
def auth_start():
    email = (request.form.get("email") or "").strip().lower()
    if not EMAIL_RE.match(email):
        return jsonify({"ok": False, "error": "Invalid email"}), 400
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT id FROM users WHERE email=?", (email,))
    row = c.fetchone()
    if not row:
        c.execute("INSERT INTO users (email, created_at) VALUES (?,?)", (email, int(time.time())))
        conn.commit()
        uid = c.lastrowid
        c.execute("INSERT INTO profiles (user_id, display_name, is_opted_in, updated_at) VALUES (?,?,?,?)",
                  (uid, email.split("@")[0], 0, int(time.time())))
        conn.commit()
    else:
        uid = row["id"]
    conn.close()
    token = _signer.dumps({"email": email, "uid": uid, "t": int(time.time())})
    magic_url = f"{APP_HOST}/auth/verify?token={token}"
    print("MAGIC LINK:", magic_url)
    return jsonify({"ok": True, "magic_link": magic_url})

@app.route("/auth/verify")
def auth_verify():
    token = request.args.get("token", "")
    try:
        data = _signer.loads(token)
    except BadSignature:
        return "Invalid or expired link", 400
    if (int(time.time()) - int(data.get("t", 0))) > 15 * 60:
        return "Link expired — request a new magic link.", 400
    session["uid"] = int(data["uid"])
    return redirect(url_for("me_page"))

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))

@app.route("/me", methods=["GET"])
@login_required
def me_page():
    uid = current_user_id()
    conn = get_db(); c = conn.cursor()
    c.execute("""SELECT u.email, p.display_name, p.tagline, p.origin, p.job_title, p.is_opted_in
                 FROM users u JOIN profiles p ON u.id=p.user_id WHERE u.id=?""", (uid,))
    row = c.fetchone(); conn.close()
    return render_template("me.html", me=row)

@app.route("/me/profile", methods=["POST"])
@login_required
def me_profile_update():
    uid = current_user_id()
    display_name = (request.form.get("display_name") or "").strip()
    tagline = (request.form.get("tagline") or "").strip()
    origin = (request.form.get("origin") or "").strip()
    job_title = (request.form.get("job_title") or "").strip()
    # checkbox label text can vary; the NAME must be is_opted_in
    is_opted_in = 1 if (request.form.get("is_opted_in") in ("on", "true", "1")) else 0
    if not display_name:
        return jsonify({"ok": False, "error": "Display name required"}), 400
    conn = get_db(); c = conn.cursor()
    c.execute("""UPDATE profiles SET display_name=?, tagline=?, origin=?, job_title=?, is_opted_in=?, updated_at=?
                 WHERE user_id=?""", (display_name, tagline, origin, job_title, is_opted_in, int(time.time()), uid))
    conn.commit(); conn.close()
    return redirect(url_for("me_page"))

@app.route("/me/enroll", methods=["POST"])
@login_required
def me_enroll():
    uid = current_user_id()
    img, err = read_image_from_request("image")
    if err:
        return jsonify({"ok": False, "error": err}), 400
    faces = detect_faces_bgr(img, upsample=1)  # upsample to help small faces
    if not faces:
        return jsonify({"ok": False, "error": "No face detected."}), 400
    x, y, w, h = max(faces, key=lambda b: b[2]*b[3])
    emb = compute_embedding(img, (x, y, w, h))
    if emb is None:
        return jsonify({"ok": False, "error": "Could not compute embedding"}), 400
    conn = get_db(); c = conn.cursor()
    c.execute("INSERT INTO embeddings (user_id, embedding, created_at) VALUES (?,?,?)",
              (uid, emb.tobytes(), int(time.time())))
    conn.commit(); conn.close()
    return redirect(url_for("me_page", enrolled=1))

# ------------------------ Identify API ------------------------
@app.route("/api/identify", methods=["POST"])
def api_identify():
    """
    Accepts an image, detects faces, computes embeddings,
    finds best match in DB, and returns profile ONLY if opted-in.
    ALWAYS returns JSON (never None).
    """
    try:
        only_enrolled = (request.form.get("only_enrolled", "true").lower() == "true")
        # Allow per-request threshold override for testing (e.g., threshold=0.65)
        dist_thresh = float(request.form.get("threshold", FACE_DISTANCE_THRESHOLD))

        img, err = read_image_from_request("image")
        if err:
            return jsonify({"ok": False, "error": err}), 400

        faces = detect_faces_bgr(img, upsample=2)
        results = []

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for (x, y, w, h) in faces:
            encs = face_recognition.face_encodings(
                rgb, known_face_locations=[(y, x + w, y + h, x)]
            )
            if not encs:
                results.append({"box":[int(x),int(y),int(w),int(h)],
                                "name":"", "tagline":"", "opted_in":False, "distance": None})
                continue

            emb = encs[0].astype("float32")
            dist, prof = best_match_db_distance(emb)

            # Debug in server console to tune thresholds
            print(f"[identify] distance={dist:.3f}  threshold={dist_thresh:.3f}  only_enrolled={only_enrolled}")

            if prof and prof["is_opted_in"] and dist <= dist_thresh:
                disp_name, tagline, opted = prof["name"], prof["tagline"], True
            else:
                disp_name, tagline, opted = "Guest", "", False

            label = "" if (only_enrolled and not opted) else disp_name
            results.append({"box":[int(x),int(y),int(w),int(h)],
                            "name":label, "tagline":(tagline if label else ""),
                            "opted_in":opted, "distance":(float(dist) if prof else None)})

        return jsonify({"ok": True, "count": len(results), "results": results})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 500
    
    SIMILARITY_THRESHOLD = 0.55


# ------------------------ Identify test page ------------------------
@app.route("/identify-test", methods=["GET"])
def identify_test_page():
    return render_template("identify_test.html")

# ------------------------ Run ------------------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
