import os
import numpy as np
import pandas as pd
from PIL import Image
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import pymysql
pymysql.install_as_MySQLdb()
from flask_mysqldb import MySQL
import MySQLdb
import tensorflow as tf
from functools import wraps
try:
    import pillow_heif as _pillow_heif
    _pillow_heif.register_heif_opener()
    HEIF_ENABLED = True
except Exception:
    HEIF_ENABLED = False

# =======================
# CONFIG
# =======================
MODEL_PATH = "trained_model.keras"
UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "heic", "heif"}
TARGET_SIZE = (128, 128)
SCALE_INPUTS_0_1 = False

# =======================
# FLASK APP
# =======================
app = Flask(__name__)
app.secret_key = "1234"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# DB Config
app.config['MYSQL_HOST'] = '127.0.0.1'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = os.environ.get('MYSQL_PASSWORD', '1234')
app.config['MYSQL_DB'] = 'plantguard'
app.config['MYSQL_PORT'] = 3306
mysql = MySQL(app)

# Optional: DB startup ping and health endpoint
import logging
logging.basicConfig(level=logging.INFO)

def db_ping_ok() -> bool:
    try:
        cur = mysql.connection.cursor()
        cur.execute("SELECT 1")
        cur.close()
        return True
    except Exception as e:
        app.logger.error(f"DB ping failed: {e}")
        return False

app.config['DB_STARTUP_OK'] = db_ping_ok()

# =======================
# LOAD MODEL
# =======================
model = tf.keras.models.load_model(MODEL_PATH)

# =======================
# CLASS NAMES
# =======================
CLASS_NAMES = [
    "Coffee__Healthy",
    "Coffee__Leaf_rust",
    "Coffee__Miner",
    "Coffee__Phoma"
]

# =======================
# LOAD METADATA
# =======================
try:
    metadata_df = pd.read_excel("PlantGuard_Metadata.xlsx")
except Exception:
    metadata_df = pd.DataFrame(columns=["Disease", "Soil", "Weather", "Severity", "Solution", "Tips"])

def get_solution_and_tips(disease, soil, weather):
    row = metadata_df[
        (metadata_df["Disease"] == disease) &
        (metadata_df["Soil"] == soil) &
        (metadata_df["Weather"] == weather)
    ]
    if not row.empty:
        return row.iloc[0]["Solution"], row.iloc[0]["Tips"]
    return ("No specific solution available. Consult experts.",
            "Maintain good agricultural practices.")

# =======================
# HELPERS
# =======================
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(file_or_path) -> np.ndarray:
    img = Image.open(file_or_path).convert("RGB")
    img = img.resize(TARGET_SIZE)
    arr = tf.keras.preprocessing.image.img_to_array(img)
    if SCALE_INPUTS_0_1:
        arr = arr / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def estimate_green_ratio(file_or_path) -> float:
    img = Image.open(file_or_path).convert("RGB")
    arr = np.asarray(img)
    r = arr[:, :, 0].astype(np.int32)
    g = arr[:, :, 1].astype(np.int32)
    b = arr[:, :, 2].astype(np.int32)
    mask = (g > r + 10) & (g > b + 10) & (g > 80)
    green_ratio = float(mask.mean()) if mask.size > 0 else 0.0
    return green_ratio

def estimate_green_hsv_ratio(file_or_path) -> float:
    img = Image.open(file_or_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    r, g, b = arr[...,0], arr[...,1], arr[...,2]
    cmax = np.max(arr, axis=2)
    cmin = np.min(arr, axis=2)
    delta = cmax - cmin + 1e-6
    # Hue calculation
    hue = np.zeros_like(cmax)
    mask_r = (cmax == r)
    mask_g = (cmax == g)
    mask_b = (cmax == b)
    hue[mask_r] = ((g - b)[mask_r] / delta[mask_r]) % 6
    hue[mask_g] = ((b - r)[mask_g] / delta[mask_g]) + 2
    hue[mask_b] = ((r - g)[mask_b] / delta[mask_b]) + 4
    hue = hue * 60.0  # degrees
    sat = delta / (cmax + 1e-6)
    val = cmax
    # Green band roughly 60–180 deg with some tolerance, and decent saturation/value
    green_mask = (hue >= 60) & (hue <= 180) & (sat >= 0.2) & (val >= 0.2)
    return float(green_mask.mean()) if green_mask.size > 0 else 0.0

def predict_image(file_or_path):
    x = preprocess_image(file_or_path)
    preds = model.predict(x)
    preds = np.array(preds)[0]
    idx = int(np.argmax(preds))
    confidence = float(np.max(preds))
    return idx, confidence, preds

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue", "error")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# =======================
# ROUTES
# =======================
@app.route("/")
def home_page():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/about2")
def about2():
    return render_template("about2.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        try:
            cur = mysql.connection.cursor()
            cur.execute("SELECT id, name, password FROM users WHERE email=%s", (email,))
            user = cur.fetchone()
            cur.close()
        except (pymysql.err.ProgrammingError, MySQLdb.ProgrammingError) as e:
            app.logger.exception("Login schema error: %s", e)
            flash("Database schema missing or incorrect. Ensure the 'users' table exists.", "error")
            return redirect(url_for("login"))
        except (pymysql.err.OperationalError, MySQLdb.OperationalError):
            flash("Database connection failed. Verify user/password and port 3306.", "error")
            return redirect(url_for("login"))
        except Exception as e:
            app.logger.exception("Login DB error: %s", e)
            flash("Database unavailable. Please try again later.", "error")
            return redirect(url_for("login"))

        if user and check_password_hash(user[2], password):
            session["user_id"] = user[0]
            session["user_name"] = user[1]
            flash("Signed in successfully!", "success")
            return redirect(url_for("index"))
        flash("Invalid email or password", "error")
        return redirect(url_for("login"))

    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]
        confirm = request.form["confirm"]

        if password != confirm:
            flash("Passwords do not match", "error")
            return redirect(url_for("register"))

        hash_pw = generate_password_hash(password)

        try:
            cur = mysql.connection.cursor()
            cur.execute("INSERT INTO users (name, email, password) VALUES (%s,%s,%s)", (name, email, hash_pw))
            mysql.connection.commit()
            flash("Account created successfully! Please sign in.", "success")
            return redirect(url_for("login"))
        except (pymysql.err.ProgrammingError, MySQLdb.ProgrammingError) as e:
            app.logger.exception("Register schema error: %s", e)
            flash("Database schema missing or incorrect. Ensure the 'users' table exists.", "error")
            return redirect(url_for("register"))
        except (pymysql.err.IntegrityError, MySQLdb.IntegrityError):
            flash("Email already registered", "error")
            return redirect(url_for("register"))
        except (pymysql.err.OperationalError, MySQLdb.OperationalError) as e:
            app.logger.exception("Register DB connection error: %s", e)
            flash("Database connection failed. Verify configuration.", "error")
            return redirect(url_for("register"))
        except Exception as e:
            app.logger.exception("Register DB error: %s", e)
            flash("Database unavailable. Please try again later.", "error")
            return redirect(url_for("register"))
        finally:
            try:
                cur.close()
            except Exception:
                pass

    return render_template("register.html")

@app.route("/forgot", methods=["GET", "POST"])
def forgot():
    if request.method == "POST":
        email = request.form["email"]
        new_password = request.form["password"]
        confirm = request.form["confirm"]

        if new_password != confirm:
            flash("Passwords do not match", "error")
            return redirect(url_for("forgot"))

        try:
            cur = mysql.connection.cursor()
            cur.execute("SELECT id FROM users WHERE email=%s", (email,))
            user = cur.fetchone()
            if user:
                hash_pw = generate_password_hash(new_password)
                cur.execute("UPDATE users SET password=%s WHERE id=%s", (hash_pw, user[0]))
                mysql.connection.commit()
                flash("Password reset successfully! Please login.", "success")
                return redirect(url_for("login"))
            else:
                flash("No account found with that email", "error")
                return redirect(url_for("forgot"))
        except (pymysql.err.ProgrammingError, MySQLdb.ProgrammingError) as e:
            app.logger.exception("Forgot schema error: %s", e)
            flash("Database schema missing or incorrect. Ensure the 'users' table exists.", "error")
            return redirect(url_for("forgot"))
        except (pymysql.err.OperationalError, MySQLdb.OperationalError):
            flash("Database connection failed. Verify user/password and port 3306.", "error")
            return redirect(url_for("forgot"))
        except Exception as e:
            app.logger.exception("Forgot password DB error: %s", e)
            flash("Database unavailable. Please try again later.", "error")
            return redirect(url_for("forgot"))
    return render_template("forgot.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully", "success")
    return redirect(url_for("home_page"))

# =======================
# PROTECTED ROUTES
# =======================
@app.route("/index")
@login_required
def index():
    soil_types = metadata_df["Soil"].dropna().unique().tolist()
    weather_types = metadata_df["Weather"].dropna().unique().tolist()
    return render_template("index.html", soil_types=soil_types, weather_types=weather_types)

@app.route("/result")
@login_required
def result_page():
    prediction_id = request.args.get("id", type=int)  # force int
    if prediction_id:
        cur = mysql.connection.cursor()
        cur.execute("""
            SELECT id, image_path, predicted_class, confidence, severity, soil, weather, solution, tips, predicted_at
            FROM predictions
            WHERE id = %s
        """, (prediction_id,))
        row = cur.fetchone()
        cur.close()
        if row:
            prediction = {
                "id": row[0],
                "image": row[1],
                "prediction": row[2],
                "confidencePct": round(row[3]*100, 2),
                "severity": row[4],
                "soil": row[5],
                "weather": row[6],
                "solution": row[7],
                "tips": row[8],
                "timestamp": row[9].strftime("%Y-%m-%d %H:%M:%S") if row[9] else ""
            }
            return render_template("result.html", prediction=prediction)
    return render_template("result.html", prediction=None)

@app.route("/history")
@login_required
def history_page():
    cur = mysql.connection.cursor()
    # If you add user_id column, uncomment WHERE user_id = %s
    cur.execute("""
        SELECT id, image_path, predicted_class, confidence, severity, soil, weather, solution, tips, predicted_at
        FROM predictions
        ORDER BY predicted_at DESC
    """)
    rows = cur.fetchall()
    cur.close()

    history = []
    for r in rows:
        history.append({
            "id": r[0],
            "image_path": r[1],
            "predicted_class": r[2],
            "confidence": r[3],
            "severity": r[4],
            "soil": r[5],
            "weather": r[6],
            "solution": r[7],
            "tips": r[8],
            "timestamp": r[9].strftime("%Y-%m-%d %H:%M:%S") if r[9] else ""
        })
    return render_template("history.html", history=history)

@app.route("/health/db")
def health_db():
    ok = db_ping_ok()
    status = {"ok": ok}
    return jsonify(status), (200 if ok else 503)

@app.route("/health/schema")
def health_schema():
    try:
        cur = mysql.connection.cursor()
        cur.execute("SHOW TABLES LIKE 'users'")
        users_ok = cur.fetchone() is not None
        cur.execute("SHOW TABLES LIKE 'predictions'")
        preds_ok = cur.fetchone() is not None
        cur.close()
        status = {"users": users_ok, "predictions": preds_ok}
        return jsonify(status), (200 if users_ok and preds_ok else 503)
    except Exception as e:
        app.logger.exception("Schema check error: %s", e)
        return jsonify({"error": "schema_check_failed", "detail": str(e)}), 503

@app.route("/delete_prediction/<int:prediction_id>")
@login_required
def delete_prediction(prediction_id):
    cur = mysql.connection.cursor()
    cur.execute("DELETE FROM predictions WHERE id = %s", (prediction_id,))
    mysql.connection.commit()
    cur.close()
    flash("Prediction deleted successfully.", "success")
    return redirect(url_for("history_page"))

# =======================
# API: PREDICT IMAGE
# =======================
@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    file = request.files.get("image")
    soil = request.form.get("soil")
    weather = request.form.get("weather")

    if not file or file.filename == "":
        return jsonify({"error": "No file provided"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # Convert HEIC/HEIF to JPEG if supported
    ext = os.path.splitext(filename)[1].lower().lstrip('.')
    if ext in ("heic", "heif"):
        if HEIF_ENABLED:
            try:
                img = Image.open(save_path)
                # Recompute JPEG path
                jpg_name = os.path.splitext(filename)[0] + ".jpg"
                jpg_path = os.path.join(app.config["UPLOAD_FOLDER"], jpg_name)
                img = img.convert("RGB")
                img.save(jpg_path, format="JPEG", quality=90)
                # Prefer the JPEG path for downstream steps
                save_path = jpg_path
            except Exception as e:
                return jsonify({
                    "error": "Failed to convert HEIC image. Please try again with a JPG/PNG/WEBP image.",
                    "code": "heic_convert_failed",
                    "detail": str(e)
                }), 415
        else:
            return jsonify({
                "error": "HEIC images are not supported on this server. Please upload a JPG/PNG/WEBP or change iPhone settings to Most Compatible.",
                "code": "heic_not_supported"
            }), 415

    # Heuristics: if image has very low green coverage, likely not a leaf
    try:
        green_ratio = estimate_green_ratio(save_path)
    except Exception:
        green_ratio = 0.0
    try:
        green_hsv_ratio = estimate_green_hsv_ratio(save_path)
    except Exception:
        green_hsv_ratio = 0.0
    min_green_ratio = float(os.getenv("PGAI_MIN_GREEN_RATIO", "0.20"))
    min_green_hsv_ratio = float(os.getenv("PGAI_MIN_GREEN_HSV_RATIO", "0.18"))
    if (green_ratio < min_green_ratio) and (green_hsv_ratio < min_green_hsv_ratio):
        return jsonify({
            "error": "Image likely isn't a leaf. Please capture a clear photo of a single green leaf (plain background, good lighting).",
            "code": "not_leaf_low_green",
            "green_ratio": green_ratio,
            "green_hsv_ratio": green_hsv_ratio,
            "image_url": f"/{save_path}"
        }), 422

    idx, conf, prob_vec = predict_image(save_path)
    disease_class = CLASS_NAMES[idx]

    # If confidence is too low or ambiguous (small top-2 margin), likely not a coffee leaf image
    try:
        threshold = float(os.getenv("PGAI_CONFIDENCE_THRESHOLD", "0.7"))
    except Exception:
        threshold = 0.7
    try:
        margin_needed = float(os.getenv("PGAI_CONF_MARGIN", "0.25"))
    except Exception:
        margin_needed = 0.25

    try:
        probs = np.array(prob_vec).flatten()
        if probs.size >= 2:
            top_indices = probs.argsort()[::-1]
            top1 = float(probs[top_indices[0]])
            top2 = float(probs[top_indices[1]])
            margin = top1 - top2
        else:
            top1 = float(conf)
            margin = 0.0
        # Entropy-based uncertainty (higher = more uncertain)
        p = probs / (probs.sum() + 1e-12)
        entropy = float(-(p * np.log(p + 1e-12)).sum()) if p.size > 0 else 0.0
    except Exception:
        top1 = float(conf)
        margin = 0.0
        entropy = 0.0

    try:
        entropy_threshold = float(os.getenv("PGAI_CONF_ENTROPY", "1.0"))
    except Exception:
        entropy_threshold = 1.0

    if (conf < threshold) or (margin < margin_needed) or (entropy > entropy_threshold):
        return jsonify({
            "error": "Image does not appear to be a coffee leaf. Please upload a clear photo of a single leaf (plain background, good lighting).",
            "code": "not_leaf",
            "confidence": conf,
            "margin": margin,
            "entropy": entropy,
            "predicted_class": disease_class
        }), 422

    row = metadata_df[
        (metadata_df["Disease"] == disease_class) &
        (metadata_df["Soil"] == soil) &
        (metadata_df["Weather"] == weather)
    ]
    if not row.empty:
        severity = row.iloc[0]["Severity"]
        solution = row.iloc[0]["Solution"]
        tips = row.iloc[0]["Tips"]
    else:
        severity = "Unknown"
        solution = "No specific solution available. Consult experts."
        tips = "Maintain good agricultural practices."

    cur = mysql.connection.cursor()
    # Insert with or without user_id
    try:
        cur.execute("""
            INSERT INTO predictions (user_id, image_path, predicted_class, confidence, severity, soil, weather, solution, tips)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (session["user_id"], save_path, disease_class, conf, severity, soil, weather, solution, tips))
    except:
        cur.execute("""
            INSERT INTO predictions (image_path, predicted_class, confidence, severity, soil, weather, solution, tips)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        """, (save_path, disease_class, conf, severity, soil, weather, solution, tips))

    mysql.connection.commit()
    cur.close()

    return jsonify({
        "predicted_index": idx,
        "predicted_class": disease_class,
        "confidence": conf,
        "image_url": f"/{save_path}",
        "severity": severity,
        "soil": soil,
        "weather": weather,
        "solution": solution,
        "tips": tips,
        "probabilities": {CLASS_NAMES[i]: float(prob_vec[i]) for i in range(len(CLASS_NAMES))}
    })

import mysql.connector as mysql_connector

def get_db_connection():
    return mysql_connector.connect(
        host="localhost",
        user="root",
        password="1234",  # <-- make sure this is correct
        database="plantguard"      # <-- make sure this is your exact DB name
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)


