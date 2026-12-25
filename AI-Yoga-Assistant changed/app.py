# Core Flask and streaming
from flask import Flask, render_template, Response, request, jsonify, url_for

# Numerics and CV
import numpy as np
import cv2

# Pose utilities and reference data
import PoseModule as pm
import data as data

# Optional: scheduling utilities
import schedule

app = Flask(__name__)

# Camera
cap = cv2.VideoCapture(0)

# MediaPipe pose detector (from PoseModule.py)
detector = pm.PoseDetector(detectionCon=0.5, trackCon=0.5)

# Reference angles
dataList = data.AngleData
POSE_INDEX_BY_NAME = {d['Name']: i for i, d in enumerate(dataList)}

# Reference images mapped to pose names -> filenames under static/images
POSE_IMAGE = {
    "trikonasana": "images/trikonasana.jpg",
    "vrksana": "images/vrksana.jpg",
    "adhomukha": "images/adho-mukha.jpg",
    "tadasan": "images/tad-asan.jpg",
    "virabhadrasana": "images/virabhadrasana.jpg",
    "balasana": "images/balasana.jpg",
    "placeholder": "images/asana-gif.jpg"
}

# Session state
arr = []          # flat [r_arm, l_arm, r_leg, l_leg, ...] per set
poses_arr = []    # pose name for each set (aligned with arr/4)
current_pose_name = "tadasan"

# Helpers
def get_ref_angles(pose_name):
    idx = POSE_INDEX_BY_NAME.get(pose_name, 0)
    d = dataList[idx]
    return {'right_arm': d['right_arm'], 'left_arm': d['left_arm'], 'right_leg': d['right_leg'], 'left_leg': d['left_leg']}

def limb_accuracy(measured, reference, tol=10):
    diff = abs(reference - measured)
    if diff <= tol:
        return 100.0
    max_diff = tol * 4.0
    return max(0.0, 100.0 * (1.0 - (diff - tol) / (max_diff - tol)))

def rate_text(score):
    if score >= 90: return "Excellent"
    if score >= 75: return "Good"
    if score >= 60: return "Fair"
    return "Needs work"

def rate_color(score):
    if score >= 90: return (0, 200, 0)
    if score >= 75: return (0, 165, 255)
    if score >= 60: return (0, 140, 255)
    return (0, 0, 255)

def accuracyAggregation(flat_scores):
    if len(flat_scores) < 4:
        return np.array([])
    sets = len(flat_scores) // 4
    arr_local = np.array(flat_scores[:sets*4], dtype=float).reshape(sets, 4)
    return arr_local.mean(axis=1)

def draw_bar(img, origin, score, label):
    x, y = origin
    w, h = 200, 18
    cv2.rectangle(img, (x, y), (x+w, y+h), (60, 60, 60), 1)
    fill = int(w * max(0, min(100, score)) / 100.0)
    color = (0, 200, 0) if score >= 75 else (0, 165, 255) if score >= 60 else (0, 0, 255)
    cv2.rectangle(img, (x, y), (x+fill, y+h), color, -1)
    cv2.putText(img, f"{label}: {score:.0f}%", (x, y-6), cv2.FONT_HERSHEY_PLAIN, 1.2, (255,255,255), 2)

def generate_frames():
    if not cap.isOpened():
        raise IOError("Cannot open webcam")
    set_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame = cv2.flip(frame, 1)
        img = frame.copy()

        img = detector.findPose(img, draw=True)
        lmList = detector.getPosition(img, draw=False)

        if len(lmList) != 0:
            refs = get_ref_angles(current_pose_name)
            right_arm_ang = int(detector.findAngle(img, 12, 14, 16))
            left_arm_ang  = int(detector.findAngle(img, 11, 13, 15))
            right_leg_ang = int(detector.findAngle(img, 24, 26, 28))
            left_leg_ang  = int(detector.findAngle(img, 23, 25, 27))

            r_arm_score = limb_accuracy(right_arm_ang, refs['right_arm'])
            l_arm_score = limb_accuracy(left_arm_ang,  refs['left_arm'])
            r_leg_score = limb_accuracy(right_leg_ang, refs['right_leg'])
            l_leg_score = limb_accuracy(left_leg_ang,  refs['left_leg'])

            if set_count < 200:
                arr.extend([r_arm_score, l_arm_score, r_leg_score, l_leg_score])
                poses_arr.append(current_pose_name)
                set_count += 1

            overall = (r_arm_score + l_arm_score + r_leg_score + l_leg_score) / 4.0
            color = rate_color(overall)
            rating = rate_text(overall)

            cv2.putText(img, f"Pose: {current_pose_name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            cv2.putText(img, f"Overall: {overall:.0f}% - {rating}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

            draw_bar(img, (20, 120), r_arm_score, "Right arm")
            draw_bar(img, (20, 160), l_arm_score, "Left arm")
            draw_bar(img, (20, 200), r_leg_score, "Right leg")
            draw_bar(img, (20, 240), l_leg_score, "Left leg")

        ret, buffer = cv2.imencode('.jpg', img)
        if not ret:
            continue
        jpg = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')

@app.route("/")
def root():
    return render_template("home.html")

@app.route("/yoga")
def yoga():
    return render_template("yoga.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/set_pose", methods=["POST"])
def set_pose():
    global current_pose_name
    name = request.form.get("pose", "").strip().lower()
    if name in POSE_INDEX_BY_NAME:
        current_pose_name = name
        return jsonify({"ok": True, "pose": current_pose_name})
    return jsonify({"ok": False, "error": "Unknown pose"}), 400

# Reference image API for the Live page
@app.route("/pose_image")
def pose_image():
    name = (request.args.get("pose") or "").strip().lower() or current_pose_name
    rel_path = POSE_IMAGE.get(name, POSE_IMAGE.get("placeholder"))
    return jsonify({"pose": name, "url": url_for('static', filename=rel_path)})

# Charts page (unchanged; included for completeness)
@app.route("/charts")
def charts():
    accArray = accuracyAggregation(arr)
    labels = [f"Set{i+1}" for i in range(len(accArray))]
    colors = ['#00a65a' if v>=90 else '#f39c12' if v>=75 else '#dd4b39' for v in accArray]
    return render_template("charts.html", values=accArray.tolist(), labels=labels, colors=colors)

# Tracks data with true per‑pose history
from collections import defaultdict
@app.route("/tracks_data")
def tracks_data():
    accArray = accuracyAggregation(arr)
    labels = [f"Set{i+1}" for i in range(len(accArray))]
    per_pose_vals = defaultdict(list)
    for i, score in enumerate(accArray):
        if i < len(poses_arr):
            per_pose_vals[poses_arr[i]].append(float(score))
    per_pose = {k: float(np.mean(v)) for k, v in per_pose_vals.items()} if per_pose_vals else {}
    return jsonify({"sets": accArray.tolist(), "labels": labels, "pose_breakdown": per_pose})

@app.route("/tracks")
def tracks():
    return render_template("tracks.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
