# webapp.py

import argparse
import os
import cv2
import glob
from flask import (
    Flask,
    render_template,
    request,
    Response,
    send_file
)

from ultralytics import YOLO

# =========================================
# FLASK APP
# =========================================

app = Flask(__name__)

# =========================================
# PATHS
# =========================================

BASE_PATH = os.path.dirname(__file__)

UPLOAD_FOLDER = os.path.join(BASE_PATH, "uploads")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================================
# GLOBAL VARIABLES
# =========================================

video_file_path = ""

# =========================================
# LOAD YOLO MODEL ONLY ONCE
# =========================================

model = YOLO("yolov8n.pt")

# =========================================
# HOME PAGE
# =========================================

@app.route("/", methods=["GET", "POST"])
def index():

    global video_file_path

    if request.method == "POST":

        if "file" not in request.files:
            return render_template(
                "index.html",
                media_type=""
            )

        file = request.files["file"]

        if file.filename == "":
            return render_template(
                "index.html",
                media_type=""
            )

        filename = file.filename

        filepath = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(filepath)

        file_extension = filename.rsplit(".", 1)[1].lower()

        # =========================================
        # IMAGE DETECTION
        # =========================================

# ================= IMAGE DETECTION =================
        if file_extension in ["jpg", "jpeg", "png"]:

            model = YOLO("yolov8n.pt")

            # Run prediction
            results = model.predict(
                source=filepath,
                save=True
            )
            basepath = os.path.dirname(__file__)
            # Find latest predict folder
            detect_path = os.path.join(basepath, "runs", "detect")

            predict_folders = glob.glob(os.path.join(detect_path, "predict*"))

            latest_folder = max(
                predict_folders,
                key=os.path.getctime
            )

            # Get actual output image
            output_images = glob.glob(os.path.join(latest_folder, "*.*"))

            if len(output_images) > 0:

                output_image = os.path.basename(output_images[0])

                return render_template(
                    "index.html",
                    media_type="image",
                    filename=output_image,
                    predict_folder=os.path.basename(latest_folder)
                )

            return "No output image found"
        # =========================================
        # VIDEO DETECTION
        # =========================================

        elif file_extension in ["mp4", "avi", "mov"]:

            video_file_path = filepath

            return render_template(
                "index.html",
                media_type="video"
            )

    return render_template(
        "index.html",
        media_type=""
    )

# =========================================
# DISPLAY DETECTED IMAGE
# =========================================

# ================= DISPLAY IMAGE =================
@app.route("/display/<predict_folder>/<filename>")
def display_image(predict_folder, filename):

    path = os.path.join(
        app.root_path,
        "runs",
        "detect",
        predict_folder,
        filename
    )

    print("Opening:", path)

    return send_file(path)
"""
@app.route("/display/<path:filename>")
def display_image(filename):

    folder_path = os.path.join(
        BASE_PATH,
        "runs",
        "detect"
    )

    subfolders = [
        f for f in os.listdir(folder_path)
        if os.path.isdir(
            os.path.join(folder_path, f)
        )
    ]

    latest_subfolder = max(
        subfolders,
        key=lambda x: os.path.getctime(
            os.path.join(folder_path, x)
        )
    )

    image_path = os.path.join(
        folder_path,
        latest_subfolder,
        os.path.basename(filename)
    )

    return send_file(
        image_path,
        mimetype="image/jpeg"
    )
"""
# =========================================
# VIDEO STREAM WITH LIVE DETECTION
# =========================================

@app.route("/video_stream")
def video_stream():

    def generate():

        cap = cv2.VideoCapture(video_file_path)

        while True:

            success, frame = cap.read()

            if not success:
                break

            # YOLO Detection
            results = model(frame)

            # Draw detections
            annotated_frame = results[0].plot()

            # Convert frame to JPEG
            ret, buffer = cv2.imencode(
                ".jpg",
                annotated_frame
            )

            frame_bytes = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + frame_bytes +
                b'\r\n'
            )

        cap.release()

    return Response(
        generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# =========================================
# WEBCAM STREAM
# =========================================

@app.route("/webcam_feed")
def webcam_feed():

    def generate():

        cap = cv2.VideoCapture(0)

        while True:

            success, frame = cap.read()

            if not success:
                break

            # YOLO Detection
            results = model(frame)

            annotated_frame = results[0].plot()

            ret, buffer = cv2.imencode(
                ".jpg",
                annotated_frame
            )

            frame_bytes = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + frame_bytes +
                b'\r\n'
            )

        cap.release()

    return Response(
        generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# =========================================
# RESULTS PAGE
# =========================================

@app.route("/results")
def results():

    folder_path = os.path.join(
        BASE_PATH,
        "runs",
        "detect"
    )

    if not os.path.exists(folder_path):

        return render_template(
            "index.html",
            media_type=""
        )

    subfolders = [
        f for f in os.listdir(folder_path)
        if os.path.isdir(
            os.path.join(folder_path, f)
        )
    ]

    if len(subfolders) == 0:

        return render_template(
            "index.html",
            media_type=""
        )

    latest_subfolder = max(
        subfolders,
        key=lambda x: os.path.getctime(
            os.path.join(folder_path, x)
        )
    )

    latest_folder_path = os.path.join(
        folder_path,
        latest_subfolder
    )

    files = os.listdir(latest_folder_path)

    latest_file = files[0]

    return render_template(
        "index.html",
        media_type="image",
        image_path=latest_file
    )

# =========================================
# MAIN
# =========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="YOLOv8 Flask App"
    )

    parser.add_argument(
        "--port",
        default=5000,
        type=int
    )

    args = parser.parse_args()

    app.run(
        host="0.0.0.0",
        port=args.port,
        debug=True
    )