
import os
import uuid
import cv2

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash
)

from werkzeug.utils import secure_filename

from utils.detector import detect_objects
from utils.corner_detector import detect_corners
from utils.image_processor import process_image


app = Flask(__name__)

app.config["SECRET_KEY"] = "visionai-local-development-key"

# ---------------- FOLDER CONFIGURATION ----------------

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Allowed image formats
ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp"
}

# Allowed image processing operations
ALLOWED_OPERATIONS = {
    "grayscale",
    "blur",
    "edges",
    "sharpen",
    "threshold"
}

# Create folders automatically
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


# ---------------- FILE VALIDATION ----------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ---------------- HOME ----------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ---------------- OBJECT DETECTION ----------------

@app.route("/object-detection", methods=["GET", "POST"])
def object_detection():

    if request.method == "POST":

        if "image" not in request.files:
            flash("Please select an image.")
            return redirect(url_for("object_detection"))

        file = request.files["image"]

        if file.filename == "":
            flash("Please select an image.")
            return redirect(url_for("object_detection"))

        if not allowed_file(file.filename):
            flash("Please upload JPG, JPEG, PNG or WEBP.")
            return redirect(url_for("object_detection"))

        unique_id = uuid.uuid4().hex
        original_filename = secure_filename(file.filename)

        input_filename = f"{unique_id}_{original_filename}"
        output_filename = f"{unique_id}_result.jpg"

        input_path = os.path.join(
            UPLOAD_FOLDER,
            input_filename
        )

        output_path = os.path.join(
            RESULT_FOLDER,
            output_filename
        )

        file.save(input_path)

        image = cv2.imread(input_path)

        if image is None:
            os.remove(input_path)
            flash("The uploaded image is invalid or corrupted.")
            return redirect(url_for("object_detection"))

        try:

            output_image, detections = detect_objects(
                input_path,
                confidence=0.25
            )

            saved = cv2.imwrite(
                output_path,
                output_image
            )

            if not saved:
                raise RuntimeError(
                    "Could not save detection result."
                )

        except Exception as error:

            print("Object Detection Error:", error)

            flash(
                "Object detection failed. "
                "Please check the terminal for details."
            )

            return redirect(url_for("object_detection"))

        return render_template(
            "detect.html",
            original_image=input_filename,
            result_image=output_filename,
            detections=detections,
            total_objects=len(detections)
        )

    return render_template("detect.html")


# ---------------- CORNER DETECTION ----------------

@app.route("/corner-detection", methods=["GET", "POST"])
def corner_detection():

    if request.method == "POST":

        if "image" not in request.files:
            flash("Please select an image.")
            return redirect(url_for("corner_detection"))

        file = request.files["image"]

        if file.filename == "":
            flash("Please select an image.")
            return redirect(url_for("corner_detection"))

        if not allowed_file(file.filename):
            flash("Please upload JPG, JPEG, PNG or WEBP.")
            return redirect(url_for("corner_detection"))

        algorithm = request.form.get(
            "algorithm",
            "shi-tomasi"
        )

        if algorithm not in [
            "harris",
            "shi-tomasi",
            "fast"
        ]:
            flash("Please select a valid algorithm.")
            return redirect(url_for("corner_detection"))

        unique_id = uuid.uuid4().hex
        original_filename = secure_filename(file.filename)

        input_filename = f"{unique_id}_{original_filename}"
        output_filename = f"{unique_id}_corners.jpg"

        input_path = os.path.join(
            UPLOAD_FOLDER,
            input_filename
        )

        output_path = os.path.join(
            RESULT_FOLDER,
            output_filename
        )

        file.save(input_path)

        image = cv2.imread(input_path)

        if image is None:
            os.remove(input_path)
            flash("The uploaded image is invalid.")
            return redirect(url_for("corner_detection"))

        try:

            output_image, total_corners = detect_corners(
                input_path,
                algorithm
            )

            saved = cv2.imwrite(
                output_path,
                output_image
            )

            if not saved:
                raise RuntimeError(
                    "Could not save corner detection result."
                )

        except Exception as error:

            print("Corner Detection Error:", error)

            flash(
                "Corner detection failed. "
                "Please check the terminal."
            )

            return redirect(url_for("corner_detection"))

        return render_template(
            "corner.html",
            result_image=output_filename,
            total_corners=total_corners,
            algorithm=algorithm
        )

    return render_template("corner.html")


# ---------------- IMAGE PROCESSING ----------------

@app.route("/image-processing", methods=["GET", "POST"])
def image_processing():

    if request.method == "POST":

        if "image" not in request.files:
            flash("Please select an image.")
            return redirect(url_for("image_processing"))

        file = request.files["image"]

        if file.filename == "":
            flash("Please select an image.")
            return redirect(url_for("image_processing"))

        if not allowed_file(file.filename):
            flash("Please upload JPG, JPEG, PNG or WEBP.")
            return redirect(url_for("image_processing"))

        operation = request.form.get(
            "operation",
            "grayscale"
        )

        if operation not in ALLOWED_OPERATIONS:
            flash("Please select a valid processing operation.")
            return redirect(url_for("image_processing"))

        unique_id = uuid.uuid4().hex
        original_filename = secure_filename(file.filename)

        input_filename = f"{unique_id}_{original_filename}"
        output_filename = f"{unique_id}_processed.jpg"

        input_path = os.path.join(
            UPLOAD_FOLDER,
            input_filename
        )

        output_path = os.path.join(
            RESULT_FOLDER,
            output_filename
        )

        file.save(input_path)

        image = cv2.imread(input_path)

        if image is None:
            os.remove(input_path)
            flash("The uploaded image is invalid or corrupted.")
            return redirect(url_for("image_processing"))

        try:

            output_image = process_image(
                input_path,
                operation
            )

            saved = cv2.imwrite(
                output_path,
                output_image
            )

            if not saved:
                raise RuntimeError(
                    "Could not save processed image."
                )

        except Exception as error:

            print("Image Processing Error:", error)

            flash(
                "Image processing failed. "
                "Please check the terminal for details."
            )

            return redirect(url_for("image_processing"))

        return render_template(
            "image_processing.html",
            original_image=input_filename,
            result_image=output_filename,
            operation=operation
        )

    return render_template("image_processing.html")


# ---------------- HISTORY ----------------

@app.route("/history")
def history():

    history_items = []

    for result_filename in os.listdir(RESULT_FOLDER):

        if not result_filename.endswith(".jpg"):
            continue

        if not (
            result_filename.endswith("_processed.jpg")
            or result_filename.endswith("_result.jpg")
            or result_filename.endswith("_corners.jpg")
        ):
            continue

        unique_id = result_filename.split("_", 1)[0]

        original_filename = None

        for upload_filename in os.listdir(UPLOAD_FOLDER):

            if upload_filename.startswith(unique_id + "_"):
                original_filename = upload_filename
                break

        if original_filename is None:
            continue

        if result_filename.endswith("_processed.jpg"):
            operation_name = "Image Processing"

        elif result_filename.endswith("_result.jpg"):
            operation_name = "Object Detection"

        else:
            operation_name = "Corner Detection"

        history_items.append({
            "original": original_filename,
            "result": result_filename,
            "operation": operation_name
        })

    history_items.sort(
        key=lambda item: os.path.getmtime(
            os.path.join(RESULT_FOLDER, item["result"])
        ),
        reverse=True
    )

    return render_template(
        "history.html",
        history_items=history_items
    )


# ---------------- ANALYTICS ----------------

@app.route("/analytics")
def analytics():

    uploaded_images = len([
        file for file in os.listdir(UPLOAD_FOLDER)
        if file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        )
    ])

    result_files = os.listdir(RESULT_FOLDER)

    object_results = len([
        file for file in result_files
        if file.endswith("_result.jpg")
    ])

    corner_results = len([
        file for file in result_files
        if file.endswith("_corners.jpg")
    ])

    image_processing_results = len([
        file for file in result_files
        if file.endswith("_processed.jpg")
    ])

    total_results = (
        object_results
        + corner_results
        + image_processing_results
    )

    return render_template(
        "analytics.html",
        uploaded_images=uploaded_images,
        object_results=object_results,
        corner_results=corner_results,
        image_processing_results=image_processing_results,
        total_results=total_results
    )


# ---------------- ABOUT ----------------

@app.route("/about")
def about():
    return render_template("about.html")


# ---------------- FILE SIZE ERROR ----------------

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "Image is too large. Maximum upload size is 10 MB."
    )

    return redirect(
        request.referrer or url_for("object_detection")
    )


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    app.run(debug=True)
