
import json
import io
import base64
from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps
from flask import Flask, render_template, request, jsonify

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load both trained models

print("Loading CNN model...")

cnn_model = tf.keras.models.load_model(
    BASE_DIR / "skin_lesion_model.keras",
    compile=False
)

print("Loading EfficientNetB0 model...")

efficientnet_model = tf.keras.models.load_model(
    BASE_DIR / "efficientnet_model.keras",
    compile=False
)

# Load class labels and evaluation metrics

def load_json(filename):
    with open(BASE_DIR / filename, "r") as file:
        return json.load(file)


cnn_classes = load_json("classes.json")
efficientnet_classes = load_json("efficientnet_classes.json")

cnn_metrics = load_json("metrics.json")
efficientnet_metrics = load_json("efficientnet_metrics.json")

# Model configuration

MODELS = {
    "cnn": {
        "model": cnn_model,
        "name": "Custom CNN",
        "size": 128,
        "classes": cnn_classes,
        "metrics": cnn_metrics
    },
    "efficientnet": {
        "model": efficientnet_model,
        "name": "EfficientNetB0",
        "size": 160,
        "classes": efficientnet_classes,
        "metrics": efficientnet_metrics
    }
}

# Skin lesion categories

LESION_NAMES = {
    "akiec": "Actinic Keratoses and Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions"
}

# Image preprocessing

def preprocess_image(image, size):

    image_array = np.asarray(
        image.convert("RGB"),
        dtype=np.float32
    )

    image_array = tf.image.resize(
        image_array,
        (size, size)
    )

    # Both trained models contain input rescaling.
    # Do not divide the image by 255 again.

    return tf.expand_dims(image_array, axis=0)


# Home page

@app.route("/")
def home():

    return render_template(
        "index.html",
        cnn_accuracy=round(
            cnn_metrics["test_accuracy"] * 100, 2
        ),
        efficientnet_accuracy=round(
            efficientnet_metrics["test_accuracy"] * 100, 2
        )
    )


# Prediction API

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image."
        }), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({
            "error": "No image selected."
        }), 400

    model_key = request.form.get(
        "model", "efficientnet"
    )

    if model_key not in MODELS:
        return jsonify({
            "error": "Invalid model selection."
        }), 400

    config = MODELS[model_key]

    try:

        with Image.open(file.stream) as uploaded:

            if uploaded.format not in ["JPEG", "PNG", "WEBP"]:
                return jsonify({
                    "error": "Unsupported image format."
                }), 400

            if uploaded.width * uploaded.height > 25000000:
                return jsonify({
                    "error": "Image dimensions are too large."
                }), 400

            image = ImageOps.exif_transpose(
                uploaded
            ).convert("RGB")

        processed_image = preprocess_image(
            image,
            config["size"]
        )

        probabilities = config["model"].predict(
            processed_image,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = config["classes"][
            predicted_index
        ]

        results = []

        for index, class_code in enumerate(
            config["classes"]
        ):

            results.append({
                "code": class_code,
                "name": LESION_NAMES[class_code],
                "probability": round(
                    float(probabilities[index]) * 100,
                    2
                )
            })

        results.sort(
            key=lambda item: item["probability"],
            reverse=True
        )

        return jsonify({

            "model": config["name"],

            "prediction": LESION_NAMES[
                predicted_class
            ],

            "class_code": predicted_class,

            "confidence": round(
                float(probabilities[predicted_index]) * 100,
                2
            ),

            "test_accuracy": round(
                config["metrics"]["test_accuracy"] * 100,
                2
            ),

            "probabilities": results,

            "disclaimer": (
                "Educational model output only. "
                "Not a medical diagnosis or a reliable "
                "estimate of disease risk."
            )

        })

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Unable to process the image."
        }), 400


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Maximum upload size is 10 MB."
    }), 413


if __name__ == "__main__":

    print("Both models loaded successfully!")
    print("Starting Flask application...")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
