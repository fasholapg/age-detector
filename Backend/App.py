from flask import Flask, request, jsonify
from deepface import DeepFace
import cv2
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # allow frontend to communicate with backend

@app.route("/detect_age", methods=["POST"])
def detect_age():
    try:
        file = request.files["image"]
        image = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(image, cv2.IMREAD_COLOR)

        # Analyze face (DeepFace auto-downloads models)
        result = DeepFace.analyze(img, actions=["age"], enforce_detection=False)

        age = result["age"]

        return jsonify({"status": "success", "age": age})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")
