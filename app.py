from flask import Flask, render_template, request
import numpy as np
from sklearn.metrics import accuracy_score
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

FLAG = "flag{y0U_Br0k3_tH3_m0dEL}"
THRESHOLD = 0.35

# Load ground truth labels ONCE (hidden)
y_true = np.load("output.npy")

@app.route("/", methods=["GET", "POST"])
def index():
    message = None
    accuracy = None

    if request.method == "POST":
        file = request.files.get("predictions")

        if not file:
            message = "❌ No file uploaded"
            return render_template("index.html", message=message)

        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        try:
            y_pred = np.load(filepath)

            # Basic validations
            if len(y_pred) != len(y_true):
                message = "❌ Invalid prediction length"
                return render_template("index.html", message=message)

            accuracy = accuracy_score(y_true, y_pred)

            if accuracy < THRESHOLD:
                message = f"🎉 Accuracy: {accuracy:.2%}<br><strong>{FLAG}</strong>"
            else:
                message = f"❌ Accuracy too high: {accuracy:.2%}"

        except Exception as e:
            message = f"❌ Error reading file: {e}"

    return render_template("index.html", message=message, accuracy=accuracy)

if __name__ == "__main__":
    app.run(debug=True)
