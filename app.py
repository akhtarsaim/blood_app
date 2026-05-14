from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

model = load_model("model/model.h5")

classes = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']

def preprocess(img_path):
    img = image.load_img(img_path, target_size=(256, 256))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0
    return img

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        file = request.files["file"]
        if file:
            path = os.path.join("static", file.filename)
            file.save(path)

            img = preprocess(path)
            pred = model.predict(img)
            result = classes[np.argmax(pred)]

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)