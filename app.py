import io
import os
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify
import tensorflow as tf

app = Flask(__name__)

IMG_SIZE = (128, 128)
# Urutan kelas sesuai urutan folder alfabetis di dataset/ (anorganik, organik)
CLASS_NAMES = ["anorganik", "organik"]

# Ambang batas kepercayaan (%) untuk mendeteksi objek di luar kelas sampah
CONFIDENCE_THRESHOLD = 65.0

model = tf.keras.models.load_model("model_sampah.keras")


def siapkan_gambar(file_bytes):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/prediksi", methods=["POST"])
def prediksi():
    if "gambar" not in request.files:
        return jsonify({"error": "Tidak ada file gambar yang dikirim."}), 400

    file = request.files["gambar"]
    if file.filename == "":
        return jsonify({"error": "Nama file kosong."}), 400

    try:
        data_gambar = siapkan_gambar(file.read())
        preds = model.predict(data_gambar, verbose=0)[0]
        idx = int(np.argmax(preds))
        kepercayaan = float(preds[idx]) * 100

        detail_skor = {
            CLASS_NAMES[i]: round(float(preds[i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }

        if kepercayaan < CONFIDENCE_THRESHOLD:
            return jsonify({
                "label": "Bukan termasuk sampah organik atau anorganik",
                "bukan_sampah": True,
                "kepercayaan": round(kepercayaan, 2),
                "detail": detail_skor,
            })

        return jsonify({
            "label": CLASS_NAMES[idx],
            "bukan_sampah": False,
            "kepercayaan": round(kepercayaan, 2),
            "detail": detail_skor,
        })
    except Exception as e:
        return jsonify({"error": f"Gagal memproses gambar: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
