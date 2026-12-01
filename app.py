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
CONFIDENCE_THRESHOLD = 85.0

model = tf.keras.models.load_model("model_sampah.keras")


def siapkan_gambar(file_bytes):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


def buat_penjelasan(label_asli, kepercayaan, bukan_sampah):
    if bukan_sampah:
        return (
            f"Skor keyakinan tertinggi model hanya {kepercayaan:.2f}% (di bawah ambang batas "
            f"{CONFIDENCE_THRESHOLD:.0f}%), sehingga gambar tidak cukup kuat untuk diklasifikasikan "
            f"sebagai sampah organik maupun anorganik. Kemungkinan objek merupakan benda non-sampah, "
            f"latar belakang ruangan, atau pencahayaan/sudut foto kurang jelas."
        )

    if label_asli == "organik":
        return (
            f"Model mendeteksi ciri visual yang dominan pada kelas organik dengan keyakinan "
            f"{kepercayaan:.2f}% (memenuhi ambang batas ≥ {CONFIDENCE_THRESHOLD:.0f}%). "
            f"Sampah organik umumnya berasal dari sisa makhluk hidup/bahan alami yang mudah terurai "
            f"(seperti sisa makanan, daun, atau ranting) dan sebaiknya dipilah ke wadah sampah organik/kompos."
        )

    return (
        f"Model mendeteksi ciri visual yang dominan pada kelas anorganik dengan keyakinan "
        f"{kepercayaan:.2f}% (memenuhi ambang batas ≥ {CONFIDENCE_THRESHOLD:.0f}%). "
        f"Sampah anorganik umumnya berasal dari bahan sintetis/non-hayati yang sulit terurai secara alami "
        f"(seperti plastik, kaleng, kaca, atau kemasan) dan sebaiknya dipilah ke wadah sampah anorganik/daur ulang."
    )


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
        label_asli = CLASS_NAMES[idx]
        kepercayaan = float(preds[idx]) * 100

        bukan_sampah = kepercayaan < CONFIDENCE_THRESHOLD
        label_tampil = (
            "Bukan termasuk sampah organik atau anorganik"
            if bukan_sampah
            else label_asli
        )
        penjelasan = buat_penjelasan(label_asli, kepercayaan, bukan_sampah)

        return jsonify({
            "label": label_tampil,
            "bukan_sampah": bukan_sampah,
            "kepercayaan": round(kepercayaan, 2),
            "penjelasan": penjelasan,
            "detail": {
                CLASS_NAMES[i]: round(float(preds[i]) * 100, 2)
                for i in range(len(CLASS_NAMES))
            },
        })
    except Exception as e:
        return jsonify({"error": f"Gagal memproses gambar: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
