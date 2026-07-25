"""
Aplikasi Streamlit — Klasifikasi Gambar CIFAR-10
Kelompok : 5
Anggota :
1. Ajeng Dian Puspita-2802646540 
2. Adinda Dewi Aisyah-2802675502
3. Eka Dony Saputra-2802685743 
4. Astri Amanda Khusninisa-2802645494
5. Abshar Ilham Zamakhsyari-2802686494

Cara jalankan lokal:
    streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("model/cnn_cifar10_final.keras")
CONFIG_PATH = Path("model/class_names.json")

st.set_page_config(page_title="Klasifikasi Gambar CIFAR-10", page_icon="🖼️", layout="centered")


@st.cache_resource
def load_model_and_config():
    if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    return model, config


def preprocess_image(image: Image.Image, config: dict) -> np.ndarray:
    """Ubah gambar PIL menjadi array siap-prediksi sesuai model_type dari notebook."""
    image = image.convert("RGB")
    size = config["input_size"]
    image = image.resize((size, size))
    arr = np.array(image).astype("float32")

    if config["preprocessing"] == "normalize_0_1":
        arr = arr / 255.0
    elif config["preprocessing"] == "mobilenet_v2_preprocess":
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    else:
        arr = arr / 255.0

    return np.expand_dims(arr, axis=0)


def main():
    st.title("🖼️ Klasifikasi Gambar CIFAR-10")
    st.write(
        "Unggah satu atau beberapa gambar (pesawat, mobil, burung, kucing, rusa, "
        "anjing, katak, kuda, kapal, atau truk) dan model CNN akan memprediksi kelasnya."
    )

    model, config = load_model_and_config()

    if model is None:
        st.error(
            "Model belum ditemukan. Pastikan `cnn_cifar10_final.keras` dan "
            "`class_names.json` sudah ada di folder `model/`."
        )
        st.stop()

    class_names = config["class_names"]

    uploaded_files = st.file_uploader(
        "Pilih gambar...",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            st.divider()
            image = Image.open(uploaded_file)
            col1, col2 = st.columns(2)

            with col1:
                st.image(image, caption=uploaded_file.name, use_container_width=True)

            with st.spinner(f"Memprediksi {uploaded_file.name}..."):
                arr = preprocess_image(image, config)
                pred_prob = model.predict(arr, verbose=0)[0]

            pred_idx = int(np.argmax(pred_prob))
            pred_class = class_names[pred_idx]
            confidence = float(pred_prob[pred_idx]) * 100

            with col2:
                st.subheader("Hasil Prediksi")
                st.metric("Kelas", pred_class.capitalize())
                st.metric("Keyakinan", f"{confidence:.2f}%")

            with st.expander("Lihat probabilitas semua kelas"):
                prob_dict = {class_names[i]: float(pred_prob[i]) for i in range(len(class_names))}
                st.bar_chart(prob_dict)

    st.divider()
    st.caption(
        f"Model: {config.get('model_type', '-')} | "
        f"Input size: {config.get('input_size', '-')}px | "
        "Dataset: CIFAR-10 (10 kelas)"
    )

if __name__ == "__main__":
    main()