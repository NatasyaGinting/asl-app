"""Buat salinan model float32 supaya inferensi di CPU tidak lambat.

Masalah: training di Colab memakai mixed_float16, dan kebijakan itu ikut tersimpan di file
.keras. Di CPU, komputasi float16 sangat lambat (bisa belasan detik per gambar).
Skrip ini menyalin model dengan kebijakan diganti float32 (bobot tidak diubah),
disimpan sebagai <nama>_fp32.keras di folder yang sama. app.py dan streamlit_app.py
otomatis memakai file _fp32 jika ada. File asli tidak diubah.

Jalankan:  python make_fp32.py
"""
import time
import zipfile
from pathlib import Path

import numpy as np

MODELS_DIR = Path("models")
MODELS = ["best_efficientnetb0.keras", "best_efficientnetb0_noroi.keras"]


def convert(src: Path, dst: Path) -> int:
    n = 0
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "config.json":
                text = data.decode("utf-8")
                n = text.count("mixed_float16")
                data = text.replace("mixed_float16", "float32").encode("utf-8")
            zout.writestr(item, data)
    return n


def time_model(path: Path, runs: int = 3) -> float:
    import keras
    m = keras.models.load_model(path, compile=False)
    x = np.zeros((1, 224, 224, 3), dtype="float32")
    m(x, training=False)                       # pemanasan
    t = time.perf_counter()
    for _ in range(runs):
        m(x, training=False)
    return (time.perf_counter() - t) / runs


if __name__ == "__main__":
    for name in MODELS:
        src = MODELS_DIR / name
        dst = MODELS_DIR / name.replace(".keras", "_fp32.keras")
        if not src.is_file():
            print(f"[lewati] {src} tidak ditemukan")
            continue
        n = convert(src, dst)
        if n == 0:
            dst.unlink(missing_ok=True)
            print(f"[{name}] tidak memakai mixed_float16, tidak perlu dikonversi.")
            continue
        print(f"[{name}] {n} penanda mixed_float16 diganti float32 -> {dst.name}")
        print("   mengukur kecepatan (bisa beberapa menit jika model asli sangat lambat) ...")
        t_old, t_new = time_model(src), time_model(dst)
        print(f"   asli : {t_old:.3f} detik/gambar")
        print(f"   fp32 : {t_new:.3f} detik/gambar")