"""Diagnosis kecepatan: mengukur bagian mana yang lambat (CPU, model, MediaPipe).

Jalankan:            python diagnose_speed.py
Coba batasi thread:  python diagnose_speed.py --threads 4
Salin SEMUA tulisan yang tercetak dan kirim ke Claude.
"""
import ctypes
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

threads = None
if "--threads" in sys.argv:
    threads = int(sys.argv[sys.argv.index("--threads") + 1])

print("=== MESIN ===")
print("Python:", platform.python_version(), "|", platform.machine(), "|", platform.processor())
print("Jumlah core logis:", os.cpu_count())
try:
    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("tot", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                    ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                    ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                    ("ex", ctypes.c_ulonglong)]
    ms = MS(); ms.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    print(f"RAM total: {ms.tot/2**30:.1f} GB | tersedia: {ms.avail/2**30:.1f} GB | terpakai: {ms.load}%")
except Exception as e:
    print("RAM: tidak bisa dibaca", e)

a = np.random.rand(1000, 1000).astype("float32")
a @ a
t = time.perf_counter()
for _ in range(10):
    a @ a
dt = time.perf_counter() - t
print(f"Tes kecepatan CPU (matmul 1000x1000 x10): {dt:.2f} dtk  (~{20/dt:.0f} GFLOPS; laptop normal 50-500)")

print("\n=== TENSORFLOW / MODEL ===")
import tensorflow as tf
import keras
if threads:
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, threads // 2))
    print("Thread dibatasi ke", threads)
print("TF", tf.__version__, "| Keras", keras.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))

path = Path("models/best_efficientnetb0.keras")
t = time.perf_counter()
m = keras.models.load_model(path, compile=False)
print(f"Waktu muat model: {time.perf_counter()-t:.1f} dtk")
print("Policy model:", m.dtype_policy.name, "| Policy layer:", sorted({l.dtype_policy.name for l in m.layers}))
print("Jumlah parameter:", f"{m.count_params():,}")

x = np.zeros((1, 224, 224, 3), dtype="float32")
t = time.perf_counter(); m(x, training=False)
print(f"Panggilan pertama: {time.perf_counter()-t:.2f} dtk")
t = time.perf_counter()
for _ in range(5):
    m(x, training=False)
print(f"Rata-rata 5 panggilan berikutnya (eager): {(time.perf_counter()-t)/5:.3f} dtk/gambar")

fn = tf.function(lambda z: m(z, training=False))
xt = tf.constant(x); fn(xt)
t = time.perf_counter()
for _ in range(5):
    fn(xt).numpy()
print(f"Rata-rata 5 panggilan (tf.function): {(time.perf_counter()-t)/5:.3f} dtk/gambar")

print("\n=== MEDIAPIPE ===")
try:
    import mediapipe as mp
    from app import create_landmarker
    det = create_landmarker(Path("models/hand_landmarker.task"))
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((480, 640, 3), np.uint8))
    det.detect(img)
    t = time.perf_counter()
    for _ in range(5):
        det.detect(img)
    print(f"Deteksi tangan rata-rata: {(time.perf_counter()-t)/5:.3f} dtk/frame")
except Exception as e:
    print("MediaPipe gagal diuji:", e)
print("\nSELESAI")