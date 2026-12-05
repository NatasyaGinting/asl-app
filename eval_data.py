"""Pembacaan & perhitungan ringan atas file hasil evaluasi notebook (tanpa streamlit)."""
import ctypes
import os
import platform
from pathlib import Path

import pandas as pd


def find_file(name, dirs):
    for d in dirs:
        p = Path(d) / name
        if p.is_file():
            return p
    return None


def load_csv(name, dirs, **kw):
    """Baca CSV dari folder pertama yang memilikinya; None jika tidak ada atau rusak."""
    p = find_file(name, dirs)
    if p is None:
        return None
    try:
        return pd.read_csv(p, **kw)
    except Exception:
        return None


def confusion_errors(cm: pd.DataFrame):
    """Daftar (aktual, prediksi, jumlah) untuk semua sel di luar diagonal yang > 0."""
    out = []
    for a in cm.index:
        for b in cm.columns:
            if a != b and cm.loc[a, b] > 0:
                out.append((a, b, int(cm.loc[a, b])))
    return sorted(out, key=lambda t: -t[2])


def detection_summary(status_df: pd.DataFrame):
    """Dari akurasi_statis_per_status.csv: berapa citra uji yang tangannya terdeteksi."""
    d = status_df[status_df["Dataset"] == "ROI"].set_index("Status")["Jumlah citra"]
    n_det = int(d.get("detected", 0))
    n_fb = int(d.get("fallback_original", 0))
    total = n_det + n_fb
    return {"terdeteksi": n_det, "fallback": n_fb, "total": total,
            "persen": (n_det / total * 100) if total else float("nan")}


def lighting_gap(df: pd.DataFrame, col="Macro F1-score (%)"):
    """Selisih ROI - Tanpa ROI per kondisi + selisih absolut terbesar (poin persentase)."""
    pv = df.pivot(index="Kondisi", columns="Dataset", values=col)
    gap = pv["ROI"] - pv["Tanpa ROI"]
    return pv, gap, float(gap.abs().max())


def device_info():
    info = {"Prosesor": platform.processor() or platform.machine(),
            "Jumlah core logis": os.cpu_count(),
            "Sistem": platform.platform(),
            "Python": platform.python_version()}
    try:
        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("tot", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                        ("ex", ctypes.c_ulonglong)]
        ms = MS()
        ms.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        info["RAM total"] = f"{ms.tot / 2**30:.1f} GB"
    except Exception:
        pass
    try:
        import tensorflow as tf
        info["TensorFlow"] = tf.__version__
        info["GPU"] = "terdeteksi" if tf.config.list_physical_devices("GPU") else "tidak ada (CPU saja)"
    except Exception:
        pass
    try:
        import keras
        info["Keras"] = keras.__version__
    except Exception:
        pass
    return info