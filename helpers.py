"""Fungsi pendukung antarmuka Streamlit (tanpa import streamlit, supaya mudah diuji)."""
import threading
import time
from collections import Counter

import cv2
import numpy as np

from app import CLASSES, crop_square_resize, full_image, square_bbox

CARD_CSS = """
<style>
.card{border:2px solid #F4A261;background:#FFF4E6;border-radius:16px;padding:12px 10px;
      text-align:center;margin-bottom:10px}
.card .ttl{font-size:14px;font-weight:600;color:#7A4B1E}
.card .big{font-size:80px;font-weight:800;line-height:1.05;color:#E8590C}
.card .sub{font-size:13px;color:#7A4B1E}
.card .bar{height:8px;border-radius:4px;background:#F1D9BF;margin:6px 16px}
.card .bar>div{height:8px;border-radius:4px;background:#E8590C}
.card .acc{font-size:12px;color:#7A4B1E;margin-top:6px;border-top:1px dashed #F4A261;padding-top:6px}
.badge{border-radius:10px;padding:8px 12px;font-size:14px;margin-bottom:8px;background:#EEF2F7;color:#233}
.badge.ok{background:#E3F6E8;color:#14532D}.badge.diff{background:#FFF1CC;color:#7A4B00}
</style>
"""


def top(probs):
    i = int(np.argmax(probs))
    return CLASSES[i], float(probs[i])


def top_k(probs, k=3):
    idx = np.argsort(probs)[::-1][:k]
    return [(CLASSES[i], float(probs[i])) for i in idx]


def stable_label(hist, n):
    t = Counter(h for h in hist if h).most_common(1)
    return t[0][0] if t and t[0][1] >= n // 2 + 1 else None


def acc_text(m):
    if not m:
        return "Akurasi uji: belum tersedia (lihat folder models)"
    return f"Akurasi uji (24 huruf statis): {m['acc']:.2f}% &middot; Macro-F1: {m['f1']:.2f}%"


def card_html(title, letter, conf, status, acc):
    shown = letter or "&ndash;"
    note = "pose representatif (bukan gerakan)" if letter in ("J", "Z") else status
    return (f"<div class='card'><div class='ttl'>{title}</div><div class='big'>{shown}</div>"
            f"<div class='sub'>Keyakinan frame ini: <b>{conf*100:.1f}%</b></div>"
            f"<div class='bar'><div style='width:{min(max(conf,0),1)*100:.0f}%'></div></div>"
            f"<div class='sub'>{note}</div><div class='acc'>{acc}</div></div>")


def agree_html(a, b):
    if a and b:
        if a == b:
            return f"<div class='badge ok'>Kedua model sepakat: <b>{a}</b></div>"
        return f"<div class='badge diff'>Berbeda &mdash; ROI: <b>{a}</b>, tanpa ROI: <b>{b}</b></div>"
    return "<div class='badge'>Menunggu pose yang stabil ...</div>"


def detect_hand(rgb, detector):
    """Deteksi tangan (cepat, ~0,1 dtk). Return dict bbox/lms/crop, atau None jika tidak ada."""
    import mediapipe as mp
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                   data=np.ascontiguousarray(rgb)))
    if not res.hand_landmarks:
        return None
    lms = res.hand_landmarks[0]
    bb = square_bbox(lms, rgb.shape)
    if bb is None:
        return None
    crop = crop_square_resize(rgb, bb)
    return None if crop is None else {"bbox": bb, "lms": lms, "crop": crop}


def prepare_inputs(rgb, hand, use_roi, use_full, fallback=True, fit="center"):
    """Siapkan masukan 224x224 untuk tiap model (belum ada inferensi)."""
    roi_in = None
    if use_roi:
        roi_in = hand["crop"] if hand else (full_image(rgb, fit) if fallback else None)
    return {"roi_in": roi_in,
            "full_in": full_image(rgb, fit) if use_full else None,
            "detected": (hand is not None) if use_roi else None}


def classify(p, clfs):
    """Bagian lambat: jalankan model. Dipanggil dari thread terpisah pada kamera langsung."""
    out = {"roi": None, "full": None, "detected": p["detected"], "t_roi": 0.0, "t_full": 0.0}
    if p["roi_in"] is not None:
        t = time.perf_counter()
        out["roi"] = {"probs": clfs["ROI"].predict_proba(p["roi_in"]), "input": p["roi_in"]}
        out["t_roi"] = time.perf_counter() - t
    if p["full_in"] is not None:
        t = time.perf_counter()
        out["full"] = {"probs": clfs["FULL"].predict_proba(p["full_in"]), "input": p["full_in"]}
        out["t_full"] = time.perf_counter() - t
    return out


def analyze(frame_bgr, clfs, detector, use_roi, use_full, fallback=True, fit="center"):
    """Satu gambar -> hasil kedua model (dipakai tab Uji gambar). Pipeline sama dengan app.py."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    hand = detect_hand(rgb, detector) if use_roi else None
    out = classify(prepare_inputs(rgb, hand, use_roi, use_full, fallback, fit), clfs)
    out["bbox"], out["lms"] = (hand["bbox"], hand["lms"]) if hand else (None, None)
    return out


class AnalysisWorker(threading.Thread):
    """Menjalankan analisis (deteksi tangan + model) di thread terpisah.

    Loop video tetap lancar walaupun satu prediksi butuh waktu lama (laptop lemah):
    loop hanya menyerahkan frame terbaru dan membaca hasil terakhir yang sudah siap.
    """

    def __init__(self, fn):
        super().__init__(daemon=True)
        self.fn = fn
        self._cv = threading.Condition()
        self._frame, self._result, self._seq = None, None, 0
        self._stop_flag, self.error = False, None

    def submit(self, frame):
        with self._cv:
            self._frame = frame            # frame lama yang belum diproses otomatis diganti
            self._cv.notify()

    def latest(self):
        with self._cv:
            return self._result, self._seq

    def stop(self):
        with self._cv:
            self._stop_flag = True
            self._cv.notify()

    def run(self):
        while True:
            with self._cv:
                while self._frame is None and not self._stop_flag:
                    self._cv.wait()
                if self._stop_flag:
                    return
                frame, self._frame = self._frame, None
            try:
                res = self.fn(frame)
            except Exception as e:         # jangan matikan diam-diam: laporkan ke loop utama
                self.error = e
                return
            with self._cv:
                self._result, self._seq = res, self._seq + 1