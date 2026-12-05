"""Pengenalan Alfabet ASL Real-Time: EfficientNetB0 + ROI MediaPipe vs EfficientNetB0 tanpa ROI.

Jalankan:  streamlit run streamlit_app.py
File ini memakai app.py dan helpers.py (harus satu folder).
Untuk pengukuran FPS RESMI di laporan tetap pakai `python app.py --benchmark ...`.
"""
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app import CLASSES, MODEL_FILES, Classifier, create_landmarker, draw, resolve_model
from evaluasi import render as render_evaluasi
from helpers import (CARD_CSS, AnalysisWorker, acc_text, agree_html, analyze, card_html, classify,
                     detect_hand, prepare_inputs, stable_label, top, top_k)

st.set_page_config(page_title="Pengenalan Alfabet ASL", page_icon="🤟", layout="wide")
st.markdown(CARD_CSS, unsafe_allow_html=True)

QUALITY = {"Ringan (320x240)": (320, 240), "Standar (640x480)": (640, 480),
           "Tajam (1280x720)": (1280, 720)}


# ------------------------------------------------------------------ resource
@st.cache_resource(show_spinner="Memuat model ...")
def load_classifier(models_dir: str, key: str):
    return Classifier(resolve_model(Path(models_dir), MODEL_FILES[key]))


@st.cache_resource(show_spinner="Memuat MediaPipe ...")
def load_detector(models_dir: str):
    return create_landmarker(Path(models_dir) / "hand_landmarker.task")


def load_test_metrics(models_dir: str):
    """Hasil evaluasi test set dari notebook (sel 12.2), disalin ke folder models/."""
    p = Path(models_dir) / "perbandingan_test_24_statis.csv"
    if not p.is_file():
        return {}
    df = pd.read_csv(p, index_col=0)
    out = {}
    for key, name in (("ROI", "ROI"), ("FULL", "Tanpa ROI")):
        if name in df.index:
            out[key] = {"acc": float(df.loc[name, "Accuracy (%)"]),
                        "f1": float(df.loc[name, "Macro F1-score (%)"])}
    return out


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Pengaturan")
    which = st.radio("Model yang dijalankan", ["Keduanya", "Hanya ROI", "Hanya tanpa ROI"],
                     help="Pilih satu model jika laptop terasa berat.")
    conf_th = st.slider("Ambang keyakinan", 0.0, 1.0, 0.60, 0.05,
                        help="Prediksi dengan keyakinan di bawah ini tidak ikut dihitung.")
    smooth = st.slider("Penstabilan (jumlah prediksi)", 1, 20, 3,
                       help="Huruf ditampilkan jika mayoritas prediksi terakhir sepakat. "
                            "Laptop lambat? Pakai 1-2.")
    mirror = st.checkbox("Tampilan cermin", True)
    overlay = st.checkbox("Tampilkan landmark & kotak tangan", True)
    quality = st.selectbox("Kualitas kamera", list(QUALITY), index=1)
    with st.expander("Lanjutan"):
        models_dir = st.text_input("Folder model", "models")
        hasil_dir = st.text_input("Folder hasil evaluasi", "hasil")
        cam_idx = st.number_input("Indeks kamera", 0, 5, 0)
        fps_cap = st.slider("Batas FPS video", 5, 30, 10,
                            help="Makin rendah, makin banyak CPU tersisa untuk model.")
        fallback = st.checkbox("Model ROI: pakai citra penuh jika tangan tidak terdeteksi", True)
        fit = st.selectbox("Masukan tanpa ROI dari frame", ["center", "squash"],
                           help="center = crop persegi di tengah (sesuai dataset persegi)")

use_roi, use_full = which != "Hanya tanpa ROI", which != "Hanya ROI"

st.title("Pengenalan Alfabet ASL Real-Time")
st.caption("EfficientNetB0 + ROI MediaPipe Hands  vs  EfficientNetB0 tanpa ROI (citra penuh)")
st.caption("Keyakinan = kepercayaan model pada frame saat ini, BUKAN akurasi. "
           "Akurasi uji adalah hasil evaluasi test set di notebook (data statis & seragam).")

try:
    clfs = {}
    if use_roi:
        clfs["ROI"] = load_classifier(models_dir, "ROI")
    if use_full:
        clfs["FULL"] = load_classifier(models_dir, "FULL")
    detector = load_detector(models_dir) if use_roi else None
except Exception as e:
    st.error(f"Gagal memuat model dari '{models_dir}': {e}")
    st.stop()

metrics = load_test_metrics(models_dir)
ACC = {k: acc_text(metrics.get(k)) for k in ("ROI", "FULL")}
TITLE = {"ROI": "EfficientNetB0 + ROI (MediaPipe)", "FULL": "EfficientNetB0 tanpa ROI"}

tab_live, tab_img, tab_eval = st.tabs(["Kamera langsung", "Uji gambar", "Hasil evaluasi"])


# ------------------------------------------------------------------ tab: hasil evaluasi
with tab_eval:
    try:
        render_evaluasi(hasil_dir, models_dir)
    except Exception as e:                      # jangan sampai tab ini mematikan aplikasi
        st.error(f"Gagal menampilkan hasil evaluasi: {e}")


# ------------------------------------------------------------------ tab: uji gambar
# (diisi lebih dulu, karena loop kamera di bawah berjalan terus)
with tab_img:
    st.write("Unggah foto tangan (misalnya gambar dari dataset) untuk menguji kedua model.")
    up = st.file_uploader("Pilih gambar", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if up is not None:
        img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Gambar tidak bisa dibaca.")
        else:
            res = analyze(img, clfs, detector, use_roi, use_full, fallback, fit)
            view = img.copy()
            if overlay:
                draw(view, {"landmarks": res["lms"], "bbox": res["bbox"]}, False)
            c0, c1, c2 = st.columns([2, 2, 2])
            c0.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), caption="Gambar yang diunggah",
                     use_container_width=True)
            for col, key, r in ((c1, "ROI", res["roi"]), (c2, "FULL", res["full"])):
                if key not in clfs:
                    continue
                if r is None:
                    col.markdown(card_html(TITLE[key], None, 0.0, "Tangan tidak terdeteksi", ACC[key]),
                                 unsafe_allow_html=True)
                    continue
                lab, conf = top(r["probs"])
                if key == "ROI":
                    status = "Tangan terdeteksi (ROI)" if res["detected"] else \
                        "Tangan tidak terdeteksi → citra penuh"
                else:
                    status = "Citra penuh"
                col.markdown(card_html(TITLE[key], lab, conf, status, ACC[key]),
                             unsafe_allow_html=True)
                for l, p in top_k(r["probs"], 3):
                    col.progress(min(max(p, 0.0), 1.0), text=f"{l} — {p*100:.1f}%")
                col.image(r["input"], caption="Masukan yang dikirim ke model", width=140)


# ------------------------------------------------------------------ tab: kamera langsung
with tab_live:
    on = st.toggle("Nyalakan kamera", value=False)
    col_v, col_c = st.columns([3, 2])
    video_ph = col_v.empty()
    info_ph = col_v.empty()
    ph = {}
    if use_roi:
        ph["ROI"] = col_c.empty()
    if use_full:
        ph["FULL"] = col_c.empty()
    agree_ph = col_c.empty()
    col_c.markdown("**Area tangan yang dikirim ke model**")
    tcols = col_c.columns(2)
    thumb = {"ROI": tcols[0].empty(), "FULL": tcols[1].empty()}

    def status_text(key, res):
        if key == "FULL":
            return "Citra penuh"
        if res["detected"]:
            return "Tangan terdeteksi (ROI)"
        return "Tangan tidak terdeteksi → citra penuh" if fallback else "Tangan tidak terdeteksi"

    for k, p in ph.items():
        p.markdown(card_html(TITLE[k], None, 0.0, "Nyalakan kamera untuk memulai", ACC[k]),
                   unsafe_allow_html=True)
    if not on:
        video_ph.info("Aktifkan **Nyalakan kamera**, lalu peragakan huruf ASL di depan kamera.")
    else:
        w, h = QUALITY[quality]
        cap = cv2.VideoCapture(int(cam_idx))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if not cap.isOpened():
            st.error("Kamera tidak bisa dibuka. Coba ganti indeks kamera di Lanjutan.")
            st.stop()

        hist = {"ROI": deque(maxlen=smooth), "FULL": deque(maxlen=smooth)}
        ema = {"all": None, "roi": None, "full": None, "gap": None, "det": None}
        last, last_seq, last_t, last_html = None, 0, time.perf_counter(), {}
        det_total = det_ok = 0

        def upd(key, val):
            ema[key] = val if ema[key] is None else 0.8 * ema[key] + 0.2 * val

        def set_card(key, html):
            if last_html.get(key) != html:            # hanya gambar ulang jika berubah
                last_html[key] = html
                target = agree_ph if key == "agree" else ph[key]
                target.markdown(html, unsafe_allow_html=True)

        # Deteksi tangan (cepat) jalan tiap frame di sini -> kotak & landmark mengikuti tangan.
        # Inferensi model (lambat) jalan di thread terpisah -> huruf diperbarui saat siap.
        worker = AnalysisWorker(lambda p: classify(p, clfs))
        worker.start()
        try:
            while True:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    st.warning("Gagal membaca frame dari kamera.")
                    break
                if worker.error:
                    st.error(f"Analisis gagal: {worker.error}")
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hand = None
                if use_roi:
                    td = time.perf_counter()
                    hand = detect_hand(rgb, detector)
                    upd("det", time.perf_counter() - td)
                    det_total += 1
                    det_ok += int(hand is not None)
                worker.submit(prepare_inputs(rgb, hand, use_roi, use_full, fallback, fit))
                res, seq = worker.latest()

                if res is not None and seq != last_seq:      # ada hasil prediksi baru
                    last = res
                    now = time.perf_counter()
                    upd("gap", now - last_t)
                    last_t, last_seq = now, seq
                    if use_roi:
                        upd("roi", res["t_roi"])
                    if use_full:
                        upd("full", res["t_full"])
                    letters = {}
                    for key in ("ROI", "FULL"):
                        if key not in clfs:
                            continue
                        r = res["roi"] if key == "ROI" else res["full"]
                        lab, conf = top(r["probs"]) if r else (None, 0.0)
                        hist[key].append(lab if lab and conf >= conf_th else None)
                        letters[key] = stable_label(hist[key], smooth)
                        set_card(key, card_html(TITLE[key], letters[key], conf,
                                                status_text(key, res), ACC[key]))
                        if r:
                            thumb[key].image(r["input"], caption="ROI" if key == "ROI"
                                             else "Tanpa ROI", use_container_width=True)
                        else:
                            thumb[key].empty()
                    if use_roi and use_full:
                        set_card("agree", agree_html(letters.get("ROI"), letters.get("FULL")))

                view = cv2.flip(frame, 1) if mirror else frame.copy()
                if overlay and hand:
                    draw(view, {"landmarks": hand["lms"], "bbox": hand["bbox"]}, mirror)
                if use_roi and hand is None:
                    cv2.putText(view, "Tangan tidak terdeteksi", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
                video_ph.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), use_container_width=True)

                spare = 1.0 / fps_cap - (time.perf_counter() - t0)
                if spare > 0:
                    time.sleep(spare)                         # sisakan CPU untuk model
                upd("all", time.perf_counter() - t0)
                parts = [f"FPS video: {1/ema['all']:.1f}"]
                if use_roi and ema["det"]:
                    parts.append(f"Deteksi tangan: {ema['det']*1000:.0f} ms "
                                 f"(terdeteksi {det_ok/det_total*100:.0f}% dari {det_total} frame)")
                if ema["gap"]:
                    parts.append(f"Huruf diperbarui tiap {ema['gap']:.1f} dtk")
                if use_roi and ema["roi"]:
                    parts.append(f"Model ROI: {ema['roi']*1000:.0f} ms")
                if use_full and ema["full"]:
                    parts.append(f"Model tanpa ROI: {ema['full']*1000:.0f} ms")
                info_ph.caption("  |  ".join(parts))
        finally:
            worker.stop()
            worker.join(timeout=30)       # tunggu prediksi yang sedang jalan selesai
            cap.release()