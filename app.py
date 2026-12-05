#!/usr/bin/env python3
"""Pengenalan alfabet ASL real-time: EfficientNetB0 Full image vs ROI MediaPipe Hands.

Pipeline disamakan dengan notebook training/evaluasi:
  - Input model : RGB, 224x224, float32 rentang 0-255 (normalisasi ada DI DALAM model)
  - ROI         : MediaPipe HandLandmarker (Tasks API, IMAGE mode, 1 tangan),
                  bbox persegi dari 21 landmark + padding 25%, replicate-padding di tepi
  - Fallback    : jika tangan tidak terdeteksi -> citra penuh (seperti 'fallback_original')
  - Kelas       : A-Z (indeks = urutan alfabet)

Mode interaktif:
  python app.py
  Tombol: M ganti mode | F toggle fallback | SPASI tambah huruf | B hapus | C kosongkan
          S simpan screenshot | Q keluar

Mode benchmark (menghasilkan fps_webcam_end_to_end.csv untuk notebook sel 12.10):
  python app.py --benchmark 300 --runs 3
  python app.py --benchmark 300 --runs 3 --video webcam_test.mp4
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import time
import urllib.request
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
IMG_SIZE = (224, 224)
ROI_PADDING = 0.25
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_FILES = {
    "ROI": "best_efficientnetb0.keras",
    "FULL": "best_efficientnetb0_noroi.keras",
}
CSV_NAME = {"ROI": "ROI", "FULL": "Tanpa ROI"}   # sama dengan label di notebook

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


# --------------------------------------------------------------------------- MediaPipe + ROI
def download_hand_model(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    print("Mengunduh hand_landmarker.task ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
    if tmp.stat().st_size <= 1_000_000:
        tmp.unlink()
        raise IOError("Unduhan hand_landmarker.task tidak lengkap.")
    tmp.replace(path)
    return path


def create_landmarker(path: Path, min_conf: float = 0.5):
    import mediapipe as mp
    path = download_hand_model(path)
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path.resolve())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(opts)


def square_bbox(landmarks, shape, padding=ROI_PADDING, min_side=24):
    """Sama dengan notebook: bbox persegi (x1,y1,x2,y2), boleh melewati batas citra."""
    if not landmarks or len(landmarks) != 21:
        return None
    h, w = shape[:2]
    pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=float)
    if not np.isfinite(pts).all():
        return None
    if pts[:, 0].min() < -w or pts[:, 0].max() > 2 * w or pts[:, 1].min() < -h or pts[:, 1].max() > 2 * h:
        return None
    (x0, y0), (x1_, y1_) = pts.min(axis=0), pts.max(axis=0)
    cx, cy = (x0 + x1_) / 2, (y0 + y1_) / 2
    side = max(int(math.ceil(max(x1_ - x0, y1_ - y0, min_side) * (1 + 2 * padding))), 2)
    bx, by = int(math.floor(cx - side / 2)), int(math.floor(cy - side / 2))
    return bx, by, bx + side, by + side


def crop_square_resize(rgb, bbox, size=IMG_SIZE):
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if cx1 >= cx2 or cy1 >= cy2:
        return None
    crop = rgb[cy1:cy2, cx1:cx2]
    pt, pb, pl, pr = max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w)
    if pt or pb or pl or pr:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    interp = cv2.INTER_AREA if crop.shape[0] > size[0] else cv2.INTER_LINEAR
    return cv2.resize(crop, size, interpolation=interp)


def full_image(rgb, fit="center"):
    """Masukan baseline. Dataset asli berbentuk persegi, jadi default: crop tengah persegi."""
    if fit == "center":
        h, w = rgb.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        rgb = rgb[y0:y0 + s, x0:x0 + s]
    return cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- Classifier
def resolve_model(mdir: Path, fname: str) -> Path:
    """Pakai versi .tflite (hasil ekspor di Colab) jika ada; jauh lebih cepat di CPU lemah."""
    tfl = mdir / fname.replace(".keras", ".tflite")
    return tfl if tfl.is_file() else mdir / fname


class Classifier:
    """Membungkus model Keras (.keras) atau TFLite (.tflite) dengan antarmuka yang sama."""

    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(f"Model tidak ditemukan: {path}")
        self.path = path
        self.is_tflite = path.suffix == ".tflite"
        if self.is_tflite:
            self._init_tflite(path)
        else:
            self._init_keras(path)
        self(np.zeros((*IMG_SIZE, 3), np.uint8))          # warm-up
        print(f"Model dimuat: {path.name} ({'TFLite' if self.is_tflite else 'Keras'})")

    def _init_keras(self, path):
        import tensorflow as tf
        self.tf = tf
        self.model = tf.keras.models.load_model(path, compile=False)
        assert self.model.output_shape[-1] == len(CLASSES), "Output model bukan 26 kelas"
        self._fn = tf.function(lambda x: self.model(x, training=False))

    def _init_tflite(self, path):
        threads = max(1, os.cpu_count() or 1)
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
            except Exception as e:
                raise ImportError("Interpreter TFLite tidak tersedia. Jalankan: "
                                  "pip install ai-edge-litert") from e
        self.interp = Interpreter(model_path=str(path), num_threads=threads)
        self.interp.allocate_tensors()
        self._in = self.interp.get_input_details()[0]
        self._out = self.interp.get_output_details()[0]
        assert self._out["shape"][-1] == len(CLASSES), "Output model bukan 26 kelas"

    def predict_proba(self, rgb224):
        """Probabilitas 26 kelas untuk satu gambar RGB 224x224 (nilai piksel 0-255)."""
        if self.is_tflite:
            self.interp.set_tensor(self._in["index"], rgb224[None].astype(self._in["dtype"]))
            self.interp.invoke()
            p = self.interp.get_tensor(self._out["index"])[0]
        else:
            x = self.tf.constant(rgb224[None].astype(np.float32))   # 0-255, tanpa normalisasi tambahan
            p = self._fn(x).numpy()[0]
        return np.asarray(p, dtype=np.float32)

    def __call__(self, rgb224):
        p = self.predict_proba(rgb224)
        i = int(p.argmax())
        return i, float(p[i])


# --------------------------------------------------------------------------- Pipeline satu frame
def process(frame_bgr, mode, clf, detector, fallback=True, fit="center"):
    """Return dict: label, conf, detected (None utk FULL), bbox, landmarks."""
    import mediapipe as mp
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    out = {"label": None, "conf": 0.0, "detected": None, "bbox": None, "landmarks": None}

    if mode == "FULL":
        idx, conf = clf(full_image(rgb, fit))
        out.update(label=CLASSES[idx], conf=conf)
        return out

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = detector.detect(mp_img)
    roi = None
    if res.hand_landmarks:
        lms = res.hand_landmarks[0]
        bbox = square_bbox(lms, rgb.shape)
        if bbox is not None:
            roi = crop_square_resize(rgb, bbox)
            if roi is not None:
                out.update(bbox=bbox, landmarks=lms)
    out["detected"] = roi is not None
    if roi is None and fallback:
        roi = full_image(rgb, fit)                       # = 'fallback_original' di notebook
    if roi is not None:
        idx, conf = clf(roi)
        out.update(label=CLASSES[idx], conf=conf)
    return out


# --------------------------------------------------------------------------- Tampilan
def draw(frame, res, mirror):
    """Gambar landmark + bbox. Jika mirror, koordinat dibalik agar cocok dengan tampilan."""
    h, w = frame.shape[:2]
    fx = (lambda x: w - 1 - x) if mirror else (lambda x: x)
    if res["landmarks"] is not None:
        pts = [(int(fx(lm.x * w)), int(lm.y * h)) for lm in res["landmarks"]]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 215, 250), 2)
        for p in pts:
            cv2.circle(frame, p, 3, (255, 75, 40), -1)
    if res["bbox"] is not None:
        x1, y1, x2, y2 = res["bbox"]
        xa, xb = sorted((int(fx(x1)), int(fx(x2))))
        cv2.rectangle(frame, (xa, y1), (xb, y2), (65, 255, 20), 2)


def put(frame, text, org, color=(255, 255, 255), scale=0.7):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- Sumber video
def open_source(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError("Sumber video/kamera tidak bisa dibuka (coba --camera 1).")
    return cap


# --------------------------------------------------------------------------- Mode interaktif
def run_interactive(args, clfs, detector):
    cap = open_source(args)
    mode = "ROI"
    fallback = args.fallback
    mirror = not args.no_mirror
    history = deque(maxlen=args.smooth)
    text, fps_hist, log = "", deque(maxlen=30), []
    shots = Path("snapshots")
    Path("logs").mkdir(exist_ok=True)

    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        res = process(frame, mode, clfs[mode], detector, fallback, args.full_fit)
        proc_ms = (time.perf_counter() - t0) * 1000

        usable = res["label"] is not None and res["conf"] >= args.conf
        history.append(res["label"] if usable else None)
        top = Counter(h for h in history if h).most_common(1)
        stable = top[0][0] if top and top[0][1] >= args.smooth // 2 + 1 else None

        view = cv2.flip(frame, 1) if mirror else frame
        draw(view, res, mirror)
        fps_hist.append(1.0 / max(time.perf_counter() - t0, 1e-6))
        fps = sum(fps_hist) / len(fps_hist)

        H = view.shape[0]
        put(view, f"Mode: {mode}  |  FPS: {fps:.1f}  |  Fallback: {'ON' if fallback else 'OFF'}", (10, 25), (255, 255, 0))
        shown = stable or "-"
        if stable in ("J", "Z"):
            shown += " (pose representatif)"
        put(view, f"Huruf: {shown}  ({res['conf']:.2f})", (10, 58), (0, 255, 0), 0.85)
        if mode == "ROI" and res["detected"] is False:
            put(view, "Tangan TIDAK terdeteksi" + (" -> fallback citra penuh" if fallback else ""), (10, 88), (0, 0, 255))
        put(view, f"Teks: {text}", (10, H - 15), scale=0.85)
        cv2.imshow("ASL Recognition (Q = keluar)", view)

        log.append([mode, f"{proc_ms:.2f}", "" if res["detected"] is None else int(res["detected"]),
                    res["label"] or "", f"{res['conf']:.4f}"])

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("m"):
            mode = "FULL" if mode == "ROI" else "ROI"
            history.clear()
        elif k == ord("f"):
            fallback = not fallback
            history.clear()
        elif k == ord(" ") and stable:
            text += stable
        elif k == ord("b"):
            text = text[:-1]
        elif k == ord("c"):
            text = ""
        elif k == ord("s"):
            shots.mkdir(exist_ok=True)
            cv2.imwrite(str(shots / f"{mode}_{int(time.time())}.png"), view)

    cap.release()
    cv2.destroyAllWindows()
    out = Path("logs") / f"session_{int(time.time())}.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "proses_ms", "hand_detected", "pred", "conf"])
        w.writerows(log)
    print("Log sesi:", out)


# --------------------------------------------------------------------------- Mode benchmark
def device_name():
    try:
        import tensorflow as tf
        g = tf.config.list_physical_devices("GPU")
        if g:
            return str(g)
    except Exception:
        pass
    return platform.processor() or platform.machine()


def run_benchmark(args, clfs, detector):
    """Satu baris CSV per run; kolom sesuai notebook: Dataset, 'FPS end-to-end', 'Latensi (ms)'."""
    rows = []
    for mode in ("FULL", "ROI"):
        for run in range(1, args.runs + 1):
            cap = open_source(args)
            ok, frame = cap.read()
            assert ok, "Tidak bisa membaca frame."
            res_str = f"{frame.shape[1]}x{frame.shape[0]}"
            for _ in range(10):                                    # warm-up
                process(frame, mode, clfs[mode], detector, args.fallback, args.full_fit)
                ok, frame = cap.read()
                if not ok:
                    break
            n, detected, times = 0, 0, []
            start = time.perf_counter()
            while n < args.benchmark:
                t = time.perf_counter()
                ok, frame = cap.read()                             # baca frame termasuk
                if not ok:
                    break
                r = process(frame, mode, clfs[mode], detector, args.fallback, args.full_fit)
                times.append(time.perf_counter() - t)
                detected += int(bool(r["detected"]))
                n += 1
            elapsed = time.perf_counter() - start
            cap.release()
            if n == 0:
                print(f"[{mode}] run {run}: tidak ada frame terbaca, dilewati")
                continue
            row = {
                "Dataset": CSV_NAME[mode], "Run": run, "Frame": n,
                "FPS end-to-end": n / elapsed,
                "Latensi (ms)": float(np.mean(times) * 1000),
                "Latensi P95 (ms)": float(np.percentile(times, 95) * 1000),
                "Deteksi (%)": detected / n * 100 if mode == "ROI" else "",
                "Resolusi input": res_str,
                "Perangkat": device_name(),
                "Sistem": platform.platform(),
            }
            rows.append(row)
            print(f"[{CSV_NAME[mode]:9s}] run {run}: {row['FPS end-to-end']:.2f} FPS | "
                  f"{row['Latensi (ms)']:.1f} ms | deteksi: {row['Deteksi (%)']}")
    if rows:
        out = Path(args.out)
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("Disimpan:", out)


# --------------------------------------------------------------------------- Main
def main():
    ap = argparse.ArgumentParser(description="ASL A-Z real-time: Full image vs ROI MediaPipe")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.60, help="ambang confidence untuk smoothing")
    ap.add_argument("--smooth", type=int, default=7, help="jumlah frame untuk voting")
    ap.add_argument("--no-mirror", action="store_true", help="tampilan tidak dicerminkan")
    ap.add_argument("--no-fallback", dest="fallback", action="store_false",
                    help="mode ROI: jangan prediksi jika tangan tidak terdeteksi")
    ap.add_argument("--full-fit", choices=["center", "squash"], default="center",
                    help="cara membuat masukan Full dari frame non-persegi")
    ap.add_argument("--benchmark", type=int, default=0, help="jumlah frame per run (0 = mode interaktif)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--video", default=None, help="pakai file video sebagai ganti webcam")
    ap.add_argument("--out", default="fps_webcam_end_to_end.csv")
    args = ap.parse_args()

    mdir = Path(args.models_dir)
    print("Memuat model ...")
    clfs = {m: Classifier(resolve_model(mdir, f)) for m, f in MODEL_FILES.items()}
    detector = create_landmarker(mdir / "hand_landmarker.task")
    try:
        if args.benchmark > 0:
            run_benchmark(args, clfs, detector)
        else:
            run_interactive(args, clfs, detector)
    finally:
        detector.close()


if __name__ == "__main__":
    main()