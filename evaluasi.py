"""Tab 'Hasil evaluasi': menampilkan hasil notebook (accuracy, Macro-F1, confusion matrix,
robustness, deteksi tangan, analisis kesalahan, FPS). Semua angka DIBACA dari file, tidak dihitung ulang.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Rectangle

from eval_data import (confusion_errors, detection_summary, device_info, find_file, lighting_gap,
                       load_csv)

NAMA = {"ROI": "EfficientNetB0 + ROI", "Tanpa ROI": "EfficientNetB0 tanpa ROI"}
COL = {"ROI": "#E8590C", "Tanpa ROI": "#1C7ED6"}
REQUIRED = ["perbandingan_test_24_statis.csv", "perbandingan_test.csv", "cm_statis_roi.csv",
            "cm_statis_noroi.csv", "f1_per_kelas.csv", "robustness_pencahayaan.csv",
            "perbandingan_pose_J_Z.csv", "akurasi_statis_per_status.csv",
            "perbandingan_berpasangan.csv", "kesalahan_prediksi.csv"]


def pct(x, nd=2):
    return f"{float(x):.{nd}f}%".replace(".", ",")


def fig_cm(cm: pd.DataFrame, title: str):
    arr = cm.values.astype(float)
    norm = arr / arr.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(norm, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(cm.shape[1]))
    ax.set_xticklabels(cm.columns, fontsize=8)
    ax.set_yticks(range(cm.shape[0]))
    ax.set_yticklabels(cm.index, fontsize=8)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual (24 huruf statis)")
    ax.set_title(title)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = int(arr[i, j])
            if v <= 0:
                continue
            off = cm.index[i] != cm.columns[j]
            if off:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="red", lw=2))
            ax.text(j, i, str(v), ha="center", va="center", fontsize=6.5,
                    color="red" if off else ("white" if norm[i, j] > .5 else "black"),
                    fontweight="bold" if off else "normal")
    fig.tight_layout()
    return fig


def fig_grouped(labels, series: dict, ylabel, title, ylim=(99, 100.1)):
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.45), 3.8))
    for k, (name, vals) in enumerate(series.items()):
        ax.bar(x + (k - .5) * w, vals, w, label=NAMA.get(name, name), color=COL.get(name))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def render(hasil_dir="hasil", models_dir="models"):
    dirs = [Path(hasil_dir), Path(models_dir)]
    st.caption("Semua angka dan gambar di tab ini dibaca dari file hasil notebook "
               f"(folder `{hasil_dir}`). Aplikasi tidak menghitung ulang apa pun.")
    missing = [n for n in REQUIRED if find_file(n, dirs) is None]
    if missing:
        st.warning("File belum ditemukan, bagian terkait dilewati: " + ", ".join(missing))

    # ------------------------------------------------------------ dataset
    st.subheader("1. Dataset dan pembagian data")
    st.markdown(
        "| Item | Keterangan (dari notebook) |\n|---|---|\n"
        "| Nama / sumber | ASL Alphabet, Kaggle `grassknoted/asl-alphabet` |\n"
        "| Jumlah awal | 87.000 citra RGB 200×200, 29 kelas (3.000 per kelas) |\n"
        "| Dipakai | 26 kelas A–Z = 78.000 citra (kelas space, delete, nothing dibuang) |\n"
        "| Pembagian | stratified 70:15:15, `random_state` 42 → 54.600 latih / 11.700 validasi / 11.700 uji |\n"
        "| Evaluasi utama | 24 huruf statis = 10.800 citra uji (450 per huruf) |\n"
        "| Tambahan | J dan Z = 900 citra uji, dilaporkan sebagai **pose representatif**, "
        "bukan pengenalan gerakan |")

    # ------------------------------------------------------------ ringkasan
    st.subheader("2. Ringkasan kinerja (24 huruf statis)")
    d24 = load_csv("perbandingan_test_24_statis.csv", dirs, index_col=0)
    if d24 is not None:
        cols = st.columns(2)
        for col, name in zip(cols, ("ROI", "Tanpa ROI")):
            if name not in d24.index:
                continue
            r = d24.loc[name]
            col.markdown(f"**{NAMA[name]}**")
            col.metric("Accuracy", pct(r["Accuracy (%)"]))
            col.metric("Macro-F1", pct(r["Macro F1-score (%)"]))
            col.metric("Prediksi salah",
                       f"{int(r['Prediksi salah'])} dari {int(r['Jumlah citra']):,}".replace(",", "."))
    d26 = load_csv("perbandingan_test.csv", dirs, index_col=0)
    if d26 is not None:
        with st.expander("Hasil 26 kelas (J dan Z ikut dihitung)"):
            st.dataframe(d26.round(4), use_container_width=True)
    jz = load_csv("perbandingan_pose_J_Z.csv", dirs, index_col=0)
    if jz is not None:
        with st.expander("J dan Z sebagai pose representatif (tambahan)"):
            st.dataframe(jz.round(4), use_container_width=True)
            st.caption("J dan Z pada ASL adalah gerakan. Sistem ini hanya mengklasifikasi satu citra "
                       "diam, jadi hasil di atas adalah pengenalan pose, bukan gerakan dinamis.")

    # ------------------------------------------------------------ signifikansi
    st.subheader("3. Apakah selisih kedua model bermakna?")
    pr = load_csv("perbandingan_berpasangan.csv", dirs)
    if pr is not None:
        st.dataframe(pr.round(4), use_container_width=True, hide_index=True)
        row = pr[pr["Subset"] == "Semua test"]
        if not row.empty:
            p = float(row["McNemar p (eksak)"].iloc[0])
            a, b = int(row["Hanya ROI benar"].iloc[0]), int(row["Hanya Non-ROI benar"].iloc[0])
            if p >= 0.05:
                st.info(f"Hanya ROI benar: {a} citra; hanya tanpa ROI benar: {b} citra. "
                        f"Uji McNemar eksak p = {p:.3g} (≥ 0,05), jadi selisih akurasi **tidak "
                        "signifikan secara statistik** pada test set ini.")
            else:
                st.info(f"Hanya ROI benar: {a} citra; hanya tanpa ROI benar: {b} citra. "
                        f"Uji McNemar eksak p = {p:.3g} (< 0,05): selisihnya signifikan.")

    # ------------------------------------------------------------ confusion matrix
    st.subheader("4. Confusion matrix")
    pilih = st.radio("Model", ["ROI", "Tanpa ROI"], horizontal=True, key="cm_model")
    cm = load_csv("cm_statis_roi.csv" if pilih == "ROI" else "cm_statis_noroi.csv", dirs, index_col=0)
    if cm is not None:
        show(fig_cm(cm, f"Confusion matrix: {NAMA[pilih]}"))
        errs = confusion_errors(cm)
        if errs:
            st.markdown("**Kesalahan:** " + ", ".join(f"{a} → {b} ({n}×)" for a, b, n in errs))
        else:
            st.success("Tidak ada kesalahan prediksi pada 24 huruf statis.")
        st.caption("Baris = huruf sebenarnya, kolom = huruf yang diprediksi. Sel merah = salah tebak. "
                   "Warna menunjukkan proporsi per baris.")

    # ------------------------------------------------------------ F1 per huruf
    st.subheader("5. Macro-F1 per huruf")
    f1 = load_csv("f1_per_kelas.csv", dirs, index_col=0)
    if f1 is not None:
        show(fig_grouped(list(f1.index), {"ROI": f1["ROI"].values, "Tanpa ROI": f1["Tanpa ROI"].values},
                         "F1-score (%)", "F1-score per huruf (sumbu y dipotong di 99%)"))
        less = f1[f1.min(axis=1) < 100]
        if len(less):
            st.markdown("Huruf dengan F1 di bawah 100%:")
            st.dataframe(less.round(4), use_container_width=True)
        st.caption("Sumbu vertikal dimulai dari 99% agar selisih kecil terlihat. "
                   "J dan Z termasuk (pose representatif).")

    # ------------------------------------------------------------ robustness
    st.subheader("6. Robustness")
    st.markdown("**Pencahayaan**")
    rb = load_csv("robustness_pencahayaan.csv", dirs)
    if rb is not None:
        show_cols = [c for c in ["Kondisi", "Dataset", "Jumlah citra", "Accuracy (%)",
                                 "Macro F1-score (%)", "Deteksi MediaPipe (%)",
                                 "Penurunan Macro F1-score (%) (poin persentase)"] if c in rb.columns]
        st.dataframe(rb[show_cols].round(4), use_container_width=True, hide_index=True)
        pv, gap, mx = lighting_gap(rb)
        order = [k for k in ["Standar", "Redup", "Terang"] if k in pv.index] or list(pv.index)
        show(fig_grouped(order, {"ROI": pv.loc[order, "ROI"].values,
                                 "Tanpa ROI": pv.loc[order, "Tanpa ROI"].values},
                         "Macro-F1 (%)", "Ketahanan terhadap perubahan pencahayaan (sumbu y dipotong di 99%)"))
        if mx < 0.5:
            st.info(f"Selisih Macro-F1 antar model paling besar {mx:.2f} poin persentase "
                    "(hanya beberapa citra). Pada pengujian pencahayaan ini kedua model "
                    "**praktis sama**, jadi belum ada bukti keunggulan salah satunya.")
        else:
            st.info(f"Selisih Macro-F1 antar model paling besar {mx:.2f} poin persentase.")
        st.caption("Pencahayaan disimulasikan pada subset citra uji, bukan rekaman kondisi nyata.")
    st.markdown("**Latar belakang kompleks**")
    lb = load_csv("robustness_latar_belakang.csv", dirs)
    if lb is not None:
        st.dataframe(lb.round(4), use_container_width=True, hide_index=True)
    else:
        st.info("Belum tersedia. Butuh foto berpasangan di `external_test/Standar` dan "
                "`external_test/Kompleks` (24 huruf statis), lalu jalankan sel 12.9 di notebook "
                "dan salin `robustness_latar_belakang.csv` ke folder hasil.")

    # ------------------------------------------------------------ deteksi tangan
    st.subheader("7. Deteksi tangan MediaPipe")
    stt = load_csv("akurasi_statis_per_status.csv", dirs)
    if stt is not None:
        ds = detection_summary(stt)
        c1, c2 = st.columns(2)
        c1.metric("Tangan terdeteksi (uji 24 huruf)",
                  f"{pct(ds['persen'], 1)}", f"{ds['terdeteksi']:,} dari {ds['total']:,} citra".replace(",", "."))
        c2.metric("Tidak terdeteksi → fallback citra penuh",
                  f"{pct(100 - ds['persen'], 1)}", f"{ds['fallback']:,} citra".replace(",", "."),
                  delta_color="off")
        st.dataframe(stt.round(4), use_container_width=True, hide_index=True)
        st.caption("Status 'fallback_original' = MediaPipe tidak menemukan tangan, sehingga model ROI "
                   "memakai citra penuh. Ini bagian dari analisis kegagalan deteksi tangan.")
    det_cls = load_csv("tabel_deteksi_per_kelas.csv", dirs)
    if det_cls is not None:
        with st.expander("Keberhasilan deteksi per huruf"):
            st.dataframe(det_cls, use_container_width=True)

    # ------------------------------------------------------------ analisis kesalahan
    st.subheader("8. Analisis kesalahan prediksi")
    ks = load_csv("kesalahan_prediksi.csv", dirs)
    if ks is not None:
        cols = [c for c in ["label", "status", "roi_pred", "roi_confidence", "noroi_pred",
                            "noroi_confidence"] if c in ks.columns]
        n_roi = int((~ks["roi_benar"]).sum()) if "roi_benar" in ks else None
        n_non = int((~ks["noroi_benar"]).sum()) if "noroi_benar" in ks else None
        if n_roi is not None:
            st.markdown(f"Gambar yang salah ditebak: model ROI **{n_roi}**, model tanpa ROI **{n_non}** "
                        f"(daftar memuat {len(ks)} gambar).")
        st.dataframe(ks[cols].round(4), use_container_width=True, hide_index=True)
    img = find_file("contoh_kesalahan.png", dirs)
    if img:
        st.image(str(img), caption="Contoh gambar yang salah ditebak (dari notebook)")

    # ------------------------------------------------------------ training
    st.subheader("9. Kurva training dan generalization gap")
    img = find_file("kurva_train_validation.png", dirs)
    if img:
        st.image(str(img), caption="Kurva accuracy dan loss (train vs validation)")
    gg = load_csv("generalization_gap.csv", dirs, index_col=0)
    if gg is not None:
        st.dataframe(gg.round(4), use_container_width=True)

    # ------------------------------------------------------------ FPS
    st.subheader("10. Efisiensi (FPS) dan perangkat uji")
    st.markdown("**Perangkat yang menjalankan aplikasi ini**")
    st.table(pd.DataFrame(device_info().items(), columns=["Item", "Nilai"]).set_index("Item"))
    shown = False
    for fname, title in (("fps_webcam_end_to_end.csv", "FPS end-to-end (webcam / benchmark app.py)"),
                         ("fps_replay.csv", "FPS replay video")):
        f = load_csv(fname, dirs)
        if f is not None:
            shown = True
            st.markdown(f"**{title}**")
            st.dataframe(f.round(3), use_container_width=True, hide_index=True)
            num = [c for c in f.columns if c in ("FPS end-to-end", "Latensi (ms)", "FPS pipeline",
                                                 "Rata-rata latensi (ms)")]
            if num and "Dataset" in f.columns:
                st.dataframe(f.groupby("Dataset")[num].agg(["mean", "std"]).round(3),
                             use_container_width=True)
    if not shown:
        st.info("Belum tersedia. Jalankan `python app.py --benchmark 30 --runs 3` di laptop ini, lalu "
                "salin `fps_webcam_end_to_end.csv` ke folder hasil. FPS harus diukur di perangkat yang "
                "sama dengan pengujian lainnya.")

    # ------------------------------------------------------------ keterbatasan
    st.subheader("11. Catatan keterbatasan")
    st.markdown(
        "- Akurasi mendekati 100% pada satu dataset sumber dengan pembagian acak per citra. Citra yang "
        "mirip bisa terdapat di data latih dan uji, jadi angka ini tidak otomatis berlaku di webcam.\n"
        "- Perbedaan kedua model pada test set sangat kecil (lihat bagian 3). Perbandingan yang lebih "
        "bermakna butuh data berlatar kompleks (bagian 6) dan pengujian webcam langsung.\n"
        "- Pencahayaan pada bagian 6 disimulasikan, bukan kondisi nyata.\n"
        "- J dan Z dievaluasi sebagai pose representatif, bukan gerakan.")