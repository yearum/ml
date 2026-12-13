import hashlib
import re

import pandas as pd
import streamlit as st

from crud_data import (
    buat_baris_lengkap_untuk_df,
    render_editor_crud_lengkap,
    render_form_tambah_data_sidebar,
    tabel_perbandingan_sebelum_sesudah,
)
from image_processor import (
    FITUR_GAMBAR,
    apakah_dataset_fitur_gambar,
    baca_gambar,
    buat_bar_warna_dominan,
    buat_dataset_gambar,
    buat_visualisasi_gambar,
    ekstrak_statistik_gambar,
    segmentasi_warna_kmeans,
)
from local_dataset_qa import (
    jawab_pertanyaan_dataset,
    pilih_model_otomatis,
    tentukan_intent,
)
from models import DAFTAR_MODEL
from models.perceptron import buat_gambar_perceptron
from split_evaluasi import (
    SKENARIO_SPLIT,
    ambil_daftar_fitur,
    bagi_dan_latih,
    buat_target_cluster_otomatis,
    pilih_target_otomatis,
    pisahkan_tipe_fitur,
    prediksi_data_baru,
    validasi_target_untuk_model,
)

st.set_page_config(
    page_title="WEB MACHINE LEARNING",
    page_icon="🤖",
    layout="wide",
)

AUTO_OPTION = "Auto-Router (Otomatis)"
PILIHAN_MODEL = [AUTO_OPTION] + DAFTAR_MODEL


def inisialisasi_state():
    """Menyiapkan seluruh variabel session_state yang dibutuhkan aplikasi."""
    defaults = {
        "messages": [],
        "df": None,
        "df_name": None,
        "df_sig": None,
        "target_col": None,
        "target_alasan": "",
        "model_pilihan": AUTO_OPTION,
        "hasil_evaluasi": None,
        "eval_key": None,
        "crud_laporan": None,
        "last_file_sig": None,
        "last_img_sig": None,
        "gambar_terakhir": None,
        "pred_saved_flags": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if not st.session_state.messages:
        st.session_state.messages.append({
            "role": "assistant",
            "tipe": "teks",
            "content": (
                "Selamat datang di **WEB MACHINE LEARNING** (100% Lokal Python tanpa LLM eksternal).\n\n"
                "Anda dapat:\n"
                "1. Unggah dataset `.csv` / `.xlsx` lewat tombol **`+ upload file`** di bawah.\n"
                "2. Pilih model di dropdown **`Model Learning`** atau gunakan **`Auto-Router (Otomatis)`**.\n"
                "3. Ketik pertanyaan tentang dataset (mis. *'berapa rata-rata setiap kolom'*, *'cek missing values'*, *'tampilkan 5 baris teratas'*), "
                "perintah training (mis. *'latih model KNN'*), atau langsung ketik nilai fitur untuk prediksi (mis. `5.1 3.5 1.4 0.2`).\n"
                "4. Unggah gambar di tombol **`IMG`** untuk analisis warna RGB/HSV, segmentasi K-Means, dan klasifikasi gambar."
            ),
        })


def muat_dataset(df, nama, sig):
    """Menyimpan dataset baru ke session state dan memilih kolom target secara otomatis."""
    target_auto, alasan = pilih_target_otomatis(df, st.session_state.get("model_pilihan", AUTO_OPTION))
    st.session_state.df = df.reset_index(drop=True)
    st.session_state.df_name = nama
    st.session_state.df_sig = sig
    st.session_state.target_col = target_auto
    st.session_state.target_alasan = alasan
    st.session_state.hasil_evaluasi = None
    st.session_state.eval_key = None
    st.session_state.crud_laporan = None


def baca_file_dataset(uploaded_file):
    """Membaca file upload CSV atau Excel (.csv, .xlsx, .xls) menjadi DataFrame."""
    nama = uploaded_file.name.lower()
    if nama.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        if df.shape[1] == 1:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, sep=None, engine="python")
    elif nama.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError("Format file tidak didukung. Gunakan .csv, .xlsx, atau .xls.")

    if df.empty:
        raise ValueError("Dataset yang diunggah kosong.")
    return df


def perbarui_evaluasi_aktif(nama_model_spesifik=None, varian_nb="otomatis"):
    """Melatih dan mengevaluasi model pada 3 skenario split jika cache belum cocok."""
    df = st.session_state.df
    target = st.session_state.target_col
    if df is None:
        raise ValueError("Belum ada dataset yang dimuat.")

    if nama_model_spesifik is None:
        pilihan = st.session_state.model_pilihan
        if pilihan == AUTO_OPTION:
            nama_model_spesifik = pilih_model_otomatis("", df, target)["model"]
        else:
            nama_model_spesifik = pilihan

    key = (st.session_state.df_sig, target, nama_model_spesifik, varian_nb)
    if st.session_state.eval_key != key or st.session_state.hasil_evaluasi is None:
        hasil = bagi_dan_latih(df, target, nama_model_spesifik, varian_nb=varian_nb)
        st.session_state.hasil_evaluasi = hasil
        st.session_state.eval_key = key
    return st.session_state.hasil_evaluasi


def simpan_baris_dan_latih_ulang(input_fitur, nilai_prediksi, sumber="crud"):
    """Menambahkan baris baru ke dataset aktif, lalu mengevaluasi ulang 3 skenario split."""
    df_lama = st.session_state.df
    target = st.session_state.target_col
    hasil_lama = st.session_state.hasil_evaluasi

    model_aktif = (
        hasil_lama["nama_model"]
        if hasil_lama is not None
        else (
            pilih_model_otomatis("", df_lama, target)["model"]
            if st.session_state.model_pilihan == AUTO_OPTION
            else st.session_state.model_pilihan
        )
    )

    baris_baru = buat_baris_lengkap_untuk_df(df_lama, target, input_fitur, nilai_prediksi)
    df_baru = pd.concat([df_lama, baris_baru], ignore_index=True)

    # Perbarui dataset dan signature agar cache evaluasi diperbarui
    st.session_state.df = df_baru
    st.session_state.df_sig = f"{st.session_state.df_name}-{len(df_baru)}-{hash(tuple(df_baru.iloc[-1].astype(str)))}"
    st.session_state.eval_key = None

    hasil_baru = bagi_dan_latih(df_baru, target, model_aktif)
    st.session_state.hasil_evaluasi = hasil_baru
    st.session_state.eval_key = (st.session_state.df_sig, target, model_aktif, "otomatis")

    tabel_banding = None
    if hasil_lama is not None and hasil_lama["kolom_skor_utama"] == hasil_baru["kolom_skor_utama"]:
        tabel_banding = tabel_perbandingan_sebelum_sesudah(
            hasil_lama["tabel_evaluasi"],
            hasil_baru["tabel_evaluasi"],
            hasil_baru["kolom_skor_utama"],
        )

    laporan = {
        "sumber": sumber,
        "nilai_prediksi": nilai_prediksi,
        "tabel_banding": tabel_banding,
        "hasil_baru": hasil_baru,
        "jumlah_baris_baru": len(df_baru),
    }
    st.session_state.crud_laporan = laporan
    return laporan


def terapkan_edit_crud(df_baru):
    """Menyimpan hasil edit/hapus st.data_editor dan menjalankan ulang evaluasi 3 skenario."""
    hasil_lama = st.session_state.hasil_evaluasi
    target = st.session_state.target_col
    if target not in df_baru.columns:
        target, _ = pilih_target_otomatis(df_baru, st.session_state.model_pilihan)
        st.session_state.target_col = target

    st.session_state.df = df_baru
    st.session_state.df_sig = f"edited-{len(df_baru)}-{pd.util.hash_pandas_object(df_baru).sum()}"
    st.session_state.eval_key = None

    model_aktif = (
        hasil_lama["nama_model"]
        if hasil_lama is not None
        else (
            pilih_model_otomatis("", df_baru, target)["model"]
            if st.session_state.model_pilihan == AUTO_OPTION
            else st.session_state.model_pilihan
        )
    )
    try:
        hasil_baru = bagi_dan_latih(df_baru, target, model_aktif)
        st.session_state.hasil_evaluasi = hasil_baru
        st.session_state.eval_key = (st.session_state.df_sig, target, model_aktif, "otomatis")
        st.success(f"Dataset diperbarui ({len(df_baru)} baris) dan 3 skenario split dievaluasi ulang.")
    except Exception as exc:
        st.session_state.hasil_evaluasi = None
        st.warning(f"Dataset diperbarui ({len(df_baru)} baris), namun evaluasi ulang belum dapat dijalankan: {exc}")


def proses_tambah_dari_sidebar(nilai_input, target_manual=""):
    """Menjalankan prediksi atau membuat kelas baru dari form CRUD sidebar lalu simpan dan latih ulang."""
    try:
        if target_manual:
            nilai_target = target_manual
        else:
            hasil_sebelum = perbarui_evaluasi_aktif()
            df_input = pd.DataFrame([nilai_input])
            pred = prediksi_data_baru(hasil_sebelum, df_input)
            nilai_target = pred["hasil_prediksi"]
        laporan = simpan_baris_dan_latih_ulang(nilai_input, nilai_target, sumber="sidebar")
        st.session_state.crud_laporan = laporan
        st.rerun()
    except Exception as exc:
        st.error(f"Gagal memproses data baru: {exc}")


def simpan_gambar_ke_dataset(stat_gambar, label_kelas):
    """Menambahkan 1 gambar sebagai baris fitur baru (atau membuat dataset gambar baru) dan melatih ulang jika siap."""
    baris_baru = dict(stat_gambar)
    baris_baru["label"] = str(label_kelas).strip()
    df_sekarang = st.session_state.df

    if df_sekarang is not None and apakah_dataset_fitur_gambar(df_sekarang):
        target = st.session_state.target_col or "label"
        baris_lengkap = buat_baris_lengkap_untuk_df(df_sekarang, target, stat_gambar, baris_baru["label"])
        df_baru = pd.concat([df_sekarang, baris_lengkap], ignore_index=True)
        st.session_state.df = df_baru
        st.session_state.df_sig = f"imgds-{len(df_baru)}-{hash(tuple(df_baru.iloc[-1].astype(str)))}"
        st.session_state.eval_key = None
    else:
        kolom_urut = FITUR_GAMBAR + ["label"]
        df_baru = pd.DataFrame([{k: baris_baru[k] for k in kolom_urut}])
        muat_dataset(df_baru, "dataset_gambar_kustom", f"imgds-{len(df_baru)}")
        st.session_state.target_col = "label"

    df_aktif = st.session_state.df
    target = st.session_state.target_col
    unik_kelas = df_aktif[target].nunique(dropna=True)

    # Latih otomatis pada 3 skenario split bila jumlah baris dan kelas sudah memenuhi syarat
    if len(df_aktif) >= 6 and unik_kelas >= 2:
        hasil_baru = perbarui_evaluasi_aktif()
        return {"terlatih": True, "hasil": hasil_baru, "jumlah_baris": len(df_aktif), "jumlah_kelas": unik_kelas}

    return {"terlatih": False, "hasil": None, "jumlah_baris": len(df_aktif), "jumlah_kelas": unik_kelas}


def _konversi_nilai_input_chat(token_list, df, fitur_x):
    """Mengonversi list token input dari chat sesuai tipe kolom fitur X."""
    kolom_num, _ = pisahkan_tipe_fitur(df[fitur_x])
    input_dict = {}
    baris_tabel = []

    for col, token in zip(fitur_x, token_list):
        if col in kolom_num:
            try:
                angka = float(token.replace(",", "."))
                if pd.api.types.is_integer_dtype(df[col]) and angka.is_integer():
                    angka = int(angka)
                input_dict[col] = angka
                tipe_teks = "Numerik"
            except ValueError:
                return None, None, f"Nilai `{token}` untuk fitur numerik **`{col}`** harus berupa angka."
        else:
            input_dict[col] = str(token)
            tipe_teks = "Kategorikal"

        baris_tabel.append({
            "Fitur (X)": col,
            "Tipe": tipe_teks,
            "Nilai Input": str(input_dict[col]),
        })

    return input_dict, pd.DataFrame(baris_tabel), None


def _render_hasil_ml(payload):
    """Merender hasil evaluasi 3 skenario split beserta visualisasi khusus tiap model."""
    hasil = payload["hasil"]
    alasan_router = payload.get("alasan_router", [])
    tabel = hasil["tabel_evaluasi"]
    terbaik = hasil["ringkasan_terbaik"]
    skor_utama = hasil["kolom_skor_utama"]
    skenario_terbaik = hasil["skenario_terbaik"]
    detail_best = hasil["detail_skenario"][skenario_terbaik]
    info_model = detail_best["info_model"]

    with st.container(border=True):
        st.markdown(f"#### Ringkasan Model: **{hasil['nama_model']}**")
        for teks in alasan_router:
            st.markdown(f"- {teks}")
        st.markdown(f"- **Validasi Target:** {hasil['pesan_validasi']}")
        st.markdown(
            f"- **Fitur X ({len(hasil['fitur_x'])}):** "
            + ", ".join(f"`{c}`" for c in hasil["fitur_x"][:8])
            + (f" ... (+{len(hasil['fitur_x']) - 8} lagi)" if len(hasil["fitur_x"]) > 8 else "")
        )
        if hasil["kolom_dibuang"]:
            st.caption("Kolom mirip-ID diabaikan otomatis: " + ", ".join(hasil["kolom_dibuang"]))

    st.markdown("#### Perbandingan 3 Skenario Train-Test Split (80:20, 70:30, 60:40)")
    st.dataframe(tabel, hide_index=True, width="stretch")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.bar_chart(tabel.set_index("Skenario")[skor_utama], height=230)
    with c2:
        st.success(
            f"**Skenario Terbaik:** `{skenario_terbaik}`\n\n"
            f"- **{skor_utama}:** `{terbaik[skor_utama]}`\n"
            f"- **Parameter:** `{terbaik['Parameter']}`\n"
            f"- **Train / Test:** {terbaik['Data Train']} / {terbaik['Data Test']} baris"
        )

    # Visualisasi spesifik berdasarkan algoritma
    nama_m = hasil["nama_model"]
    if "KNN" in nama_m and info_model.get("kurva_k"):
        st.markdown(f"**Pencarian Nilai K Terbaik (1–20) pada Skenario `{skenario_terbaik}`**")
        df_k = pd.DataFrame(info_model["kurva_k"]).set_index("K")
        st.line_chart(df_k, height=220)
        st.caption(f"Metode pemilihan K: {info_model.get('metode_pilih', '-')}")

    elif "ID3" in nama_m and info_model.get("feature_importance"):
        st.markdown("**Feature Importance (ID3 Entropy)**")
        df_imp = pd.DataFrame(info_model["feature_importance"]).head(12)
        col_a, col_b = st.columns([2, 3])
        with col_a:
            st.dataframe(df_imp, hide_index=True, width="stretch")
        with col_b:
            st.bar_chart(df_imp.set_index("Fitur")["Importance"], height=220)

    elif "K-Means" in nama_m and info_model.get("kurva_k"):
        st.markdown("**Evaluasi Jumlah Cluster Optimal (Silhouette Score)**")
        df_km = pd.DataFrame(info_model["kurva_k"]).set_index("K")
        st.line_chart(df_km[["Silhouette"]], height=220)

    elif "Perceptron" in nama_m:
        st.markdown("**Diagram Arsitektur Perceptron (Input -> Bobot -> Summation -> Aktivasi -> Output)**")
        bobot_all = info_model.get("bobot", [])
        bias_all = info_model.get("bias", [])
        bobot_row = bobot_all[0] if bobot_all else None
        bias_val = bias_all[0] if bias_all else None
        fig = buat_gambar_perceptron(
            detail_best["nama_fitur_proc"],
            bobot=bobot_row,
            bias=bias_val,
            maks_fitur=6,
        )
        st.pyplot(fig, width="stretch")


def _prediksi_gambar_jika_siap(stat):
    """Memprediksi kelas gambar bila dataset fitur gambar aktif sudah dimuat."""
    if not apakah_dataset_fitur_gambar(st.session_state.df):
        return None
    try:
        hasil_eval = perbarui_evaluasi_aktif()
        return prediksi_data_baru(hasil_eval, pd.DataFrame([stat]))
    except Exception:
        return None


def _label_terlihat_acak(teks):
    """Mengecek apakah teks menyerupai nama file acak/hash (mis. MD5/UUID/IMG_1234)."""
    t = str(teks).strip().lower()
    if re.fullmatch(r"[0-9a-f]{12,}", t):
        return True
    if re.fullmatch(r"(img|image|photo|whatsapp|screenshot|dsc|pxl)[-_]?\d*", t):
        return True
    if re.fullmatch(r"\d{4,}", t):
        return True
    return False


def _render_hasil_gambar(payload, idx):
    """Merender analisis gambar (RGB, HSV, K-Means warna dominan, prediksi, serta aksi tambah/buat kelas baru)."""
    stat = payload["statistik"]
    hasil_seg = payload["segmentasi"]
    img_rgb = payload["img_rgb"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dimensi", f"{stat['width']} x {stat['height']}")
    m2.metric("Brightness", f"{stat['brightness']:.1f}")
    m3.metric("Kontras", f"{stat['contrast']:.1f}")
    m4.metric("Rata-rata RGB", f"({stat['r_mean']:.0f}, {stat['g_mean']:.0f}, {stat['b_mean']:.0f})")

    st.caption(
        f"Statistik HSV rata-rata: H={stat['h_mean']:.1f}, S={stat['s_mean']:.1f}, V={stat['v_mean']:.1f} | "
        f"Objek non-putih RGB: ({stat['fg_r_mean']:.0f}, {stat['fg_g_mean']:.0f}, {stat['fg_b_mean']:.0f})"
    )

    fig_vis = buat_visualisasi_gambar(img_rgb, hasil_seg)
    st.pyplot(fig_vis, width="stretch")

    c1, c2 = st.columns([2, 3])
    with c1:
        st.dataframe(hasil_seg["tabel_warna"], hide_index=True, width="stretch")
    with c2:
        fig_pal = buat_bar_warna_dominan(hasil_seg["tabel_warna"])
        st.pyplot(fig_pal, width="stretch")

    pred = payload.get("prediksi_gambar")
    default_kelas = ""
    if pred is not None:
        hasil_lbl = pred["hasil_prediksi"]
        di_luar = pred.get("di_luar_kelas", False)
        if di_luar:
            default_kelas = "Iris_Penemuan_Baru"
            st.warning(
                f"Hasil Screening: Gambar ini berjarak jauh / keyakinan rendah terhadap kelas yang ada "
                f"(dugaan terdekat: **{hasil_lbl}**), sehingga terdeteksi **di luar kelas yang dikenal (Kandidat Penemuan Baru)**."
            )
        else:
            default_kelas = str(hasil_lbl)
            st.success(
                f"Hasil Klasifikasi oleh **{pred['model_dipakai']}** (skenario `{pred['skenario_dipakai']}`): "
                f"**{hasil_lbl}**"
            )
        if _label_terlihat_acak(hasil_lbl):
            st.warning(
                "Label prediksi terlihat seperti kode/nama file acak. Anda bisa mengetik ulang nama kelas sebenarnya "
                "(mis. `Iris setosa`, `Iris versicolor`, `Iris virginica`) pada kolom di bawah."
            )
        if pred.get("probabilitas"):
            df_prob = pd.DataFrame(
                [{"Kelas": k, "Probabilitas": v} for k, v in pred["probabilitas"].items()]
            ).sort_values("Probabilitas", ascending=False)
            st.dataframe(df_prob, hide_index=True, width="stretch")
    else:
        nama_ds = st.session_state.get("df_name") or "belum ada dataset"
        st.info(
            f"Belum ada model gambar terlatih pada dataset aktif (`{nama_ds}`). "
            "Anda dapat menyimpan gambar ini ke dataset gambar baru di bawah (atau unggah batch di `IMG -> Dataset Gambar Berlabel`) "
            "lalu latih otomatis pada skenario 80:20, 70:30, dan 60:40."
        )

    # Aksi simpan gambar ke dataset dengan kelas prediksi atau kelas baru
    flag_key = f"img_saved_{idx}"
    sudah_img = st.session_state.pred_saved_flags.get(flag_key)
    if not sudah_img:
        with st.container(border=True):
            col_lbl, col_btn = st.columns([3, 2])
            with col_lbl:
                kelas_gambar = st.text_input(
                    "Simpan sebagai kelas (pakai hasil prediksi atau buat kelas baru):",
                    value=default_kelas,
                    placeholder="mis. Iris Setosa / Kelas Baru",
                    key=f"input_kelas_img_{idx}",
                )
            with col_btn:
                st.write("")
                st.write("")
                if st.button("Simpan Gambar & Latih Ulang", key=f"btn_save_img_{idx}", type="primary", width="stretch"):
                    nama_lbl = kelas_gambar.strip() or "Kelas_Baru"
                    info_simpan = simpan_gambar_ke_dataset(stat, nama_lbl)
                    st.session_state.pred_saved_flags[flag_key] = {"kelas": nama_lbl, **info_simpan}
                    st.rerun()
    else:
        if sudah_img.get("terlatih"):
            st.success(
                f"Gambar disimpan ke kelas **`{sudah_img['kelas']}`** "
                f"(total {sudah_img['jumlah_baris']} gambar, {sudah_img['jumlah_kelas']} kelas) dan sudah dilatih ulang pada 80:20, 70:30, 60:40."
            )
            st.dataframe(sudah_img["hasil"]["tabel_evaluasi"], hide_index=True, width="stretch")
        else:
            st.info(
                f"Gambar disimpan ke dataset gambar sebagai kelas **`{sudah_img['kelas']}`** "
                f"(saat ini {sudah_img['jumlah_baris']} gambar, {sudah_img['jumlah_kelas']} kelas). "
                "Tambahkan hingga minimal 6 gambar & 2 kelas untuk memulai train-test split 80:20, 70:30, 60:40."
            )


def render_pesan_chat(msg, idx):
    """Merender satu pesan percakapan beserta tabel, grafik, atau tombol aksi di dalamnya."""
    st.markdown(msg["content"])
    tipe = msg.get("tipe", "teks")

    if tipe == "qa":
        if msg.get("tabel") is not None:
            if msg.get("judul_tabel"):
                st.caption(msg["judul_tabel"])
            st.dataframe(msg["tabel"], width="stretch")
        if msg.get("chart_df") is not None:
            st.bar_chart(msg["chart_df"], height=230)

    elif tipe == "ml":
        _render_hasil_ml(msg["payload"])

    elif tipe == "both":
        qa = msg["qa_payload"]
        if qa.get("tabel") is not None:
            st.dataframe(qa["tabel"], width="stretch")
        if qa.get("chart_df") is not None:
            st.bar_chart(qa["chart_df"], height=220)
        st.divider()
        _render_hasil_ml(msg["ml_payload"])

    elif tipe == "predict":
        p = msg["payload"]
        st.markdown("**Pemetaan Nilai Input ke Fitur (X):**")
        st.dataframe(p["tabel_pemetaan"], hide_index=True, width="stretch")

        pred = p["prediksi"]
        teks_pred = (
            f"### Hasil Prediksi Target (`{p['target_col']}`): **`{pred['hasil_prediksi']}`**\n"
            f"Model aktif: **{pred['model_dipakai']}** | Skenario terbaik: `{pred['skenario_dipakai']}`"
        )
        st.success(teks_pred)

        if pred.get("probabilitas"):
            df_prob = pd.DataFrame(
                [{"Kelas": k, "Probabilitas": v} for k, v in pred["probabilitas"].items()]
            ).sort_values("Probabilitas", ascending=False)
            st.dataframe(df_prob, hide_index=True, width="stretch")

        sudah_disimpan = st.session_state.pred_saved_flags.get(idx, False)
        if not sudah_disimpan:
            kelas_baru_chat = st.text_input(
                "Ubah / Buat Nama Kelas Baru (opsional, kosongkan untuk pakai hasil prediksi):",
                value="",
                placeholder=f"Default: {pred['hasil_prediksi']}",
                key=f"kelas_chat_{idx}",
            )
            if st.button("Simpan ke Dataset & Latih Ulang", key=f"btn_save_chat_{idx}", type="primary"):
                try:
                    target_final = kelas_baru_chat.strip() or pred["hasil_prediksi"]
                    laporan = simpan_baris_dan_latih_ulang(
                        p["input_dict"],
                        target_final,
                        sumber="chat",
                    )
                    st.session_state.pred_saved_flags[idx] = laporan
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal menyimpan dan melatih ulang: {exc}")
        else:
            st.info("Data baru ini sudah disimpan ke dataset dan dievaluasi ulang pada 3 skenario split.")
            if isinstance(sudah_disimpan, dict) and sudah_disimpan.get("tabel_banding") is not None:
                st.markdown("**Perbandingan Skor Sebelum vs Sesudah:**")
                st.dataframe(sudah_disimpan["tabel_banding"], hide_index=True, width="stretch")

    elif tipe == "img":
        _render_hasil_gambar(msg["payload"], idx)


def proses_input_chat(prompt):
    """Mengelola intent router untuk memproses input teks/angka/perintah dari pengguna."""
    df = st.session_state.df
    target = st.session_state.target_col
    model_pilihan = st.session_state.model_pilihan

    fitur_x = ambil_daftar_fitur(df, target)[0] if df is not None else None
    ada_gambar = st.session_state.gambar_terakhir is not None
    hasil_intent = tentukan_intent(prompt, daftar_fitur=fitur_x, ada_gambar_baru=False)
    intent = hasil_intent["intent"]

    # 1. Intent IMG
    if intent == "IMG":
        if not ada_gambar:
            return {
                "role": "assistant",
                "tipe": "teks",
                "content": "Belum ada gambar yang diunggah. Silakan klik tombol **`IMG`** di bar bawah untuk mengunggah gambar.",
            }
        payload_img = dict(st.session_state.gambar_terakhir)
        payload_img["prediksi_gambar"] = _prediksi_gambar_jika_siap(payload_img["statistik"])
        return {
            "role": "assistant",
            "tipe": "img",
            "content": "Berikut hasil analisis gambar yang baru diunggah:",
            "payload": payload_img,
        }

    # Pastikan dataset tersedia untuk intent QA, ML, BOTH, PREDICT_INPUT
    if df is None:
        return {
            "role": "assistant",
            "tipe": "teks",
            "content": "Dataset belum dimuat. Klik **`+ upload file`** di bar bawah untuk mengunggah CSV/Excel atau memilih dataset contoh.",
        }

    # 2. Intent PREDICT_INPUT (deretan nilai fitur via chat)
    if intent == "PREDICT_INPUT":
        tokens = hasil_intent["nilai_input"]
        if len(tokens) != len(fitur_x):
            urutan_fitur = "\n".join(f"{i + 1}. `{col}`" for i, col in enumerate(fitur_x))
            contoh = " ".join(["10" for _ in fitur_x[:min(4, len(fitur_x))]])
            return {
                "role": "assistant",
                "tipe": "teks",
                "content": (
                    f"Jumlah nilai yang Anda ketik (**{len(tokens)}**) belum sesuai dengan jumlah fitur X (**{len(fitur_x)}**).\n\n"
                    f"**Urutan kolom fitur (X) yang diharapkan:**\n{urutan_fitur}\n\n"
                    f"Contoh format input: `{contoh}` (pisahkan dengan spasi atau koma)."
                ),
            }

        input_dict, tabel_pemetaan, err = _konversi_nilai_input_chat(tokens, df, fitur_x)
        if err:
            return {"role": "assistant", "tipe": "teks", "content": err}

        try:
            hasil_eval = perbarui_evaluasi_aktif()
            pred = prediksi_data_baru(hasil_eval, pd.DataFrame([input_dict]))
        except Exception as exc:
            return {"role": "assistant", "tipe": "teks", "content": f"Gagal menjalankan prediksi: {exc}"}

        return {
            "role": "assistant",
            "tipe": "predict",
            "content": f"Input data baru berhasil dipetakan ke **{len(fitur_x)} fitur X** dan diprediksi:",
            "payload": {
                "input_dict": input_dict,
                "tabel_pemetaan": tabel_pemetaan,
                "prediksi": pred,
                "target_col": target,
            },
        }

    # 3. Intent QA
    if intent == "QA":
        qa = jawab_pertanyaan_dataset(prompt, df, target, model_pilihan)
        return {
            "role": "assistant",
            "tipe": "qa",
            "content": qa["teks"],
            "tabel": qa["tabel"],
            "chart_df": qa["chart_df"],
            "judul_tabel": qa["judul_tabel"],
        }

    # 4. Intent ML atau BOTH
    if model_pilihan == AUTO_OPTION:
        route = pilih_model_otomatis(prompt, df, target)
        nama_model = route["model"]
        varian_nb = route["varian_nb"]
        alasan_router = route["alasan"]
    else:
        nama_model = model_pilihan
        varian_nb = "otomatis"
        alasan_router = [f"Model dipilih manual oleh pengguna: **{nama_model}**."]

    try:
        hasil_eval = bagi_dan_latih(df, target, nama_model, varian_nb=varian_nb)
        st.session_state.hasil_evaluasi = hasil_eval
        st.session_state.eval_key = (st.session_state.df_sig, target, nama_model, varian_nb)
    except Exception as exc:
        return {"role": "assistant", "tipe": "teks", "content": f"Evaluasi model gagal dijalankan: {exc}"}

    ml_payload = {"hasil": hasil_eval, "alasan_router": alasan_router}

    if intent == "BOTH":
        qa = jawab_pertanyaan_dataset(prompt, df, target, nama_model)
        return {
            "role": "assistant",
            "tipe": "both",
            "content": qa["teks"] + f"\n\n---\nMenjalankan **{nama_model}** pada 3 skenario train-test split:",
            "qa_payload": qa,
            "ml_payload": ml_payload,
        }

    return {
        "role": "assistant",
        "tipe": "ml",
        "content": f"Berhasil melatih dan mengevaluasi **{nama_model}** pada skenario **80:20, 70:30, dan 60:40**:",
        "payload": ml_payload,
    }


# ==============================================================================
# INISIALISASI & SIDEBAR
# ==============================================================================
inisialisasi_state()

with st.sidebar:
    st.header("Pengaturan & CRUD Data")
    df_aktif = st.session_state.df

    if df_aktif is not None:
        st.caption(f"Dataset aktif: **{st.session_state.df_name}** ({len(df_aktif)} baris × {df_aktif.shape[1]} kolom)")
        daftar_kolom = list(df_aktif.columns)
        if st.session_state.target_col not in daftar_kolom:
            st.session_state.target_col = daftar_kolom[-1]

        idx_target = daftar_kolom.index(st.session_state.target_col)
        target_baru = st.selectbox("Kolom Target (Y)", daftar_kolom, index=idx_target)
        if target_baru != st.session_state.target_col:
            st.session_state.target_col = target_baru
            st.session_state.target_alasan = "Dipilih manual oleh pengguna."
            st.session_state.hasil_evaluasi = None
            st.session_state.eval_key = None

        if st.session_state.target_alasan:
            st.caption(st.session_state.target_alasan)

        # Peringatan ramah jika target tidak cocok dengan model aktif
        model_cek = (
            pilih_model_otomatis("", df_aktif, st.session_state.target_col)["model"]
            if st.session_state.model_pilihan == AUTO_OPTION
            else st.session_state.model_pilihan
        )
        cocok, _, pesan_valid = validasi_target_untuk_model(df_aktif, st.session_state.target_col, model_cek)
        if not cocok:
            st.warning(pesan_valid)

        if st.button("Buat Kolom Kelas Otomatis (K-Means)", width="stretch"):
            try:
                kol_baru = "label" if apakah_dataset_fitur_gambar(df_aktif) else "kelas_cluster"
                df_cluster, info_km = buat_target_cluster_otomatis(df_aktif, nama_kolom_target=kol_baru)
                st.session_state.df = df_cluster
                st.session_state.df_sig = f"cluster-{len(df_cluster)}-{info_km['k_optimal']}"
                st.session_state.target_col = kol_baru
                st.session_state.target_alasan = (
                    f"Kolom `{kol_baru}` dibuat otomatis oleh K-Means ({info_km['k_optimal']} kelas: Kelas_1..Kelas_{info_km['k_optimal']})."
                )
                st.session_state.hasil_evaluasi = None
                st.session_state.eval_key = None
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal membuat kelas cluster otomatis: {exc}")

        st.divider()
        st.subheader("Ringkasan Split (80:20, 70:30, 60:40)")
        if st.session_state.hasil_evaluasi is not None:
            he = st.session_state.hasil_evaluasi
            st.caption(f"Model terakhir: **{he['nama_model']}**")
            kol_tampil = ["Skenario", "Data Train", "Data Test", he["kolom_skor_utama"]]
            st.dataframe(he["tabel_evaluasi"][kol_tampil], hide_index=True, width="stretch")
        else:
            jumlah_n = len(df_aktif)
            ringkas = pd.DataFrame([
                {"Skenario": s, "Train": int(round(jumlah_n * (1 - r))), "Test": int(round(jumlah_n * r))}
                for s, r in SKENARIO_SPLIT.items()
            ])
            st.dataframe(ringkas, hide_index=True, width="stretch")

        st.divider()
        st.subheader("CRUD Data Baru (Create)")
        fitur_x_aktif = ambil_daftar_fitur(df_aktif, st.session_state.target_col)[0]
        render_form_tambah_data_sidebar(
            df_aktif,
            st.session_state.target_col,
            fitur_x_aktif,
            proses_tambah_dari_sidebar,
        )

        if st.session_state.crud_laporan is not None:
            lap = st.session_state.crud_laporan
            st.success(f"Prediksi Target: **{lap['nilai_prediksi']}** (total data: {lap['jumlah_baris_baru']} baris)")
            if lap.get("tabel_banding") is not None:
                st.caption("Perbandingan Skor Sebelum vs Sesudah:")
                st.dataframe(lap["tabel_banding"], hide_index=True, width="stretch")
            st.download_button(
                "Unduh Dataset Terbaru (.csv)",
                data=st.session_state.df.to_csv(index=False).encode("utf-8"),
                file_name="dataset_terbaru.csv",
                mime="text/csv",
                width="stretch",
            )
    else:
        st.info("Unggah dataset melalui tombol **`+ upload file`** di bar bawah untuk mengaktifkan Target & CRUD Data.")

    st.divider()
    if st.button("Reset Percakapan", width="stretch"):
        st.session_state.messages = []
        st.session_state.pred_saved_flags = {}
        st.rerun()


# ==============================================================================
# AREA UTAMA (SESUAI WIREFRAME)
# ==============================================================================
st.markdown(
    "<h1 style='text-align: center; letter-spacing: 1px; margin-bottom: 0.3rem;'>WEB MACHINE LEARNING</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center; color: #64748b; margin-top: 0;'>100% Lokal Python (Pandas, NumPy, Scikit-Learn, Pillow, Matplotlib) — Tanpa LLM Eksternal</p>",
    unsafe_allow_html=True,
)

if st.session_state.df is not None:
    with st.expander(
        f"Pratinjau Dataset: {st.session_state.df_name} "
        f"({len(st.session_state.df)} baris × {st.session_state.df.shape[1]} kolom)",
        expanded=False,
    ):
        st.dataframe(st.session_state.df.head(20), width="stretch")
    render_editor_crud_lengkap(st.session_state.df, terapkan_edit_crud)

# Riwayat Percakapan
for idx_msg, pesan in enumerate(st.session_state.messages):
    with st.chat_message(pesan["role"]):
        render_pesan_chat(pesan, idx_msg)


# ==============================================================================
# CONTROL BAR BAWAH (MODEL LEARNING | + UPLOAD FILE | IMG | CHAT INPUT)
# ==============================================================================
st.divider()
col_model, col_upload, col_img = st.columns([3.4, 1.5, 1.3])

with col_model:
    model_dipilih = st.selectbox(
        "Model Learning",
        PILIHAN_MODEL,
        index=PILIHAN_MODEL.index(st.session_state.model_pilihan),
        label_visibility="collapsed",
        key="select_model_bar",
    )
    if model_dipilih != st.session_state.model_pilihan:
        st.session_state.model_pilihan = model_dipilih
        st.session_state.hasil_evaluasi = None
        st.session_state.eval_key = None

with col_upload:
    with st.popover("+ upload file", width="stretch"):
        st.markdown("**Unggah Dataset (CSV / Excel)**")
        file_up = st.file_uploader(
            "Pilih file .csv, .xlsx, atau .xls",
            type=["csv", "xlsx", "xls"],
            key="uploader_dataset_bar",
        )
        if file_up is not None:
            sig = f"{file_up.name}-{file_up.size}"
            if st.session_state.last_file_sig != sig:
                try:
                    df_baru = baca_file_dataset(file_up)
                    muat_dataset(df_baru, file_up.name, sig)
                    st.session_state.last_file_sig = sig
                    st.session_state.messages.append({
                        "role": "assistant",
                        "tipe": "teks",
                        "content": (
                            f"Dataset **{file_up.name}** berhasil dimuat ({len(df_baru)} baris × {df_baru.shape[1]} kolom). "
                            f"Target otomatis: **`{st.session_state.target_col}`**."
                        ),
                    })
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal membaca file: {exc}")

        st.markdown("**Atau Muat Dataset Contoh:**")
        if st.button("Dataset Iris (Klasifikasi)", width="stretch"):
            from sklearn.datasets import load_iris
            iris = load_iris(as_frame=True)
            df_iris = iris.frame.copy()
            df_iris["species"] = df_iris["target"].map(lambda i: iris.target_names[i])
            df_iris = df_iris.drop(columns=["target"])
            muat_dataset(df_iris, "iris_contoh.csv", "sample-iris")
            st.rerun()

        if st.button("Dataset Diabetes (Regresi)", width="stretch"):
            from sklearn.datasets import load_diabetes
            df_diab = load_diabetes(as_frame=True).frame
            muat_dataset(df_diab, "diabetes_contoh.csv", "sample-diabetes")
            st.rerun()

with col_img:
    with st.popover("IMG", width="stretch"):
        tab_satu, tab_banyak = st.tabs(["1 Gambar (Analisis & Prediksi)", "Dataset Gambar Berlabel"])

        with tab_satu:
            img_up = st.file_uploader(
                "Unggah gambar (.png, .jpg, .jpeg)",
                type=["png", "jpg", "jpeg"],
                key="uploader_img_tunggal",
            )
            with st.expander("Opsi Visual Warna K-Means (opsional)", expanded=False):
                k_warna = st.slider("Jumlah warna dominan", 2, 8, 5, key="slider_k_warna")
            if img_up is not None:
                img_bytes = img_up.getvalue()
                sig_img = hashlib.md5(img_bytes).hexdigest() + f"-k{k_warna}"
                img_rgb = baca_gambar(img_up)
                stat = ekstrak_statistik_gambar(img_rgb)
                seg = segmentasi_warna_kmeans(img_rgb, jumlah_cluster=k_warna)

                pred_gbr = _prediksi_gambar_jika_siap(stat)

                payload_img = {
                    "img_rgb": img_rgb,
                    "statistik": stat,
                    "segmentasi": seg,
                    "prediksi_gambar": pred_gbr,
                }
                st.session_state.gambar_terakhir = payload_img

                if st.button("Analisis & Klasifikasikan Gambar", type="primary", width="stretch"):
                    st.session_state.last_img_sig = sig_img
                    st.session_state.messages.append({
                        "role": "assistant",
                        "tipe": "img",
                        "content": f"Hasil screening & analisis gambar **`{img_up.name}`**:",
                        "payload": payload_img,
                    })
                    st.rerun()

        with tab_banyak:
            st.caption(
                "Unggah minimal 6 foto contoh (minimal 2 foto per spesies/kelas) lalu beri nama kelas sebenarnya, "
                "misal: `Iris Setosa`, `Iris Versicolor`, `Iris Virginica`."
            )
            multi_img = st.file_uploader(
                "Unggah banyak gambar",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key="uploader_img_banyak",
            )
            if multi_img:
                tanpa_label = st.checkbox(
                    "Label belum diketahui (khusus K-Means Clustering)",
                    value=False,
                    key="chk_img_tanpa_label",
                )
                daftar_berlabel = []
                for i, f_img in enumerate(multi_img):
                    if tanpa_label:
                        daftar_berlabel.append({"file": f_img, "label": "Belum Diketahui"})
                    else:
                        calon_lbl = f_img.name.split("_")[0].split(".")[0]
                        default_lbl = "" if _label_terlihat_acak(calon_lbl) else calon_lbl
                        lbl = st.text_input(
                            f"Label kelas untuk {f_img.name}",
                            value=default_lbl,
                            placeholder="mis. Iris Setosa",
                            key=f"lbl_multi_{i}_{f_img.name}",
                        )
                        daftar_berlabel.append({"file": f_img, "label": lbl})

                if st.button("Ekstrak Fitur & Jadikan Dataset Aktif", type="primary", width="stretch"):
                    label_bersih = [d["label"].strip() for d in daftar_berlabel]
                    if len(daftar_berlabel) < 6:
                        st.warning("Unggah minimal 6 gambar agar bisa dibagi ke 3 skenario train-test split.")
                    elif not tanpa_label and any(not l for l in label_bersih):
                        st.warning("Semua gambar wajib diisi nama kelasnya (atau centang opsi tanpa label untuk K-Means Clustering).")
                    elif not tanpa_label and len(set(label_bersih)) < 2:
                        st.warning("Minimal harus ada 2 kelas berbeda (misal: `Iris Setosa` dan `Iris Versicolor`).")
                    else:
                        df_img_ds = buat_dataset_gambar(daftar_berlabel)
                        if tanpa_label:
                            df_img_ds, info_km = buat_target_cluster_otomatis(df_img_ds, nama_kolom_target="label")
                            muat_dataset(df_img_ds, f"dataset_gambar ({len(df_img_ds)} item)", f"imgds-{len(df_img_ds)}")
                            st.session_state.target_col = "label"
                            st.session_state.target_alasan = (
                                f"K-Means otomatis membagi gambar menjadi {info_km['k_optimal']} kelas (`Kelas_1`..`Kelas_{info_km['k_optimal']}`)."
                            )
                            hasil_awal = perbarui_evaluasi_aktif()
                            teks_info = (
                                f"Dataset gambar tanpa label berhasil dibuat ({len(df_img_ds)} baris × {df_img_ds.shape[1]} kolom), "
                                f"dikelompokkan otomatis oleh K-Means menjadi **{info_km['k_optimal']} kelas** (`Kelas_1`..`Kelas_{info_km['k_optimal']}`), "
                                "dan langsung dilatih pada 3 skenario split untuk prediksi gambar baru."
                            )
                            st.session_state.messages.append({
                                "role": "assistant",
                                "tipe": "ml",
                                "content": teks_info,
                                "payload": {
                                    "hasil": hasil_awal,
                                    "alasan_router": [
                                        "Kelas dibuat otomatis dengan K-Means lalu dievaluasi pada 80:20, 70:30, dan 60:40."
                                    ],
                                },
                            })
                        else:
                            muat_dataset(df_img_ds, f"dataset_gambar ({len(df_img_ds)} item)", f"imgds-{len(df_img_ds)}")
                            st.session_state.target_col = "label"
                            hasil_awal = perbarui_evaluasi_aktif()
                            teks_info = (
                                f"Dataset fitur gambar berhasil dibuat ({len(df_img_ds)} baris × {df_img_ds.shape[1]} kolom) "
                                f"dengan target **`label`** ({', '.join(f'`{c}`' for c in sorted(set(label_bersih)))}) "
                                "dan langsung dilatih pada skenario 80:20, 70:30, dan 60:40."
                            )
                            st.session_state.messages.append({
                                "role": "assistant",
                                "tipe": "ml",
                                "content": teks_info,
                                "payload": {
                                    "hasil": hasil_awal,
                                    "alasan_router": [
                                        "Dataset gambar berlabel diekstrak dan dievaluasi otomatis pada 3 skenario split."
                                    ],
                                },
                            })
                        st.rerun()

if prompt_user := st.chat_input("Ketik pertanyaan dataset, perintah model, atau nilai data baru (mis. 5.1 3.5 1.4 0.2)..."):
    st.session_state.messages.append({"role": "user", "tipe": "teks", "content": prompt_user})
    balasan = proses_input_chat(prompt_user)
    st.session_state.messages.append(balasan)
    st.rerun()
