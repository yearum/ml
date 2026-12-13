import re

import numpy as np
import pandas as pd

from models import DAFTAR_MODEL
from split_evaluasi import ambil_daftar_fitur, pisahkan_tipe_fitur

KATA_KUNCI_MODEL = {
    "Regresi (Linear / Logistic Regression)": [
        "regresi", "regression", "linear regression", "logistic regression",
        "logistik", "kontinu", "prediksi nilai", "angka kontinu",
    ],
    "KNN (K-Nearest Neighbors)": [
        "knn", "k-nearest", "nearest neighbor", "tetangga", "jarak", "kemiripan", "mirip",
    ],
    "Naive Bayes (Gaussian & Categorical)": [
        "naive bayes", "bayes", "gaussian", "categorical", "probabilitas", "peluang",
    ],
    "ID3 (Decision Tree - Entropy)": [
        "id3", "decision tree", "pohon keputusan", "entropy", "entropi", "information gain", "tree",
    ],
    "K-Means (Clustering)": [
        "kmeans", "k-means", "cluster", "clustering", "pengelompokan", "segmentasi", "unsupervised",
    ],
    "SVM (Support Vector Machine)": [
        "svm", "support vector", "hyperplane", "margin", "kernel", "rbf",
    ],
    "Perceptron (Neural Network Linear)": [
        "perceptron", "neural", "neuron", "bobot", "weight", "bias", "aktivasi", "step",
    ],
}

KATA_QA = [
    "berapa", "apa saja", "daftar", "struktur", "jumlah baris", "jumlah kolom",
    "tipe data", "numerik", "kategorikal", "fitur", "mean", "rata-rata", "rata rata",
    "median", "min", "minimal", "minimum", "max", "maksimal", "maksimum",
    "std", "standar deviasi", "mode", "modus", "korelasi", "hubungan",
    "distribusi", "proporsi", "sebaran", "missing", "kosong", "null", "nan",
    "duplikat", "duplicate", "tampilkan", "lihat", "preview", "teratas", "terbawah",
    "head", "tail", "filter", "cari", "saring", "statistik", "ringkasan", "describe",
]

KATA_ML = [
    "latih", "train", "training", "jalankan", "evaluasi", "bandingkan", "split",
    "80:20", "70:30", "60:40", "akurasi", "precision", "recall", "f1", "r2", "rmse",
    "klasifikasi", "clustering", "cluster", "prediksi model", "model", "algoritma",
    "regresi", "knn", "naive bayes", "id3", "kmeans", "k-means", "svm", "perceptron",
    "cara kerja", "alur", "proses", "mulai",
]

KATA_IMG = [
    "gambar", "image", "foto", "warna dominan", "rgb", "hsv",
    "brightness", "kecerahan", "kontras", "piksel", "pixel", "histogram warna",
]

AWALAN_PREDIKSI = ("prediksi", "predict", "uji data", "uji", "tebak", "input data", "data baru")


def _ada_kata_kunci(teks_kecil, daftar_kata):
    """Mengecek kecocokan kata kunci dengan batas kata agar 'mode' tidak cocok dengan 'model'."""
    for kata in daftar_kata:
        if re.search(rf"\b{re.escape(kata)}\b", teks_kecil):
            return True
    return False


def _apakah_angka(teks):
    """Mengecek apakah string dapat dikonversi menjadi angka float."""
    try:
        float(teks.replace(",", "."))
        return True
    except ValueError:
        return False


def _pecah_token_input(teks):
    """Memecah input deretan nilai fitur berdasarkan koma atau spasi."""
    teks_bersih = teks.strip()
    if "," in teks_bersih:
        # Pisahkan dengan koma jika user memakai koma sebagai pemisah nilai
        bagian = [b.strip() for b in teks_bersih.split(",") if b.strip()]
    else:
        bagian = [b.strip() for b in teks_bersih.split() if b.strip()]
    return bagian


def pilih_model_otomatis(teks_user, df, target_col=None):
    """Memilih algoritma terbaik secara otomatis dari kata kunci prompt dan karakter dataset."""
    teks = (teks_user or "").lower()
    skor = {nama: 0.0 for nama in DAFTAR_MODEL}
    kecocokan = {nama: [] for nama in DAFTAR_MODEL}

    # 1. Hitung skor kecocokan kata kunci dari input user
    for nama_model, daftar_kata in KATA_KUNCI_MODEL.items():
        cocok = [k for k in daftar_kata if k in teks]
        if cocok:
            skor[nama_model] += len(cocok) * 2.0
            kecocokan[nama_model] = cocok

    # 2. Gunakan karakteristik dataset sebagai prior jika kata kunci tidak spesifik
    alasan = []
    if df is not None and not df.empty:
        fitur_x, _ = ambil_daftar_fitur(df, target_col)
        kolom_num, kolom_kat = pisahkan_tipe_fitur(df[fitur_x]) if fitur_x else ([], [])
        total_fitur = max(len(kolom_num) + len(kolom_kat), 1)
        rasio_kat = len(kolom_kat) / total_fitur

        if target_col and target_col in df.columns:
            unik_target = df[target_col].nunique(dropna=True)
            is_num_target = pd.api.types.is_numeric_dtype(df[target_col])
            if is_num_target and unik_target > 20:
                skor["Regresi (Linear / Logistic Regression)"] += 1.2
            elif rasio_kat >= 0.5:
                skor["ID3 (Decision Tree - Entropy)"] += 0.8
                skor["Naive Bayes (Gaussian & Categorical)"] += 0.7
            else:
                skor["KNN (K-Nearest Neighbors)"] += 0.7
                skor["SVM (Support Vector Machine)"] += 0.6

        info_data = f"{len(kolom_num)} fitur numerik dan {len(kolom_kat)} fitur kategorikal"
    else:
        info_data = "dataset aktif"

    model_terpilih = max(skor, key=lambda m: (skor[m], -DAFTAR_MODEL.index(m)))

    if kecocokan[model_terpilih]:
        kata_teks = ", ".join(f"`{k}`" for k in kecocokan[model_terpilih])
        alasan.append(f"Prompt memuat kata kunci {kata_teks} -> **{model_terpilih}**.")
    else:
        alasan.append(f"Dipilih otomatis berdasarkan karakteristik {info_data} -> **{model_terpilih}**.")

    varian_nb = "otomatis"
    if "categorical" in teks or "kategorikal" in teks:
        varian_nb = "categorical"
    elif "gaussian" in teks:
        varian_nb = "gaussian"

    return {
        "model": model_terpilih,
        "varian_nb": varian_nb,
        "alasan": alasan,
    }


def tentukan_intent(teks_user, daftar_fitur=None, ada_gambar_baru=False):
    """Menentukan intent input user: PREDICT_INPUT, IMG, BOTH, ML, atau QA."""
    teks = (teks_user or "").strip()
    teks_kecil = teks.lower()

    # 1. Cek apakah input merupakan deretan nilai data baru (PREDICT_INPUT)
    ada_awalan_prediksi = False
    sisa_teks = teks
    for awalan in AWALAN_PREDIKSI:
        if teks_kecil.startswith(awalan):
            sisa = teks[len(awalan):].lstrip(" :=")
            if sisa:
                ada_awalan_prediksi = True
                sisa_teks = sisa
            break

    punya_operator_filter = bool(re.search(r"(>=|<=|!=|==|>|<|=)", teks))
    punya_kata_qa = _ada_kata_kunci(teks_kecil, KATA_QA)
    ada_img = ada_gambar_baru or _ada_kata_kunci(teks_kecil, KATA_IMG)

    if ada_awalan_prediksi and not punya_operator_filter and not punya_kata_qa:
        token = _pecah_token_input(sisa_teks)
        jumlah_angka = sum(1 for t in token if _apakah_angka(t))
        cocok_fitur = daftar_fitur is not None and len(token) == len(daftar_fitur)
        if token and (
            all(_apakah_angka(t) for t in token)
            or ("," in sisa_teks and len(token) >= 2)
            or (cocok_fitur and jumlah_angka >= max(1, len(token) // 2))
        ):
            return {"intent": "PREDICT_INPUT", "nilai_input": token}

    if not punya_operator_filter and "?" not in teks_kecil and not punya_kata_qa and not ada_img:
        token = _pecah_token_input(teks)
        if len(token) >= 2:
            semua_angka = all(_apakah_angka(t) for t in token)
            ada_angka = any(_apakah_angka(t) for t in token)
            cocok_jumlah_fitur = daftar_fitur is not None and len(token) == len(daftar_fitur)
            ada_kata_ml = _ada_kata_kunci(teks_kecil, KATA_ML)
            if semua_angka or (cocok_jumlah_fitur and ada_angka and not ada_kata_ml):
                return {"intent": "PREDICT_INPUT", "nilai_input": token}

    # 2. Cek intent gambar (IMG)
    ada_qa = punya_kata_qa or punya_operator_filter
    ada_ml = _ada_kata_kunci(teks_kecil, KATA_ML)

    if ada_img and not ada_qa:
        return {"intent": "IMG", "nilai_input": []}

    # 3. Cek intent gabungan (BOTH), ML, atau QA
    if ada_qa and ada_ml:
        return {"intent": "BOTH", "nilai_input": []}
    if ada_ml:
        return {"intent": "ML", "nilai_input": []}
    return {"intent": "QA", "nilai_input": []}


def _cari_kolom_disebut(teks_kecil, semua_kolom):
    """Mencari nama kolom dataset yang disebut di dalam pertanyaan user."""
    urutan_kolom = sorted(semua_kolom, key=lambda c: len(str(c)), reverse=True)
    ditemukan = []
    for col in urutan_kolom:
        nama = str(col).lower()
        if nama in teks_kecil and col not in ditemukan:
            ditemukan.append(col)
    return ditemukan


def _coba_filter_data(teks_user, df):
    """Mendeteksi dan menjalankan filter kondisi sederhana seperti 'kolom > 50' atau 'kota == Bandung'."""
    pola = re.search(r"(.+?)\s*(>=|<=|!=|==|>|<|=)\s*(.+)$", teks_user.strip())
    if not pola:
        return None

    kiri = pola.group(1).strip().lower()
    operator = pola.group(2)
    nilai_teks = pola.group(3).strip().strip("'\"")

    # Cari nama kolom yang paling cocok di bagian kiri operator
    kolom_cocok = None
    for col in sorted(df.columns, key=lambda c: len(str(c)), reverse=True):
        if str(col).lower() in kiri:
            kolom_cocok = col
            break

    if kolom_cocok is None:
        return None

    seri = df[kolom_cocok]
    if pd.api.types.is_numeric_dtype(seri) and _apakah_angka(nilai_teks):
        angka = float(nilai_teks.replace(",", "."))
        if operator == ">":
            hasil = df[seri > angka]
        elif operator == ">=":
            hasil = df[seri >= angka]
        elif operator == "<":
            hasil = df[seri < angka]
        elif operator == "<=":
            hasil = df[seri <= angka]
        elif operator in ("==", "="):
            hasil = df[seri == angka]
        else:
            hasil = df[seri != angka]
    else:
        seri_str = seri.astype(str).str.lower()
        target_str = nilai_teks.lower()
        if operator in ("==", "="):
            hasil = df[seri_str == target_str]
        elif operator == "!=":
            hasil = df[seri_str != target_str]
        else:
            return {
                "teks": f"Kolom `{kolom_cocok}` bertipe teks, sehingga hanya mendukung operator `==` atau `!=`.",
                "tabel": None,
                "chart_df": None,
                "judul_tabel": None,
            }

    return {
        "teks": (
            f"Hasil filter **`{kolom_cocok} {operator} {nilai_teks}`**: "
            f"ditemukan **{len(hasil)}** dari {len(df)} baris data."
        ),
        "tabel": hasil.head(50),
        "chart_df": None,
        "judul_tabel": f"Data hasil filter ({len(hasil)} baris, maks. tampil 50)",
    }


def jelaskan_alur_algoritma(nama_model, df, target_col=None):
    """Menjelaskan alur kerja algoritma aktif yang dikaitkan langsung dengan dataset aktif."""
    fitur_x, _ = ambil_daftar_fitur(df, target_col)
    kolom_num, kolom_kat = pisahkan_tipe_fitur(df[fitur_x]) if fitur_x else ([], [])
    contoh_x = ", ".join(f"`{c}`" for c in fitur_x[:5])
    if len(fitur_x) > 5:
        contoh_x += f", ... (+{len(fitur_x) - 5} fitur lain)"

    daftar_kelas = []
    if target_col and target_col in df.columns:
        daftar_kelas = [str(v) for v in df[target_col].dropna().unique()[:8]]
        info_y = f"`{target_col}` ({df[target_col].nunique()} nilai unik: {', '.join(daftar_kelas)})"
    else:
        info_y = "tanpa label target (unsupervised)"

    header = (
        f"### Alur Kerja **{nama_model}** pada Dataset Aktif\n"
        f"- **Dataset:** {len(df)} baris, **{len(fitur_x)} fitur X** ({contoh_x})\n"
        f"- **Komposisi Fitur:** {len(kolom_num)} numerik, {len(kolom_kat)} kategorikal\n"
        f"- **Target Y:** {info_y}\n\n"
    )

    if "KNN" in nama_model:
        isi = (
            "1. Seluruh fitur X ({n_x} kolom) dinormalisasi dengan **MinMaxScaler** (rentang 0–1) agar jarak antar fitur adil.\n"
            "2. Untuk tiap data uji, KNN menghitung jarak ke data latih dan mencari **K terbaik (1–20)** lewat Cross-Validation.\n"
            "3. Kelas target pada `{target}` ditentukan lewat voting mayoritas dari K tetangga terdekat."
        ).format(n_x=len(fitur_x), target=target_col or "Y")
    elif "ID3" in nama_model:
        isi = (
            "1. ID3 menghitung **Entropy** dari distribusi kelas pada target `{target}`.\n"
            "2. Algoritma mengevaluasi **Information Gain** untuk setiap dari {n_x} fitur X untuk memilih node pemisah terbaik.\n"
            "3. Pohon keputusan bercabang secara rekursif hingga membentuk aturan klasifikasi yang mudah dibaca."
        ).format(n_x=len(fitur_x), target=target_col or "Y")
    elif "Naive Bayes" in nama_model:
        isi = (
            "1. Berdasarkan komposisi fitur ({n_num} numerik, {n_kat} kategorikal), sistem memilih varian **GaussianNB** atau **CategoricalNB**.\n"
            "2. Model menghitung peluang prior tiap kelas `{target}` dan peluang bersyarat tiap fitur X.\n"
            "3. Kelas dengan probabilitas posterior tertinggi (Teorema Bayes) dipilih sebagai prediksi."
        ).format(n_num=len(kolom_num), n_kat=len(kolom_kat), target=target_col or "Y")
    elif "SVM" in nama_model:
        isi = (
            "1. Seluruh {n_x} fitur X distandarisasi dengan **StandardScaler**.\n"
            "2. SVM mencari **hyperplane** pemisah antar kelas `{target}` dengan margin terbesar menggunakan kernel RBF.\n"
            "3. Titik data terdekat dari batas keputusan bertindak sebagai *Support Vector*."
        ).format(n_x=len(fitur_x), target=target_col or "Y")
    elif "K-Means" in nama_model:
        isi = (
            "1. Seluruh {n_x} fitur X distandarisasi dengan **StandardScaler** (tanpa memakai label Y).\n"
            "2. K-Means menguji beberapa jumlah cluster `K = 2..8` dan memilih **K optimal** dengan Silhouette Score tertinggi.\n"
            "3. Setiap baris data dikelompokkan ke centroid cluster terdekat."
        ).format(n_x=len(fitur_x))
    elif "Perceptron" in nama_model:
        isi = (
            "1. Setiap dari {n_x} fitur X dikalikan bobotnya masing-masing lalu dijumlahkan dengan bias: `z = Σ(w·x) + b`.\n"
            "2. Nilai `z` melewati **Step Activation** untuk memprediksi kelas pada `{target}`.\n"
            "3. Selama training, bobot `w` dan bias `b` diperbarui otomatis setiap terjadi kesalahan prediksi."
        ).format(n_x=len(fitur_x), target=target_col or "Y")
    else:
        isi = (
            "1. Seluruh {n_x} fitur X distandarisasi dengan **StandardScaler**.\n"
            "2. Jika target `{target}` kontinu (>20 nilai unik), sistem melatih **Linear Regression** (`ŷ = Σ(w·x) + b`); "
            "jika diskrit/kategori (2–20 kelas), sistem melatih **Logistic Regression**.\n"
            "3. Model dievaluasi pada skenario split 80:20, 70:30, dan 60:40."
        ).format(n_x=len(fitur_x), target=target_col or "Y")

    return header + isi


def jawab_pertanyaan_dataset(teks_user, df, target_col=None, nama_model_aktif="Auto-Router (Otomatis)"):
    """Menjawab pertanyaan bebas pengguna 100% dari olahan Pandas & NumPy tanpa LLM."""
    if df is None or df.empty:
        return {
            "teks": "Belum ada dataset aktif. Silakan unggah file `.csv` / `.xlsx` melalui tombol **`+ upload file`** di bawah.",
            "tabel": None,
            "chart_df": None,
            "judul_tabel": None,
        }

    teks_kecil = (teks_user or "").lower().strip()
    fitur_x, kolom_dibuang = ambil_daftar_fitur(df, target_col)
    kolom_num, kolom_kat = pisahkan_tipe_fitur(df)
    kolom_disebut = _cari_kolom_disebut(teks_kecil, list(df.columns))

    # 1. Cek apakah pertanyaan meminta penjelasan alur algoritma
    if any(k in teks_kecil for k in ["cara kerja", "alur", "jelaskan model", "jelaskan algoritma", "bagaimana model"]):
        model_dibahas = nama_model_aktif
        for nama_m, kata_list in KATA_KUNCI_MODEL.items():
            if any(k in teks_kecil for k in kata_list):
                model_dibahas = nama_m
                break
        if model_dibahas == "Auto-Router (Otomatis)":
            model_dibahas = pilih_model_otomatis(teks_user, df, target_col)["model"]
        return {
            "teks": jelaskan_alur_algoritma(model_dibahas, df, target_col),
            "tabel": None,
            "chart_df": None,
            "judul_tabel": None,
        }

    # 2. Cek apakah pertanyaan merupakan filter kondisi sederhana
    if re.search(r"(>=|<=|!=|==|>|<|=)", teks_user):
        hasil_filter = _coba_filter_data(teks_user, df)
        if hasil_filter is not None:
            return hasil_filter

    # 3. Cek kualitas data (missing values & duplikat)
    if any(k in teks_kecil for k in ["missing", "kosong", "null", "nan", "duplikat", "duplicate", "kualitas"]):
        jumlah_missing = df.isna().sum()
        total_missing = int(jumlah_missing.sum())
        jumlah_duplikat = int(df.duplicated().sum())

        tabel_kualitas = pd.DataFrame({
            "Kolom": df.columns,
            "Tipe": [str(df[c].dtype) for c in df.columns],
            "Missing Values": [int(jumlah_missing[c]) for c in df.columns],
            "Persentase (%)": [round(float(jumlah_missing[c] / max(len(df), 1) * 100), 2) for c in df.columns],
        })
        teks = (
            f"### Pemeriksaan Kualitas Data\n"
            f"- **Total Missing Values:** {total_missing} sel\n"
            f"- **Jumlah Baris Duplikat:** {jumlah_duplikat} baris dari {len(df)} baris"
        )
        return {
            "teks": teks,
            "tabel": tabel_kualitas,
            "chart_df": None,
            "judul_tabel": "Ringkasan Missing Values per Kolom",
        }

    # 5. Cek korelasi antar kolom
    if any(k in teks_kecil for k in ["korelasi", "hubungan", "corr"]):
        if len(kolom_num) < 2:
            return {
                "teks": "Dataset membutuhkan minimal 2 kolom numerik untuk menghitung korelasi.",
                "tabel": None,
                "chart_df": None,
                "judul_tabel": None,
            }
        matriks = df[kolom_num].corr().round(4)
        num_disebut = [c for c in kolom_disebut if c in kolom_num]
        if len(num_disebut) >= 2:
            c1, c2 = num_disebut[0], num_disebut[1]
            nilai_corr = float(matriks.loc[c1, c2])
            return {
                "teks": f"Korelasi Pearson antara **`{c1}`** dan **`{c2}`** adalah **{nilai_corr:.4f}**.",
                "tabel": matriks,
                "chart_df": None,
                "judul_tabel": "Matriks Korelasi Kolom Numerik",
            }

        # Cari pasangan korelasi tertinggi
        pasangan = []
        for i in range(len(kolom_num)):
            for j in range(i + 1, len(kolom_num)):
                val = float(matriks.iloc[i, j])
                pasangan.append((abs(val), val, kolom_num[i], kolom_num[j]))
        pasangan.sort(reverse=True)
        top_teks = "\n".join(
            f"- `{a}` ↔ `{b}`: **{v:.4f}**" for _, v, a, b in pasangan[:5]
        )
        return {
            "teks": f"### Korelasi Antar Kolom Numerik (Top 5)\n{top_teks}",
            "tabel": matriks,
            "chart_df": None,
            "judul_tabel": "Matriks Korelasi",
        }

    # 6. Cek distribusi kelas target atau kolom tertentu
    if any(k in teks_kecil for k in ["distribusi", "proporsi", "sebaran", "frekuensi", "kelas target"]):
        kolom_dist = kolom_disebut[0] if kolom_disebut else (target_col or df.columns[-1])
        hitungan = df[kolom_dist].value_counts(dropna=False)
        persen = (hitungan / max(len(df), 1) * 100).round(2)
        tabel_dist = pd.DataFrame({
            kolom_dist: [str(idx) for idx in hitungan.index],
            "Jumlah": hitungan.values,
            "Persentase (%)": persen.values,
        })
        chart_df = tabel_dist.set_index(kolom_dist)[["Jumlah"]]
        return {
            "teks": f"### Distribusi Nilai Kolom `{kolom_dist}`\nTotal nilai unik: **{df[kolom_dist].nunique(dropna=True)}**",
            "tabel": tabel_dist,
            "chart_df": chart_df,
            "judul_tabel": f"Distribusi {kolom_dist}",
        }

    # 7. Cek statistik (mean, median, min, max, std, mode) keseluruhan atau per kolom
    kata_stat = ["mean", "rata-rata", "rata rata", "median", "min", "minimal", "minimum",
                 "max", "maksimal", "maksimum", "std", "standar deviasi", "mode", "modus", "statistik", "ringkasan", "describe"]
    if _ada_kata_kunci(teks_kecil, kata_stat):
        target_stat_cols = [c for c in kolom_disebut if c in kolom_num] if kolom_disebut else kolom_num
        if kolom_disebut and not target_stat_cols:
            # Kolom yang disebut bertipe kategorikal
            col_kat = kolom_disebut[0]
            modus = df[col_kat].mode()
            nilai_modus = str(modus.iloc[0]) if not modus.empty else "-"
            hitungan = df[col_kat].value_counts().reset_index()
            hitungan.columns = [col_kat, "Jumlah"]
            return {
                "teks": f"Kolom **`{col_kat}`** bertipe kategorikal dengan **{df[col_kat].nunique()}** nilai unik. Modus: **{nilai_modus}**.",
                "tabel": hitungan.head(15),
                "chart_df": None,
                "judul_tabel": f"Statistik Kategori {col_kat}",
            }

        if not target_stat_cols:
            return {
                "teks": "Dataset ini tidak memiliki kolom numerik untuk dihitung mean/median/std.",
                "tabel": None,
                "chart_df": None,
                "judul_tabel": None,
            }

        baris_stat = []
        for col in target_stat_cols:
            seri = pd.to_numeric(df[col], errors="coerce").dropna()
            if seri.empty:
                continue
            modus = seri.mode()
            baris_stat.append({
                "Kolom": col,
                "Mean": round(float(seri.mean()), 4),
                "Median": round(float(seri.median()), 4),
                "Min": round(float(seri.min()), 4),
                "Max": round(float(seri.max()), 4),
                "Std": round(float(seri.std()), 4) if len(seri) > 1 else 0.0,
                "Mode": round(float(modus.iloc[0]), 4) if not modus.empty else None,
            })

        tabel_stat = pd.DataFrame(baris_stat)
        if len(baris_stat) == 1:
            r = baris_stat[0]
            teks = (
                f"### Statistik Kolom `{r['Kolom']}`\n"
                f"- **Mean:** {r['Mean']} | **Median:** {r['Median']} | **Mode:** {r['Mode']}\n"
                f"- **Min:** {r['Min']} | **Max:** {r['Max']} | **Std:** {r['Std']}"
            )
        else:
            teks = f"Berikut statistik lengkap (Mean, Median, Min, Max, Std, Mode) untuk **{len(baris_stat)} kolom numerik**:"

        return {
            "teks": teks,
            "tabel": tabel_stat,
            "chart_df": None,
            "judul_tabel": "Statistik Deskriptif Dataset",
        }

    # 7b. Cek preview N baris teratas atau terbawah
    if any(k in teks_kecil for k in ["teratas", "terbawah", "head", "tail", "tampilkan", "preview", "lihat data", "baris pertama", "baris terakhir"]):
        angka_cocok = re.search(r"\b(\d+)\b", teks_kecil)
        n = min(int(angka_cocok.group(1)), 100) if angka_cocok else 5
        if any(k in teks_kecil for k in ["terbawah", "tail", "terakhir"]):
            return {
                "teks": f"Berikut **{n} baris terbawah** dari dataset aktif:",
                "tabel": df.tail(n),
                "chart_df": None,
                "judul_tabel": f"{n} Baris Terbawah",
            }
        return {
            "teks": f"Berikut **{n} baris teratas** dari dataset aktif:",
            "tabel": df.head(n),
            "chart_df": None,
            "judul_tabel": f"{n} Baris Teratas",
        }

    # 8. Cek struktur dataset (baris, kolom, fitur X, target Y, tipe data) atau jawaban default
    tabel_struktur = pd.DataFrame({
        "Nama Kolom": df.columns,
        "Peran": [
            "Target (Y)" if c == target_col else ("Dibuang (Mirip ID)" if c in kolom_dibuang else "Fitur (X)")
            for c in df.columns
        ],
        "Jenis": ["Numerik" if c in kolom_num else "Kategorikal" for c in df.columns],
        "Unik": [int(df[c].nunique(dropna=True)) for c in df.columns],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
    })
    teks_struktur = (
        f"### Struktur Dataset Aktif\n"
        f"- **Jumlah Baris:** {len(df)} | **Jumlah Total Kolom:** {df.shape[1]}\n"
        f"- **Kolom Target (Y):** `{target_col}`\n"
        f"- **Jumlah Fitur (X):** {len(fitur_x)} kolom ({', '.join(f'`{c}`' for c in fitur_x)})\n"
        f"- **Tipe Data:** {len(kolom_num)} kolom numerik, {len(kolom_kat)} kolom kategorikal"
    )
    if kolom_dibuang:
        teks_struktur += f"\n- **Kolom Mirip ID (diabaikan saat training):** {', '.join(f'`{c}`' for c in kolom_dibuang)}"

    return {
        "teks": teks_struktur,
        "tabel": tabel_struktur,
        "chart_df": None,
        "judul_tabel": "Detail Kolom Dataset",
    }
