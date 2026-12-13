import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
)

from models.id3 import latih_id3
from models.kmeans import latih_kmeans
from models.knn import latih_knn
from models.naive_bayes import latih_naive_bayes
from models.perceptron import latih_perceptron
from models.regression import latih_regresi
from models.svm import latih_svm

SKENARIO_SPLIT = {
    "80:20": 0.20,
    "70:30": 0.30,
    "60:40": 0.40,
}

MAKS_KELAS_KLASIFIKASI = 20
NAMA_TARGET_UMUM = {
    "target", "label", "class", "kelas", "species", "diagnosis",
    "outcome", "status", "kategori", "hasil", "y", "output",
}
NAMA_TARGET_REGRESI = {
    "harga", "price", "nilai", "score", "pendapatan", "salary",
    "total", "jumlah", "target", "y", "output", "prediksi",
}
NAMA_ID_UMUM = {"id", "no", "index", "idx", "kode", "nim", "nik", "uuid"}


def pisahkan_tipe_fitur(df_fitur):
    """Memisahkan nama kolom menjadi daftar kolom numerik dan kategorikal."""
    numerik = []
    kategorikal = []

    for col in df_fitur.columns:
        seri = df_fitur[col]
        if pd.api.types.is_bool_dtype(seri):
            kategorikal.append(col)
        elif pd.api.types.is_numeric_dtype(seri):
            numerik.append(col)
        else:
            terisi = seri.notna().sum()
            konversi = pd.to_numeric(seri, errors="coerce")
            if terisi > 0 and konversi.notna().sum() >= 0.95 * terisi:
                numerik.append(col)
            else:
                kategorikal.append(col)

    return numerik, kategorikal


def _apakah_kolom_id(seri, nama_kolom):
    """Mengecek apakah kolom menyerupai ID unik yang tidak cocok jadi fitur atau target klasifikasi."""
    nama_kecil = str(nama_kolom).strip().lower()
    if nama_kecil in NAMA_ID_UMUM or nama_kecil.startswith("id_") or nama_kecil.endswith("_id"):
        if seri.nunique(dropna=True) >= 0.8 * max(len(seri), 1):
            return True

    jumlah_unik = seri.nunique(dropna=True)
    if len(seri) > 20 and jumlah_unik == len(seri):
        if not pd.api.types.is_float_dtype(seri):
            return True
    return False


def ambil_daftar_fitur(df, target_col=None):
    """Mengambil daftar kolom fitur X yang valid dan daftar kolom mirip-ID yang dibuang."""
    calon = [c for c in df.columns if c != target_col and not df[c].isna().all()]
    fitur_aktif = []
    kolom_dibuang = []

    for col in calon:
        if _apakah_kolom_id(df[col], col):
            kolom_dibuang.append(col)
        else:
            fitur_aktif.append(col)

    # Jika semua fitur terdeteksi seperti ID, pertahankan seluruh kolom calon agar tidak kosong
    if not fitur_aktif and calon:
        return calon, []
    return fitur_aktif, kolom_dibuang


def pilih_target_otomatis(df, mode_model="Auto-Router (Otomatis)"):
    """Memilih kolom target secara cerdas sesuai jenis model tanpa memaksa kolom terakhir jika tidak cocok."""
    if df is None or df.empty:
        return None, "Dataset kosong."

    kolom_valid = [c for c in df.columns if not df[c].isna().all() and df[c].nunique(dropna=True) >= 2]
    if not kolom_valid:
        return df.columns[-1], "Tidak ada kolom dengan minimal 2 nilai unik; memakai kolom terakhir."

    # 1. Jika model adalah Regresi, cek apakah ada kolom numerik kontinu terlebih dahulu
    if "Regresi" in str(mode_model):
        kandidat_regresi = []
        for col in kolom_valid:
            if pd.api.types.is_numeric_dtype(df[col]) and not _apakah_kolom_id(df[col], col):
                if df[col].nunique(dropna=True) > MAKS_KELAS_KLASIFIKASI:
                    kandidat_regresi.append(col)

        for col in reversed(kandidat_regresi):
            if str(col).strip().lower() in NAMA_TARGET_REGRESI:
                return col, f"Kolom '{col}' dipilih otomatis karena numerik kontinu dan cocok untuk Regresi."
        if kandidat_regresi:
            col = kandidat_regresi[-1]
            return col, f"Kolom '{col}' dipilih otomatis sebagai target numerik kontinu untuk Regresi."

    # 2. Cari kolom target klasifikasi yang valid (2 - 20 kelas unik dan bukan kolom ID)
    kandidat_klasifikasi = []
    for col in kolom_valid:
        if _apakah_kolom_id(df[col], col):
            continue
        jumlah_unik = df[col].nunique(dropna=True)
        if 2 <= jumlah_unik <= MAKS_KELAS_KLASIFIKASI:
            kandidat_klasifikasi.append(col)

    if kandidat_klasifikasi:
        # Prioritaskan nama kolom target yang umum (mis. target, label, class, species)
        for col in reversed(kandidat_klasifikasi):
            if str(col).strip().lower() in NAMA_TARGET_UMUM:
                return col, f"Kolom '{col}' dipilih otomatis (memiliki {df[col].nunique()} kelas unik)."
        col = kandidat_klasifikasi[-1]
        return col, f"Kolom '{col}' dipilih otomatis karena memiliki {df[col].nunique()} kelas unik (2–{MAKS_KELAS_KLASIFIKASI})."

    # 3. Fallback ke kolom numerik non-ID jika tidak ada kolom 2-20 kelas
    for col in reversed(kolom_valid):
        if pd.api.types.is_numeric_dtype(df[col]) and not _apakah_kolom_id(df[col], col):
            return col, f"Tidak ditemukan kolom 2–{MAKS_KELAS_KLASIFIKASI} kelas; memilih kolom numerik '{col}'."

    col = kolom_valid[-1]
    return col, f"Memilih kolom '{col}' sebagai fallback target."


def validasi_target_untuk_model(df, target_col, nama_model):
    """Memeriksa kecocokan kolom target yang dipilih dengan algoritma aktif."""
    if nama_model == "K-Means (Clustering)":
        return True, "clustering", "K-Means melakukan pengelompokan tanpa membutuhkan label target."

    if not target_col or target_col not in df.columns:
        return False, "klasifikasi", "Kolom target belum dipilih atau tidak ditemukan di dataset."

    seri = df[target_col].dropna()
    jumlah_unik = seri.nunique()
    if jumlah_unik < 2:
        return False, "klasifikasi", f"Kolom target '{target_col}' hanya memiliki {jumlah_unik} nilai unik (minimal 2)."

    apakah_numerik = pd.api.types.is_numeric_dtype(seri)
    if not apakah_numerik:
        konv = pd.to_numeric(seri, errors="coerce")
        if len(seri) > 0 and konv.notna().sum() >= 0.95 * len(seri):
            apakah_numerik = True

    if "Regresi" in nama_model:
        if apakah_numerik and jumlah_unik > MAKS_KELAS_KLASIFIKASI:
            return True, "regresi", f"Target '{target_col}' bersifat numerik kontinu ({jumlah_unik} nilai unik) -> Linear Regression."
        if jumlah_unik <= MAKS_KELAS_KLASIFIKASI:
            return True, "klasifikasi", f"Target '{target_col}' bersifat kategori/diskrit ({jumlah_unik} kelas) -> Logistic Regression."
        return (
            False,
            "regresi",
            f"Kolom '{target_col}' bertipe teks dengan {jumlah_unik} nilai unik. "
            "Pilih kolom angka untuk Linear Regression atau kolom 2–20 kelas untuk Logistic Regression.",
        )

    if jumlah_unik > MAKS_KELAS_KLASIFIKASI:
        return (
            False,
            "klasifikasi",
            f"Peringatan: Kolom target '{target_col}' memiliki {jumlah_unik} nilai unik (terlalu banyak / kontinu / mirip ID). "
            f"Model '{nama_model}' membutuhkan kolom target dengan 2–{MAKS_KELAS_KLASIFIKASI} kelas unik. "
            "Silakan ganti kolom target di sidebar atau pilih model Regresi / K-Means.",
        )

    return True, "klasifikasi", f"Target '{target_col}' valid untuk klasifikasi ({jumlah_unik} kelas)."


def _bisa_stratify(y, test_size):
    """Cek aman apakah stratified split memungkinkan (tiap kelas minimal 2 data)."""
    _, hitungan = np.unique(y, return_counts=True)
    if len(hitungan) < 2 or hitungan.min() < 2:
        return False
    n_test = int(round(len(y) * test_size))
    n_train = len(y) - n_test
    return n_test >= len(hitungan) and n_train >= len(hitungan)


def _buat_preprocessor_umum(kolom_numerik, kolom_kategorikal):
    """Membuat pipeline preprocessing standar: imputasi missing value + One-Hot Encoding."""
    langkah = []
    if kolom_numerik:
        langkah.append(("num", SimpleImputer(strategy="median"), kolom_numerik))
    if kolom_kategorikal:
        pipe_kat = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        langkah.append(("cat", pipe_kat, kolom_kategorikal))
    return ColumnTransformer(langkah, verbose_feature_names_out=False)


def _buat_preprocessor_diskrit(kolom_numerik, kolom_kategorikal, n_bins=5):
    """Membuat preprocessing diskrit (binning kuantil + ordinal) khusus Categorical NB."""
    langkah = []
    if kolom_numerik:
        pipe_num = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")),
        ])
        langkah.append(("num", pipe_num, kolom_numerik))
    if kolom_kategorikal:
        pipe_kat = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        langkah.append(("cat", pipe_kat, kolom_kategorikal))
    return ColumnTransformer(langkah, verbose_feature_names_out=False)


def _transform_diskrit(preprocessor, X_df, kolom_numerik, kolom_kategorikal):
    """Mengubah hasil transformasi diskrit agar nilai kategori tak dikenal (-1) aman bagi CategoricalNB."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arr = preprocessor.transform(X_df)

    if kolom_kategorikal:
        enc = preprocessor.named_transformers_["cat"].named_steps["ord"]
        for j, kategori in enumerate(enc.categories_):
            idx_kolom = len(kolom_numerik) + j
            mask_unknown = arr[:, idx_kolom] < 0
            arr[mask_unknown, idx_kolom] = len(kategori)

    arr = np.maximum(arr, 0).astype(int)
    return arr


def _siapkan_fitur_dan_target(df, target_col, tipe_tugas):
    """Membersihkan dataset, memisahkan fitur X, dan menyiapkan target Y."""
    data = df.dropna(axis=1, how="all").copy()

    if tipe_tugas != "clustering":
        data = data.dropna(subset=[target_col]).copy()

    if len(data) < 6:
        raise ValueError("Jumlah baris data valid terlalu sedikit (minimal 6 baris).")

    fitur_x, kolom_dibuang = ambil_daftar_fitur(
        data, target_col if target_col in data.columns else None
    )
    if not fitur_x:
        raise ValueError("Tidak ada kolom fitur X yang dapat digunakan.")

    X = data[fitur_x].copy()
    kolom_numerik, kolom_kategorikal = pisahkan_tipe_fitur(X)

    for col in kolom_numerik:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in kolom_kategorikal:
        seri = X[col].astype(object)
        X[col] = seri.where(seri.notna(), np.nan)

    fitur_x = list(X.columns)
    X = X.reset_index(drop=True)

    encoder_target = None
    if tipe_tugas == "clustering":
        y = np.zeros(len(X), dtype=int)
    elif tipe_tugas == "regresi":
        y = pd.to_numeric(data[target_col], errors="coerce").to_numpy(dtype=float)
        valid_mask = ~np.isnan(y)
        X = X.loc[valid_mask].reset_index(drop=True)
        y = y[valid_mask]
    else:
        encoder_target = LabelEncoder()
        y = encoder_target.fit_transform(data[target_col].astype(str))

    return X, y, encoder_target, fitur_x, kolom_numerik, kolom_kategorikal, kolom_dibuang


def _hitung_metrik(tipe_tugas, model, X_tr, y_tr, X_te, y_te, info_model):
    """Menghitung metrik evaluasi untuk data uji dan data latih."""
    if tipe_tugas == "clustering":
        label_tr = model.predict(X_tr)
        label_te = model.predict(X_te)
        scaler = model.named_steps["scaler"]
        X_tr_sc = scaler.transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        sil_tr = float(silhouette_score(X_tr_sc, label_tr)) if len(set(label_tr)) > 1 and len(X_tr_sc) > len(set(label_tr)) else 0.0
        sil_te = float(silhouette_score(X_te_sc, label_te)) if len(set(label_te)) > 1 and len(X_te_sc) > len(set(label_te)) else 0.0

        metrik = {
            "Silhouette Test": round(sil_te, 4),
            "Silhouette Train": round(sil_tr, 4),
            "Inertia": info_model.get("inertia", 0.0),
            "Jumlah Cluster": info_model.get("k_optimal", 0),
        }
        return metrik, label_te

    y_pred = model.predict(X_te)
    y_pred_tr = model.predict(X_tr)

    if tipe_tugas == "regresi":
        r2_te = float(r2_score(y_te, y_pred))
        r2_tr = float(r2_score(y_tr, y_pred_tr))
        rmse_te = float(root_mean_squared_error(y_te, y_pred))
        mae_te = float(mean_absolute_error(y_te, y_pred))
        metrik = {
            "R2": round(r2_te, 4),
            "RMSE": round(rmse_te, 4),
            "MAE": round(mae_te, 4),
            "R2 Train": round(r2_tr, 4),
        }
        return metrik, y_pred

    acc_te = float(accuracy_score(y_te, y_pred))
    acc_tr = float(accuracy_score(y_tr, y_pred_tr))
    prec_te = float(precision_score(y_te, y_pred, average="weighted", zero_division=0))
    rec_te = float(recall_score(y_te, y_pred, average="weighted", zero_division=0))
    f1_te = float(f1_score(y_te, y_pred, average="weighted", zero_division=0))

    metrik = {
        "Accuracy": round(acc_te, 4),
        "Precision": round(prec_te, 4),
        "Recall": round(rec_te, 4),
        "F1-Score": round(f1_te, 4),
        "Accuracy Train": round(acc_tr, 4),
    }
    return metrik, y_pred


def bagi_dan_latih(df, target_col, nama_model, varian_nb="otomatis", random_state=42):
    """Alur lengkap: Preprocessing -> Split 3 skenario -> Latih model -> Evaluasi & pilih terbaik."""
    # 1. Validasi kecocokan target dan model
    valid, tipe_tugas, pesan_validasi = validasi_target_untuk_model(df, target_col, nama_model)
    if not valid:
        raise ValueError(pesan_validasi)

    # 2. Preprocessing awal (bersihkan target, deteksi ID, pisahkan tipe kolom)
    X, y, encoder_target, fitur_x, kolom_num, kolom_kat, kolom_dibuang = _siapkan_fitur_dan_target(
        df, target_col, tipe_tugas
    )

    # Tentukan varian Naive Bayes jika dipilih otomatis dari komposisi fitur
    gunakan_nb_kat = False
    if "Naive Bayes" in nama_model:
        if varian_nb == "categorical":
            gunakan_nb_kat = True
        elif varian_nb == "gaussian":
            gunakan_nb_kat = False
        else:
            rasio_kat = len(kolom_kat) / max(len(fitur_x), 1)
            gunakan_nb_kat = rasio_kat >= 0.5

    baris_tabel = []
    detail_skenario = {}

    # 3. Jalankan 3 skenario train-test split (80:20, 70:30, 60:40)
    for nama_skenario, test_size in SKENARIO_SPLIT.items():
        strat = y if (tipe_tugas == "klasifikasi" and _bisa_stratify(y, test_size)) else None
        X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=strat
        )
        # Jika ada kelas baru yang hanya punya sedikit sampel, pastikan data train minimal memuat 2 kelas
        if tipe_tugas == "klasifikasi" and len(np.unique(y_tr)) < 2 and len(np.unique(y)) >= 2:
            for offset in range(1, 20):
                X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
                    X, y, test_size=test_size, random_state=random_state + offset, stratify=None
                )
                if len(np.unique(y_tr)) >= 2:
                    break

        # 4. Fit preprocessor HANYA pada data train untuk mencegah data leakage
        if gunakan_nb_kat:
            preprocessor = _buat_preprocessor_diskrit(kolom_num, kolom_kat, n_bins=5)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                preprocessor.fit(X_tr_raw)
            X_tr_proc = _transform_diskrit(preprocessor, X_tr_raw, kolom_num, kolom_kat)
            X_te_proc = _transform_diskrit(preprocessor, X_te_raw, kolom_num, kolom_kat)

            min_categories = []
            for j in range(len(kolom_num)):
                min_categories.append(max(5, int(X_tr_proc[:, j].max()) + 1))
            if kolom_kat:
                enc = preprocessor.named_transformers_["cat"].named_steps["ord"]
                for kategori in enc.categories_:
                    min_categories.append(len(kategori) + 1)

            nama_fitur_proc = list(fitur_x)
        else:
            preprocessor = _buat_preprocessor_umum(kolom_num, kolom_kat)
            X_tr_proc = preprocessor.fit_transform(X_tr_raw)
            X_te_proc = preprocessor.transform(X_te_raw)
            try:
                nama_fitur_proc = [str(c) for c in preprocessor.get_feature_names_out()]
            except Exception:
                nama_fitur_proc = [f"f_{i + 1}" for i in range(X_tr_proc.shape[1])]

        # 5. Latih model yang diambil dari folder models/
        if "Regresi" in nama_model:
            model, info_model = latih_regresi(X_tr_proc, y_tr, tipe=tipe_tugas)
        elif "KNN" in nama_model:
            model, info_model = latih_knn(X_tr_proc, y_tr)
        elif "Naive Bayes" in nama_model:
            if gunakan_nb_kat:
                model, info_model = latih_naive_bayes(
                    X_tr_proc, y_tr, varian="categorical", min_categories=min_categories
                )
            else:
                model, info_model = latih_naive_bayes(X_tr_proc, y_tr, varian="gaussian")
        elif "ID3" in nama_model:
            model, info_model = latih_id3(X_tr_proc, y_tr, nama_fitur=nama_fitur_proc)
        elif "K-Means" in nama_model:
            model, info_model = latih_kmeans(X_tr_proc)
        elif "SVM" in nama_model:
            model, info_model = latih_svm(X_tr_proc, y_tr)
        elif "Perceptron" in nama_model:
            model, info_model = latih_perceptron(X_tr_proc, y_tr)
        else:
            raise ValueError(f"Model '{nama_model}' tidak dikenali.")

        # 6. Hitung metrik evaluasi
        metrik, y_pred = _hitung_metrik(tipe_tugas, model, X_tr_proc, y_tr, X_te_proc, y_te, info_model)

        # Hitung pusat & ambang jarak per kelas untuk deteksi data di luar kelas (penemuan baru)
        info_jarak = None
        if tipe_tugas == "klasifikasi":
            rata = X_tr_proc.mean(axis=0)
            std = np.where(X_tr_proc.std(axis=0) > 1e-6, X_tr_proc.std(axis=0), 1.0)
            X_norm = (X_tr_proc - rata) / std
            pusat_kelas = {}
            daftar_jarak = []
            for k_idx in np.unique(y_tr):
                anggota = X_norm[y_tr == k_idx]
                pusat = anggota.mean(axis=0)
                pusat_kelas[int(k_idx)] = pusat
                jarak_k = np.linalg.norm(anggota - pusat, axis=1)
                daftar_jarak.extend(jarak_k.tolist())
            ambang = float(np.percentile(daftar_jarak, 95)) if daftar_jarak else 2.0
            info_jarak = {
                "rata": rata,
                "std": std,
                "pusat_kelas": pusat_kelas,
                "ambang": max(ambang, 1.0),
            }

        baris = {
            "Skenario": nama_skenario,
            "Data Train": len(X_tr_raw),
            "Data Test": len(X_te_raw),
            "Stratified": "Ya" if strat is not None else "Tidak",
            **metrik,
            "Parameter": info_model.get("parameter", "-"),
        }
        baris_tabel.append(baris)

        detail_skenario[nama_skenario] = {
            "model": model,
            "preprocessor": preprocessor,
            "gunakan_diskrit": gunakan_nb_kat,
            "info_model": info_model,
            "info_jarak": info_jarak,
            "nama_fitur_proc": nama_fitur_proc,
            "y_test": y_te,
            "y_pred": y_pred,
            "n_train": len(X_tr_raw),
            "n_test": len(X_te_raw),
            "stratified": strat is not None,
            "metrik": metrik,
        }

    tabel_evaluasi = pd.DataFrame(baris_tabel)

    # 7. Pilih skenario terbaik sesuai metrik utama
    if tipe_tugas == "regresi":
        idx_terbaik = int(tabel_evaluasi["R2"].idxmax())
        kolom_skor_utama = "R2"
    elif tipe_tugas == "clustering":
        idx_terbaik = int(tabel_evaluasi["Silhouette Test"].idxmax())
        kolom_skor_utama = "Silhouette Test"
    else:
        idx_terbaik = int(tabel_evaluasi["Accuracy"].idxmax())
        kolom_skor_utama = "Accuracy"

    ringkasan_terbaik = tabel_evaluasi.loc[idx_terbaik].to_dict()
    skenario_terbaik = ringkasan_terbaik["Skenario"]

    return {
        "nama_model": nama_model,
        "tipe_tugas": tipe_tugas,
        "kolom_skor_utama": kolom_skor_utama,
        "target_col": target_col,
        "fitur_x": fitur_x,
        "kolom_numerik": kolom_num,
        "kolom_kategorikal": kolom_kat,
        "kolom_dibuang": kolom_dibuang,
        "class_names": [str(c) for c in encoder_target.classes_] if encoder_target is not None else [],
        "encoder_target": encoder_target,
        "tabel_evaluasi": tabel_evaluasi,
        "skenario_terbaik": skenario_terbaik,
        "ringkasan_terbaik": ringkasan_terbaik,
        "detail_skenario": detail_skenario,
        "pesan_validasi": pesan_validasi,
    }


def prediksi_data_baru(hasil_evaluasi, df_input_baru):
    """Memprediksi nilai target Y untuk baris data baru menggunakan model skenario terbaik."""
    skenario = hasil_evaluasi["skenario_terbaik"]
    detail = hasil_evaluasi["detail_skenario"][skenario]
    model = detail["model"]
    preprocessor = detail["preprocessor"]
    fitur_x = hasil_evaluasi["fitur_x"]
    kolom_num = hasil_evaluasi["kolom_numerik"]
    kolom_kat = hasil_evaluasi["kolom_kategorikal"]

    # Susun DataFrame sesuai urutan kolom fitur model
    X_baru = df_input_baru[fitur_x].copy()
    for col in kolom_num:
        X_baru[col] = pd.to_numeric(X_baru[col], errors="coerce")
    for col in kolom_kat:
        X_baru[col] = X_baru[col].astype(object)

    if detail["gunakan_diskrit"]:
        X_proc = _transform_diskrit(preprocessor, X_baru, kolom_num, kolom_kat)
    else:
        X_proc = preprocessor.transform(X_baru)

    pred_angka = model.predict(X_proc)

    di_luar_kelas = False
    if hasil_evaluasi["tipe_tugas"] == "clustering":
        hasil_label = f"Cluster {int(pred_angka[0])}"
        probabilitas = None
    elif hasil_evaluasi["tipe_tugas"] == "regresi":
        hasil_label = round(float(pred_angka[0]), 4)
        probabilitas = None
    else:
        encoder = hasil_evaluasi["encoder_target"]
        kelas_pred_idx = int(pred_angka[0])
        hasil_label = str(encoder.inverse_transform([kelas_pred_idx])[0])
        probabilitas = None
        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(X_proc)[0]
                if hasattr(model, "classes_"):
                    kelas_model = encoder.inverse_transform(model.classes_.astype(int))
                else:
                    kelas_model = encoder.classes_
                probabilitas = {
                    str(kelas): round(float(p), 4)
                    for kelas, p in zip(kelas_model, probs)
                }
            except Exception:
                probabilitas = None

        info_jarak = detail.get("info_jarak")
        if info_jarak and kelas_pred_idx in info_jarak["pusat_kelas"]:
            x_norm = (X_proc[0] - info_jarak["rata"]) / info_jarak["std"]
            jarak = float(np.linalg.norm(x_norm - info_jarak["pusat_kelas"][kelas_pred_idx]))
            if jarak > info_jarak["ambang"] * 1.35:
                di_luar_kelas = True

        if probabilitas and max(probabilitas.values()) < 0.55:
            di_luar_kelas = True

    return {
        "hasil_prediksi": hasil_label,
        "probabilitas": probabilitas,
        "di_luar_kelas": di_luar_kelas,
        "skenario_dipakai": skenario,
        "model_dipakai": hasil_evaluasi["nama_model"],
    }


def buat_target_cluster_otomatis(df, nama_kolom_target="kelas_cluster", abaikan_kolom=None):
    """Membentuk kolom kelas/target baru otomatis menggunakan K-Means pada dataset apa pun."""
    if df is None or len(df) < 4:
        raise ValueError("Dataset membutuhkan minimal 4 baris untuk membentuk kelas cluster otomatis.")

    data = df.copy()
    kolom_kecuali = set(abaikan_kolom or [])
    if nama_kolom_target in data.columns:
        kolom_kecuali.add(nama_kolom_target)

    fitur_x, _ = ambil_daftar_fitur(data.drop(columns=list(kolom_kecuali), errors="ignore"), None)
    if not fitur_x:
        raise ValueError("Tidak ada fitur yang dapat dipakai untuk clustering.")

    X = data[fitur_x].copy()
    kolom_num, kolom_kat = pisahkan_tipe_fitur(X)
    for col in kolom_num:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in kolom_kat:
        seri = X[col].astype(object)
        X[col] = seri.where(seri.notna(), np.nan)

    preprocessor = _buat_preprocessor_umum(kolom_num, kolom_kat)
    X_proc = preprocessor.fit_transform(X)

    model_km, info_km = latih_kmeans(X_proc, k_min=2, k_max=min(6, max(2, len(data) // 2)))
    label_angka = model_km.predict(X_proc)
    data[nama_kolom_target] = [f"Kelas_{int(c) + 1}" for c in label_angka]
    return data, info_km
