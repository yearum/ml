import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


def buat_model_knn(k=5):
    """Inisialisasi pipeline MinMaxScaler dan KNeighborsClassifier."""
    return Pipeline([
        ("scaler", MinMaxScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])


def latih_knn(X_train, y_train, k_maks=20):
    """Mencari K terbaik (1-20) pada data latih lalu melatih KNN."""
    # 1. Tentukan batas K yang aman sesuai jumlah sampel per kelas
    jumlah_data = len(X_train)
    _, hitungan_kelas = np.unique(y_train, return_counts=True)
    kelas_terkecil = int(hitungan_kelas.min()) if len(hitungan_kelas) > 0 else 1
    n_splits = min(5, kelas_terkecil)

    kurva_k = []
    if n_splits >= 2 and jumlah_data >= 6:
        # Batas maksimum K tidak boleh melebihi jumlah data per fold train
        batas_k = min(k_maks, int(jumlah_data * (n_splits - 1) / n_splits))
        daftar_k = list(range(1, max(2, batas_k + 1)))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        # 2. Uji setiap kandidat K dengan cross-validation di data latih
        for k in daftar_k:
            kandidat = buat_model_knn(k=k)
            skor = float(cross_val_score(kandidat, X_train, y_train, cv=cv).mean())
            kurva_k.append({"K": k, "Skor CV": round(skor, 4)})

        baris_terbaik = max(kurva_k, key=lambda item: item["Skor CV"])
        k_terbaik = baris_terbaik["K"]
        metode_pilih = f"Cross-Validation {n_splits}-fold pada data train"
    else:
        k_terbaik = min(3, max(1, jumlah_data))
        kurva_k.append({"K": k_terbaik, "Skor CV": 0.0})
        metode_pilih = "Default (data latih terlalu sedikit untuk CV)"

    # 3. Latih model final dengan K terbaik pada seluruh data latih
    model = buat_model_knn(k=k_terbaik)
    model.fit(X_train, y_train)

    info = {
        "k_terbaik": k_terbaik,
        "kurva_k": kurva_k,
        "metode_pilih": metode_pilih,
        "parameter": f"K = {k_terbaik}, Scaler = MinMaxScaler",
    }
    return model, info
