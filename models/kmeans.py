from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def buat_model_kmeans(n_clusters=3):
    """Inisialisasi pipeline StandardScaler dan KMeans."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=n_clusters, random_state=42, n_init=10)),
    ])


def latih_kmeans(X_train, k_min=2, k_max=8):
    """Mencari jumlah cluster optimal dengan Silhouette Score lalu melatih K-Means."""
    # 1. Normalisasi data latih agar skala fitur seragam
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    jumlah_data = len(X_scaled)
    batas_atas = min(k_max, jumlah_data - 1)
    kurva_k = []

    # 2. Cari jumlah cluster K terbaik menggunakan Silhouette Score
    if batas_atas >= k_min:
        k_terbaik = k_min
        skor_terbaik = -1.0

        for k in range(k_min, batas_atas + 1):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            label = km.fit_predict(X_scaled)
            if len(set(label)) > 1:
                skor = float(silhouette_score(X_scaled, label))
            else:
                skor = -1.0
            kurva_k.append({
                "K": k,
                "Silhouette": round(skor, 4),
                "Inertia": round(float(km.inertia_), 2),
            })
            if skor > skor_terbaik:
                skor_terbaik = skor
                k_terbaik = k
    else:
        k_terbaik = max(1, min(2, jumlah_data))
        skor_terbaik = 0.0

    # 3. Latih pipeline K-Means final dengan jumlah cluster optimal
    model = buat_model_kmeans(n_clusters=k_terbaik)
    model.fit(X_train)
    km_final = model.named_steps["kmeans"]

    info = {
        "k_optimal": k_terbaik,
        "skor_silhouette": round(skor_terbaik, 4),
        "inertia": round(float(km_final.inertia_), 2),
        "label_train": km_final.labels_.tolist(),
        "kurva_k": kurva_k,
        "parameter": f"n_clusters={k_terbaik}, Silhouette={skor_terbaik:.4f}",
    }
    return model, info
