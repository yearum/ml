import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans

FITUR_GAMBAR = [
    "width", "height", "aspect_ratio",
    "r_mean", "g_mean", "b_mean",
    "r_std", "g_std", "b_std",
    "h_mean", "s_mean", "v_mean",
    "fg_r_mean", "fg_g_mean", "fg_b_mean",
    "fg_h_mean", "fg_s_mean", "fg_v_mean",
    "brightness", "contrast",
]


def baca_gambar(sumber):
    """Membaca file gambar upload menjadi objek PIL Image RGB."""
    img = Image.open(sumber)
    return img.convert("RGB")


def ekstrak_statistik_gambar(img_rgb):
    """Mengekstrak dimensi, statistik RGB, HSV, fitur objek utama, brightness, dan kontras gambar."""
    width, height = img_rgb.size
    arr_rgb = np.asarray(img_rgb, dtype=np.float32)
    arr_hsv = np.asarray(img_rgb.convert("HSV"), dtype=np.float32)
    arr_gray = np.asarray(img_rgb.convert("L"), dtype=np.float32)

    # Pisahkan piksel objek utama dari latar belakang putih/terang agar warna bunga tetap terbaca
    mask_objek = (arr_rgb[:, :, 0] < 240) | (arr_rgb[:, :, 1] < 240) | (arr_rgb[:, :, 2] < 240)
    if mask_objek.sum() < 20:
        mask_objek = np.ones((height, width), dtype=bool)

    fg_rgb = arr_rgb[mask_objek]
    fg_hsv = arr_hsv[mask_objek]

    statistik = {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": round(width / max(height, 1), 4),
        "r_mean": round(float(arr_rgb[:, :, 0].mean()), 2),
        "g_mean": round(float(arr_rgb[:, :, 1].mean()), 2),
        "b_mean": round(float(arr_rgb[:, :, 2].mean()), 2),
        "r_std": round(float(arr_rgb[:, :, 0].std()), 2),
        "g_std": round(float(arr_rgb[:, :, 1].std()), 2),
        "b_std": round(float(arr_rgb[:, :, 2].std()), 2),
        "h_mean": round(float(arr_hsv[:, :, 0].mean()), 2),
        "s_mean": round(float(arr_hsv[:, :, 1].mean()), 2),
        "v_mean": round(float(arr_hsv[:, :, 2].mean()), 2),
        "fg_r_mean": round(float(fg_rgb[:, 0].mean()), 2),
        "fg_g_mean": round(float(fg_rgb[:, 1].mean()), 2),
        "fg_b_mean": round(float(fg_rgb[:, 2].mean()), 2),
        "fg_h_mean": round(float(fg_hsv[:, 0].mean()), 2),
        "fg_s_mean": round(float(fg_hsv[:, 1].mean()), 2),
        "fg_v_mean": round(float(fg_hsv[:, 2].mean()), 2),
        "brightness": round(float(arr_gray.mean()), 2),
        "contrast": round(float(arr_gray.std()), 2),
    }
    return statistik


def segmentasi_warna_kmeans(img_rgb, jumlah_cluster=5):
    """Mengelompokkan piksel gambar dengan K-Means untuk menemukan warna dominan."""
    # 1. Perkecil gambar sementara agar proses K-Means cepat
    img_kecil = img_rgb.copy()
    img_kecil.thumbnail((140, 140))
    arr_kecil = np.asarray(img_kecil, dtype=np.float32)
    piksel = arr_kecil.reshape(-1, 3)

    # 2. Jalankan K-Means pada piksel RGB
    k = min(jumlah_cluster, max(1, len(np.unique(piksel, axis=0))))
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    label = kmeans.fit_predict(piksel)
    pusat = np.clip(np.round(kmeans.cluster_centers_), 0, 255).astype(int)

    # 3. Hitung proporsi tiap cluster warna dan urutkan dari paling dominan
    _, hitungan = np.unique(label, return_counts=True)
    total_piksel = len(label)
    daftar_warna = []
    for idx in np.argsort(-hitungan):
        r, g, b = [int(v) for v in pusat[idx]]
        persen = round(float(hitungan[idx] / total_piksel * 100), 2)
        kode_hex = f"#{r:02X}{g:02X}{b:02X}"
        daftar_warna.append({
            "Warna (HEX)": kode_hex,
            "R": r,
            "G": g,
            "B": b,
            "Proporsi (%)": persen,
        })

    # 4. Bentuk gambar hasil segmentasi sesuai warna centroid
    arr_asli = np.asarray(img_rgb, dtype=np.float32)
    h, w, _ = arr_asli.shape
    label_full = kmeans.predict(arr_asli.reshape(-1, 3))
    gambar_seg = pusat[label_full].reshape(h, w, 3).astype(np.uint8)

    return {
        "gambar_segmentasi": Image.fromarray(gambar_seg),
        "tabel_warna": pd.DataFrame(daftar_warna),
        "pusat_warna": pusat,
    }


def buat_visualisasi_gambar(img_rgb, hasil_seg):
    """Membuat figure Matplotlib berisi gambar asli, segmentasi K-Means, dan histogram RGB."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    # Panel 1: Gambar Asli
    axes[0].imshow(img_rgb)
    axes[0].set_title("Gambar Asli")
    axes[0].axis("off")

    # Panel 2: Segmentasi K-Means
    axes[1].imshow(hasil_seg["gambar_segmentasi"])
    axes[1].set_title(f"Segmentasi K-Means ({len(hasil_seg['tabel_warna'])} Warna)")
    axes[1].axis("off")

    # Panel 3: Histogram RGB
    arr = np.asarray(img_rgb)
    for ch, warna, nama in [(0, "red", "Red"), (1, "green", "Green"), (2, "blue", "Blue")]:
        hist, bins = np.histogram(arr[:, :, ch], bins=32, range=(0, 256))
        axes[2].plot(bins[:-1], hist, color=warna, label=nama, linewidth=1.6)
    axes[2].set_title("Histogram Warna RGB")
    axes[2].set_xlabel("Intensitas (0–255)")
    axes[2].set_ylabel("Jumlah Piksel")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    return fig


def buat_bar_warna_dominan(tabel_warna):
    """Membuat grafik batang proporsi warna dominan dengan Matplotlib."""
    fig, ax = plt.subplots(figsize=(7, 2.5))
    warna_hex = tabel_warna["Warna (HEX)"].tolist()
    persen = tabel_warna["Proporsi (%)"].tolist()
    y_pos = np.arange(len(warna_hex))

    bars = ax.barh(y_pos, persen, color=warna_hex, edgecolor="#334155")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(warna_hex, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Proporsi (%)")
    ax.set_title("Palet Warna Dominan (K-Means)")
    for bar, p in zip(bars, persen):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", fontsize=8.5)
    ax.set_xlim(0, max(persen, default=10) * 1.18)
    fig.tight_layout()
    return fig


def buat_dataset_gambar(daftar_gambar_berlabel):
    """Mengonversi kumpulan gambar berlabel menjadi DataFrame fitur untuk training ML."""
    baris = []
    for item in daftar_gambar_berlabel:
        img_rgb = baca_gambar(item["file"])
        fitur = ekstrak_statistik_gambar(img_rgb)
        fitur["label"] = str(item["label"]).strip()
        baris.append(fitur)
    return pd.DataFrame(baris)


def apakah_dataset_fitur_gambar(df):
    """Mengecek apakah DataFrame aktif memiliki seluruh kolom fitur gambar."""
    if df is None or df.empty:
        return False
    return set(FITUR_GAMBAR).issubset(set(df.columns))
