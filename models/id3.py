from sklearn.tree import DecisionTreeClassifier


def buat_model_id3(max_depth=None):
    """Inisialisasi Decision Tree dengan kriteria Entropy (algoritma ID3)."""
    return DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        random_state=42,
    )


def latih_id3(X_train, y_train, nama_fitur=None, max_depth=None):
    """Melatih model ID3 (Decision Tree Entropy) dan mengambil feature importance."""
    # 1. Buat dan latih model Decision Tree berbasis entropy
    model = buat_model_id3(max_depth=max_depth)
    model.fit(X_train, y_train)

    # 2. Susun tabel feature importance dari yang paling berpengaruh
    if nama_fitur is None or len(nama_fitur) != X_train.shape[1]:
        nama_fitur = [f"fitur_{i + 1}" for i in range(X_train.shape[1])]

    daftar_penting = []
    for nama, nilai in zip(nama_fitur, model.feature_importances_):
        daftar_penting.append({"Fitur": str(nama), "Importance": round(float(nilai), 4)})
    daftar_penting.sort(key=lambda item: item["Importance"], reverse=True)

    kedalaman = int(model.get_depth())
    jumlah_daun = int(model.get_n_leaves())

    info = {
        "feature_importance": daftar_penting,
        "kedalaman": kedalaman,
        "jumlah_daun": jumlah_daun,
        "parameter": f"criterion='entropy', depth={kedalaman}, leaves={jumlah_daun}",
    }
    return model, info
