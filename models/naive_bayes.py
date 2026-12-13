from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def buat_model_naive_bayes(varian="gaussian", alpha=1.0, min_categories=None):
    """Inisialisasi model GaussianNB atau CategoricalNB."""
    if varian == "categorical":
        return CategoricalNB(alpha=alpha, min_categories=min_categories)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("nb", GaussianNB()),
    ])


def latih_naive_bayes(X_train, y_train, varian="gaussian", alpha=1.0, min_categories=None):
    """Melatih model Naive Bayes (Gaussian atau Categorical) pada data latih."""
    # 1. Pilih varian Naive Bayes sesuai karakteristik fitur
    model = buat_model_naive_bayes(
        varian=varian,
        alpha=alpha,
        min_categories=min_categories,
    )

    # 2. Latih model pada data latih
    model.fit(X_train, y_train)

    # 3. Simpan informasi parameter model
    if varian == "categorical":
        nama_varian = "Categorical Naive Bayes"
        param_teks = f"CategoricalNB (alpha={alpha})"
    else:
        nama_varian = "Gaussian Naive Bayes"
        nb = model.named_steps["nb"]
        param_teks = f"GaussianNB (var_smoothing={nb.var_smoothing:g})"

    info = {
        "varian": nama_varian,
        "parameter": param_teks,
    }
    return model, info
