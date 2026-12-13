from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def buat_model_regresi(tipe="klasifikasi"):
    """Inisialisasi model Linear Regression atau Logistic Regression."""
    if tipe == "regresi":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("regresi", LinearRegression()),
        ])
    else:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("regresi", LogisticRegression(max_iter=1000, random_state=42)),
        ])
    return model


def latih_regresi(X_train, y_train, tipe="klasifikasi"):
    """Melatih model regresi pada data latih yang sudah dibagi."""
    # 1. Buat pipeline scaler + model regresi
    model = buat_model_regresi(tipe=tipe)

    # 2. Latih model pada data latih
    model.fit(X_train, y_train)

    # 3. Ambil informasi parameter model
    estimator = model.named_steps["regresi"]
    if tipe == "regresi":
        nama_varian = "Linear Regression"
        param_teks = "LinearRegression (OLS + StandardScaler)"
    else:
        nama_varian = "Logistic Regression"
        param_teks = f"LogisticRegression (max_iter={estimator.max_iter})"

    info = {
        "varian": nama_varian,
        "parameter": param_teks,
        "koefisien": estimator.coef_.tolist() if hasattr(estimator, "coef_") else [],
        "intercept": estimator.intercept_.tolist()
        if hasattr(estimator.intercept_, "tolist")
        else float(estimator.intercept_),
    }
    return model, info
