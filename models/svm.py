import warnings

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def buat_model_svm(kernel="rbf", C=1.0):
    """Inisialisasi pipeline StandardScaler dan SVC."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svc = SVC(kernel=kernel, C=C, probability=True, random_state=42)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", svc),
    ])


def latih_svm(X_train, y_train, kernel="rbf", C=1.0):
    """Melatih model Support Vector Machine (SVM) pada data latih."""
    # 1. Buat pipeline StandardScaler + SVC
    model = buat_model_svm(kernel=kernel, C=C)

    # 2. Latih model pada data latih
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)

    # 3. Ambil informasi jumlah support vector
    svc = model.named_steps["svm"]
    total_sv = int(svc.n_support_.sum())

    info = {
        "kernel": kernel,
        "C": C,
        "jumlah_support_vector": total_sv,
        "parameter": f"kernel='{kernel}', C={C}, SV={total_sv}",
    }
    return model, info
