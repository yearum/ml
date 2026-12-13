import warnings

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from sklearn.linear_model import Perceptron
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def buat_model_perceptron(max_iter=1000):
    """Inisialisasi pipeline StandardScaler dan Perceptron."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("perceptron", Perceptron(max_iter=max_iter, tol=1e-3, random_state=42)),
    ])


def latih_perceptron(X_train, y_train, max_iter=1000):
    """Melatih model Perceptron pada data latih."""
    # 1. Buat pipeline StandardScaler + Perceptron
    model = buat_model_perceptron(max_iter=max_iter)

    # 2. Latih model pada data latih
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)

    # 3. Ekstrak bobot, bias, dan jumlah iterasi
    perc = model.named_steps["perceptron"]
    info = {
        "bobot": perc.coef_.tolist(),
        "bias": perc.intercept_.tolist(),
        "iterasi": int(perc.n_iter_),
        "parameter": f"max_iter={max_iter}, iterasi={int(perc.n_iter_)}",
    }
    return model, info


def buat_dot_perceptron(nama_fitur, bobot=None, bias=None, maks_fitur=6):
    """Membuat diagram arsitektur Perceptron dalam format Graphviz DOT."""
    daftar_nama = [str(f) for f in nama_fitur]
    indeks = list(range(len(daftar_nama)))

    if bobot is not None and len(bobot) == len(daftar_nama):
        indeks.sort(key=lambda i: abs(bobot[i]), reverse=True)

    tampil = indeks[:maks_fitur]
    tersembunyi = max(0, len(daftar_nama) - maks_fitur)

    baris = [
        "digraph Perceptron {",
        'rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.85;',
        'node [fontname="Helvetica", fontsize=11, style=filled, color="#455a64"];',
        'edge [fontname="Helvetica", fontsize=10, color="#607d8b"];',
    ]

    for urutan, i in enumerate(tampil):
        label_fitur = daftar_nama[i][:18] + ("..." if len(daftar_nama[i]) > 18 else "")
        label_fitur = label_fitur.replace('"', "'")
        baris.append(
            f'x{urutan} [label="{label_fitur}\\n(x{urutan + 1})", shape=ellipse, fillcolor="#bbdefb"];'
        )

    if tersembunyi > 0:
        baris.append(
            f'more [label="... +{tersembunyi} fitur lainnya", shape=plaintext, fillcolor="transparent"];'
        )

    teks_bias = "Bias (b)" if bias is None else f"Bias (b)\\n{bias:.3f}"
    baris.append(f'bias [label="{teks_bias}", shape=box, fillcolor="#ffe0b2"];')
    baris.append('sum [label="Summation\\nz = Σ w·x + b", shape=circle, fillcolor="#c8e6c9"];')
    baris.append(
        'step [label="Step Activation\\nŷ = 1 jika z ≥ 0\\nselain itu 0", shape=box, '
        'style="rounded,filled", fillcolor="#e1bee7"];'
    )
    baris.append('out [label="Output\\nŷ (Kelas)", shape=doublecircle, fillcolor="#ffcdd2"];')

    for urutan, i in enumerate(tampil):
        if bobot is not None and len(bobot) == len(daftar_nama):
            label_w = f"w{urutan + 1} = {bobot[i]:.3f}"
        else:
            label_w = f"w{urutan + 1}"
        baris.append(f'x{urutan} -> sum [label="{label_w}"];')

    if tersembunyi > 0:
        baris.append('more -> sum [style=dashed, label="..."];')

    baris.append("bias -> sum;")
    baris.append("sum -> step;")
    baris.append("step -> out;")
    baris.append("}")
    return "\n".join(baris)


def buat_gambar_perceptron(nama_fitur, bobot=None, bias=None, maks_fitur=6):
    """Membuat diagram arsitektur Perceptron menggunakan Matplotlib."""
    daftar_nama = [str(f) for f in nama_fitur]
    indeks = list(range(len(daftar_nama)))

    if bobot is not None and len(bobot) == len(daftar_nama):
        indeks.sort(key=lambda i: abs(bobot[i]), reverse=True)

    tampil = indeks[:maks_fitur]
    tersembunyi = max(0, len(daftar_nama) - maks_fitur)
    jumlah_node = len(tampil) + (1 if tersembunyi > 0 else 0)

    fig, ax = plt.subplots(figsize=(9, max(4.2, jumlah_node * 0.75)))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, jumlah_node + 1.5)
    ax.axis("off")

    y_tengah = (jumlah_node + 1.5) / 2

    # 1. Gambar node input (x) dan panah bobot (w) ke node Summation
    for pos, idx_fitur in enumerate(tampil):
        y = jumlah_node - pos + 0.5
        nama = daftar_nama[idx_fitur]
        if len(nama) > 16:
            nama = nama[:15] + "..."

        box = FancyBboxPatch(
            (0.4, y - 0.28), 2.1, 0.56,
            boxstyle="round,pad=0.08", facecolor="#dbeafe", edgecolor="#2563eb", linewidth=1.2
        )
        ax.add_patch(box)
        ax.text(1.45, y, f"x{pos + 1}: {nama}", ha="center", va="center", fontsize=8.5)

        if bobot is not None and len(bobot) == len(daftar_nama):
            teks_w = f"w{pos + 1}={bobot[idx_fitur]:.2f}"
        else:
            teks_w = f"w{pos + 1}"

        ax.annotate(
            "", xy=(4.3, y_tengah), xytext=(2.6, y),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2)
        )
        ax.text(3.35, (y + y_tengah) / 2 + 0.08, teks_w, fontsize=8, color="#1e293b", ha="center")

    if tersembunyi > 0:
        y_more = 0.7
        ax.text(1.45, y_more, f"... +{tersembunyi} fitur lainnya", ha="center", va="center",
                fontsize=8.5, style="italic", color="#64748b")
        ax.annotate(
            "", xy=(4.3, y_tengah), xytext=(2.5, y_more),
            arrowprops=dict(arrowstyle="->", linestyle="dashed", color="#94a3b8", lw=1.0)
        )

    # 2. Gambar node Bias
    teks_bias = "Bias (b)" if bias is None else f"Bias (b)\n{bias:.2f}"
    bias_box = FancyBboxPatch(
        (4.1, 0.3), 1.4, 0.65,
        boxstyle="round,pad=0.08", facecolor="#ffedd5", edgecolor="#ea580c", linewidth=1.2
    )
    ax.add_patch(bias_box)
    ax.text(4.8, 0.62, teks_bias, ha="center", va="center", fontsize=8.5)
    ax.annotate(
        "", xy=(4.8, y_tengah - 0.55), xytext=(4.8, 1.0),
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.2)
    )

    # 3. Gambar node Summation (z)
    sum_circle = Circle((4.8, y_tengah), 0.52, facecolor="#dcfce7", edgecolor="#16a34a", linewidth=1.5)
    ax.add_patch(sum_circle)
    ax.text(4.8, y_tengah, "Σ w·x + b", ha="center", va="center", fontsize=8.5, fontweight="bold")

    # 4. Gambar node Step Activation
    ax.annotate("", xy=(6.2, y_tengah), xytext=(5.35, y_tengah),
                arrowprops=dict(arrowstyle="->", color="#334155", lw=1.5))
    act_box = FancyBboxPatch(
        (6.25, y_tengah - 0.45), 1.65, 0.9,
        boxstyle="round,pad=0.08", facecolor="#f3e8ff", edgecolor="#9333ea", linewidth=1.4
    )
    ax.add_patch(act_box)
    ax.text(7.08, y_tengah, "Aktivasi Step\nz >= 0 -> 1", ha="center", va="center", fontsize=8.5)

    # 5. Gambar node Output
    ax.annotate("", xy=(8.55, y_tengah), xytext=(7.95, y_tengah),
                arrowprops=dict(arrowstyle="->", color="#334155", lw=1.5))
    out_circle = Circle((9.05, y_tengah), 0.45, facecolor="#fee2e2", edgecolor="#dc2626", linewidth=1.5)
    ax.add_patch(out_circle)
    ax.text(9.05, y_tengah, "ŷ\n(Kelas)", ha="center", va="center", fontsize=8.5, fontweight="bold")

    ax.set_title(
        f"Arsitektur Perceptron ({len(daftar_nama)} Fitur Input)",
        fontsize=11, fontweight="bold", pad=10
    )
    fig.tight_layout()
    return fig
