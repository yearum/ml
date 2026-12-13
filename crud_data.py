import numpy as np
import pandas as pd
import streamlit as st

from split_evaluasi import pisahkan_tipe_fitur


def tabel_perbandingan_sebelum_sesudah(tabel_sebelum, tabel_sesudah, kolom_skor):
    """Menyusun tabel perbandingan metrik utama sebelum vs sesudah tambah data."""
    if tabel_sebelum is None or tabel_sesudah is None:
        return None
    if kolom_skor not in tabel_sebelum.columns or kolom_skor not in tabel_sesudah.columns:
        return None

    gabung = pd.merge(
        tabel_sebelum[["Skenario", kolom_skor]],
        tabel_sesudah[["Skenario", kolom_skor]],
        on="Skenario",
        suffixes=(" Sebelum", " Sesudah"),
    )
    kol_a = f"{kolom_skor} Sebelum"
    kol_b = f"{kolom_skor} Sesudah"
    gabung["Selisih"] = (gabung[kol_b] - gabung[kol_a]).round(4)
    return gabung


def buat_baris_lengkap_untuk_df(df, target_col, input_fitur, nilai_prediksi):
    """Membentuk 1 baris DataFrame lengkap sesuai urutan kolom asli dataset."""
    baris = {}
    for col in df.columns:
        if col == target_col:
            baris[col] = nilai_prediksi
        elif col in input_fitur:
            baris[col] = input_fitur[col]
        else:
            # Untuk kolom mirip-ID yang diabaikan saat training, isi nilai aman
            if pd.api.types.is_numeric_dtype(df[col]):
                maks = pd.to_numeric(df[col], errors="coerce").max()
                baris[col] = int(maks + 1) if pd.notna(maks) else len(df) + 1
            else:
                baris[col] = f"baru_{len(df) + 1}"
    return pd.DataFrame([baris])


def render_form_tambah_data_sidebar(df, target_col, fitur_x, fungsi_proses_tambah):
    """Menampilkan form dinamis Create Data Baru di sidebar sesuai tipe setiap fitur X."""
    if df is None or not fitur_x:
        st.caption("Unggah dataset terlebih dahulu untuk menggunakan form CRUD.")
        return

    kolom_num, kolom_kat = pisahkan_tipe_fitur(df[fitur_x])

    with st.form("form_crud_tambah_data", clear_on_submit=False):
        st.caption(f"Isi nilai untuk **{len(fitur_x)} fitur X** (target `{target_col}` akan diprediksi otomatis):")
        nilai_input = {}

        for col in fitur_x:
            if col in kolom_num:
                seri = pd.to_numeric(df[col], errors="coerce").dropna()
                median_val = float(seri.median()) if not seri.empty else 0.0
                apakah_int = pd.api.types.is_integer_dtype(df[col])
                if apakah_int:
                    nilai_input[col] = st.number_input(
                        f"{col}",
                        value=int(round(median_val)),
                        step=1,
                        key=f"crud_in_{col}",
                    )
                else:
                    nilai_input[col] = st.number_input(
                        f"{col}",
                        value=round(median_val, 4),
                        format="%.4f",
                        key=f"crud_in_{col}",
                    )
            else:
                opsi = sorted([str(v) for v in df[col].dropna().unique()])
                if 1 <= len(opsi) <= 30:
                    nilai_input[col] = st.selectbox(
                        f"{col}",
                        options=opsi,
                        key=f"crud_in_{col}",
                    )
                else:
                    nilai_default = opsi[0] if opsi else ""
                    nilai_input[col] = st.text_input(
                        f"{col}",
                        value=nilai_default,
                        key=f"crud_in_{col}",
                    )

        target_manual = st.text_input(
            f"Buat / Isi Kelas Target `{target_col}` Baru (opsional)",
            value="",
            placeholder="Kosongkan untuk prediksi otomatis",
            key="crud_target_manual",
        )

        tombol_submit = st.form_submit_button(
            "Simpan, Latih Ulang & Prediksi",
            type="primary",
            width="stretch",
        )

    if tombol_submit:
        fungsi_proses_tambah(nilai_input, target_manual.strip())


def render_editor_crud_lengkap(df, fungsi_update_df):
    """Menampilkan st.data_editor untuk Read, Update, dan Delete baris dataset secara langsung."""
    if df is None:
        return

    with st.expander("Kelola Dataset (Read / Update / Delete / Unduh CSV)", expanded=False):
        st.caption("Edit sel secara langsung, klik `+` di baris terbawah untuk menambah, atau pilih baris lalu tekan Delete untuk menghapus.")
        df_edit = st.data_editor(
            df,
            num_rows="dynamic",
            width="stretch",
            key="editor_dataset_crud",
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            if st.button("Terapkan Perubahan & Evaluasi Ulang", type="primary", key="btn_apply_crud"):
                if df_edit.empty or len(df_edit) < 6:
                    st.warning("Minimal sisakan 6 baris data agar evaluasi 3 skenario split tetap berjalan.")
                else:
                    fungsi_update_df(df_edit.reset_index(drop=True))
        with col2:
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh Dataset (.csv)",
                data=csv_bytes,
                file_name="dataset_terbaru.csv",
                mime="text/csv",
                width="stretch",
            )
