"""Dashboard Rating Film Netflix (Streamlit).

Jalankan:  streamlit run app.py
Data dibaca dari folder data/ di sebelah file ini.
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "data"
BIRU = "#1f6feb"

st.set_page_config(page_title="Rating Film Netflix", page_icon="🎬", layout="wide")


@st.cache_data
def muat(nama: str) -> pd.DataFrame:
    return pd.read_csv(DATA / nama)


film = muat("ds_film.csv")
genre = muat("ds_genre.csv")
prediksi = muat("ds_prediksi.csv")
evaluasi = muat("ds_evaluasi.csv")


def angka(x: float, desimal: int = 0) -> str:
    """Format angka gaya Indonesia: 9.918 / 6,76."""
    s = f"{x:,.{desimal}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def tampilkan(fig):
    fig.update_layout(margin=dict(t=50, b=10, l=10, r=10), title_font_size=16)
    st.plotly_chart(fig, width="stretch")


st.title("🎬 Prediksi Rating Film/Serial")
st.caption("Proyek Akhir Big Data · Kelompok 8 · TRPL-3A · Politeknik Negeri Madiun")

tab1, tab2, tab3 = st.tabs(["Ringkasan", "Genre", "Model AI"])

# ───────────────────────── Tab 1: Ringkasan ─────────────────────────
with tab1:
    tahun_ada = film["start_year"].dropna().astype(int)
    kiri, kanan = st.columns([2, 3])
    rentang = kiri.slider(
        "Rentang tahun rilis",
        int(tahun_ada.min()), int(tahun_ada.max()),
        (int(tahun_ada.min()), int(tahun_ada.max())),
    )
    sertifikat = kanan.multiselect(
        "Kelompok sertifikat", sorted(film["certificate_group"].dropna().unique()),
        default=sorted(film["certificate_group"].dropna().unique()),
    )
    f = film[film["certificate_group"].isin(sertifikat)]
    if rentang != (int(tahun_ada.min()), int(tahun_ada.max())):
        f = f[f["start_year"].between(*rentang)]  # judul tanpa tahun hanya ikut saat rentang penuh

    k1, k2, k3 = st.columns(3)
    k1.metric("Jumlah judul", angka(len(f)))
    k2.metric("Rata-rata rating", angka(f["rating"].mean(), 2) if f["rating"].notna().any() else "-")
    k3.metric("Total votes", angka(f["votes"].sum()))

    a, b = st.columns(2)
    sert = f["certificate_group"].value_counts().rename_axis("Kelompok").reset_index(name="Jumlah")
    with a:
        tampilkan(px.bar(sert, x="Kelompok", y="Jumlah", text="Jumlah",
                         title="Jumlah judul per kelompok sertifikat",
                         color_discrete_sequence=[BIRU]))
    with b:
        per_tahun = f.groupby("start_year").agg(Rata_rata=("rating", "mean")).reset_index()
        tampilkan(px.line(per_tahun, x="start_year", y="Rata_rata", markers=True,
                          title="Rata-rata rating per tahun",
                          labels={"start_year": "Tahun", "Rata_rata": "Rata-rata rating"},
                          color_discrete_sequence=[BIRU]))

    jumlah = f.groupby("start_year").size().reset_index(name="Jumlah")
    tampilkan(px.area(jumlah, x="start_year", y="Jumlah",
                      title="Jumlah judul per tahun rilis",
                      labels={"start_year": "Tahun"}, color_discrete_sequence=[BIRU]))
    st.caption(f"{angka(f['start_year'].isna().sum())} judul tanpa tahun rilis tidak tampil pada grafik per tahun.")

# ───────────────────────── Tab 2: Genre ─────────────────────────
with tab2:
    minimum = st.slider("Minimum jumlah judul per genre (untuk grafik rating)", 1, 500, 100)
    n_genre = st.slider("Tampilkan genre teratas", 5, 27, 12)

    ringkas = (genre.groupby("genre")
               .agg(Jumlah=("title", "size"), Rata_rata=("rating", "mean"))
               .reset_index())
    a, b = st.columns(2)
    atas = ringkas.sort_values("Jumlah", ascending=False).head(n_genre)
    with a:
        tampilkan(px.bar(atas.sort_values("Jumlah"), x="Jumlah", y="genre", orientation="h",
                         text="Jumlah", title="Jumlah judul per genre",
                         color_discrete_sequence=[BIRU]))
    layak = (ringkas[ringkas["Jumlah"] >= minimum]
             .sort_values("Rata_rata", ascending=False).head(n_genre))
    with b:
        fig = px.bar(layak.sort_values("Rata_rata"), x="Rata_rata", y="genre", orientation="h",
                     title=f"Rata-rata rating per genre (min. {minimum} judul)",
                     labels={"Rata_rata": "Rata-rata rating"}, color_discrete_sequence=[BIRU])
        fig.update_xaxes(range=[0, 10])
        tampilkan(fig)
    st.caption("Satu judul dapat memiliki beberapa genre, sehingga jumlah per genre dihitung per pasangan judul–genre.")

# ───────────────────────── Tab 3: Model AI ─────────────────────────
with tab3:
    terbaik = evaluasi.sort_values("RMSE").iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model terbaik", terbaik["Model"])
    m2.metric("RMSE", angka(terbaik["RMSE"], 3))
    m3.metric("MAE", angka(terbaik["MAE"], 3))
    m4.metric("R²", angka(terbaik["R2"], 3))

    a, b = st.columns(2)
    with a:
        tabel = evaluasi.sort_values("RMSE").copy()
        st.subheader("Perbandingan model")
        st.dataframe(tabel.style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "R2": "{:.3f}"}),
                     hide_index=True, width="stretch")
    with b:
        tampilkan(px.bar(tabel, x="Model", y="RMSE", text=tabel["RMSE"].round(3),
                         title="RMSE per model (lebih kecil lebih baik)",
                         color_discrete_sequence=[BIRU]))

    st.subheader("Rating aktual vs prediksi (data uji)")
    p = prediksi.copy()
    fig = px.scatter(p, x="rating_aktual", y="rating_prediksi", hover_name="title",
                     opacity=0.45, color="selisih_absolut", color_continuous_scale="Blues",
                     labels={"rating_aktual": "Rating aktual", "rating_prediksi": "Rating prediksi",
                             "selisih_absolut": "Selisih"})
    fig.add_shape(type="line", x0=0, y0=0, x1=10, y1=10, line=dict(dash="dash", color="gray"))
    fig.update_xaxes(range=[0, 10])
    fig.update_yaxes(range=[0, 10])
    tampilkan(fig)
    st.caption("Garis putus-putus menunjukkan prediksi sempurna. Titik yang jauh dari garis adalah prediksi yang meleset.")

    st.subheader("Detail prediksi")
    cari = st.text_input("Cari judul")
    d = p[p["title"].str.contains(cari, case=False, na=False)] if cari else p
    st.dataframe(d.sort_values("selisih_absolut", ascending=False)
                  .drop(columns=["split"], errors="ignore"),
                 hide_index=True, width="stretch")
