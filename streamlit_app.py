"""Dashboard Rating Film Netflix (Streamlit).

Jalankan:  streamlit run streamlit_app.py
Data dibaca dari folder data/ di sebelah file ini. Semua angka dan kalimat
sorotan dihitung langsung dari data, sehingga selalu sinkron dengan CSV.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "data"
MERAH, ABU, TERANG = "#E50914", "#5b5b5b", "#f5f5f1"

st.set_page_config(page_title="Rating Film Netflix", page_icon="🎬", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #E50914 0%, #8a0710 45%, #141414 100%);
       border-radius: 16px; padding: 28px 34px; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: 6px 0 0; color: #ffd9db; font-size: .95rem;}
.kpi {background: #1f1f1f; border: 1px solid #2c2c2c; border-left: 4px solid #E50914;
      border-radius: 12px; padding: 14px 18px;}
.kpi .l {color: #a8a8a8; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em;}
.kpi .v {color: #fff; font-size: 1.9rem; font-weight: 700; line-height: 1.25;}
.kpi .s {color: #8f8f8f; font-size: .78rem;}
.insight {background: #1f1f1f; border-radius: 10px; border-left: 3px solid #E50914;
          padding: 10px 16px; margin: 6px 0 14px; color: #e6e6e6; font-size: .93rem;}
.stTabs [data-baseweb="tab"] {font-size: 1rem; padding: 10px 18px;}
.stTabs [aria-selected="true"] {color: #E50914;}
footer, #MainMenu {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def muat(nama: str) -> pd.DataFrame:
    return pd.read_csv(DATA / nama)


film, genre = muat("ds_film.csv"), muat("ds_genre.csv")
prediksi, evaluasi = muat("ds_prediksi.csv"), muat("ds_evaluasi.csv")


def angka(x: float, desimal: int = 0) -> str:
    """Format gaya Indonesia: 9.918 / 6,76."""
    s = f"{x:,.{desimal}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def persen(x: float) -> str:
    return angka(x * 100, 1) + "%"


def kartu(label: str, nilai: str, sub: str = ""):
    st.markdown(
        f'<div class="kpi"><div class="l">{label}</div><div class="v">{nilai}</div>'
        f'<div class="s">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def sorotan(teks: str):
    st.markdown(f'<div class="insight">💡 {teks}</div>', unsafe_allow_html=True)


def tema(fig, tinggi=380):
    fig.update_layout(
        height=tinggi, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TERANG), title_font_size=16, margin=dict(t=55, b=15, l=10, r=10),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor="#2c2c2c", zeroline=False)
    fig.update_yaxes(gridcolor="#2c2c2c", zeroline=False)
    return fig


def tampil(fig, tinggi=380):
    st.plotly_chart(tema(fig, tinggi), width="stretch")


def batang(df, x, y, judul, horizontal=False, teks=None, sorot_terkecil=False):
    """Batang abu-abu; batang terbesar (atau terkecil) disorot merah."""
    d = df.copy()
    nilai = x if horizontal else y
    target = d[nilai].min() if sorot_terkecil else d[nilai].max()
    d["_sorot"] = d[nilai] == target
    fig = px.bar(d, x=x, y=y, orientation="h" if horizontal else "v", title=judul,
                 color="_sorot", color_discrete_map={True: MERAH, False: ABU}, text=teks)
    fig.update_traces(textposition="outside", cliponaxis=False)
    return fig


# ───────────────────────── Header ─────────────────────────
n_bernilai = int(film["rating"].notna().sum())
st.markdown(
    f"""<div class="hero"><h1>🎬 Prediksi Rating Film/Serial</h1>
<p>{angka(len(film))} judul · {angka(n_bernilai)} berating · {angka(genre['genre'].nunique())} genre ·
Proyek Akhir Big Data · Kelompok 8 · TRPL-3A · Politeknik Negeri Madiun</p></div>""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["📊 Ringkasan", "🎭 Genre", "🤖 Model AI"])

# ───────────────────────── Tab 1: Ringkasan ─────────────────────────
with tab1:
    tahun_ada = film["start_year"].dropna().astype(int)
    penuh = (int(tahun_ada.min()), int(tahun_ada.max()))
    c1, c2 = st.columns([2, 3])
    rentang = c1.slider("Rentang tahun rilis", *penuh, penuh)
    semua_sert = sorted(film["certificate_group"].dropna().unique())
    sertifikat = c2.multiselect("Kelompok sertifikat", semua_sert, default=semua_sert)

    f = film[film["certificate_group"].isin(sertifikat)]
    if rentang != penuh:  # judul tanpa tahun hanya ikut saat rentang penuh
        f = f[f["start_year"].between(*rentang)]

    if f.empty:
        st.warning("Tidak ada data untuk filter ini.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kartu("Jumlah judul", angka(len(f)), f"{persen(len(f) / len(film))} dari seluruh data")
        with k2:
            kartu("Rata-rata rating", angka(f["rating"].mean(), 2) if f["rating"].notna().any() else "-",
                  f"dari {angka(f['rating'].notna().sum())} judul berating")
        with k3:
            kartu("Total votes", angka(f["votes"].sum()), "jumlah suara penonton")
        with k4:
            kartu("Median votes", angka(f["votes"].median()), "per judul")

        st.write("")
        a, b = st.columns(2)
        sert = f["certificate_group"].value_counts().rename_axis("Kelompok").reset_index(name="Jumlah")
        with a:
            tampil(batang(sert, "Kelompok", "Jumlah", "Judul per kelompok sertifikat", teks="Jumlah"))
        rating_thn = (f.dropna(subset=["rating", "start_year"]).groupby("start_year")
                      .agg(Rata_rata=("rating", "mean"), N=("rating", "size")).reset_index())
        rating_thn = rating_thn[rating_thn["N"] >= 5]
        with b:
            fig = px.line(rating_thn, x="start_year", y="Rata_rata", markers=True,
                          title="Rata-rata rating per tahun",
                          labels={"start_year": "Tahun", "Rata_rata": "Rata-rata rating"})
            fig.update_traces(line_color=MERAH, marker_color=MERAH)
            tampil(fig)

        jumlah = f.groupby("start_year").size().reset_index(name="Jumlah")
        fig = px.area(jumlah, x="start_year", y="Jumlah", title="Judul per tahun rilis",
                      labels={"start_year": "Tahun"})
        fig.update_traces(line_color=MERAH, fillcolor="rgba(229,9,20,.35)")
        tampil(fig, 330)

        puncak = jumlah.loc[jumlah["Jumlah"].idxmax()]
        tdk = (f["certificate_group"] == "Tidak Diketahui").mean()
        teks = (f"Judul terbanyak dirilis pada <b>{int(puncak['start_year'])}</b> "
                f"({angka(puncak['Jumlah'])} judul). Sebanyak <b>{persen(tdk)}</b> judul belum "
                f"memiliki sertifikat usia.")
        kuat = rating_thn[rating_thn["N"] >= 30]
        if not kuat.empty:
            t = kuat.loc[kuat["Rata_rata"].idxmax()]
            teks += (f" Rata-rata rating tahunan tertinggi ada pada <b>{int(t['start_year'])}</b> "
                     f"({angka(t['Rata_rata'], 2)}, tahun dengan minimal 30 judul berating).")
        sorotan(teks)
        st.caption(f"{angka(f['start_year'].isna().sum())} judul tanpa tahun rilis tidak tampil pada grafik per tahun. "
                   "Tahun dengan kurang dari 5 judul berating tidak dimasukkan ke grafik rating.")

# ───────────────────────── Tab 2: Genre ─────────────────────────
with tab2:
    c1, c2 = st.columns(2)
    minimum = c1.slider("Minimum judul per genre (untuk grafik rating)", 1, 500, 100)
    n_genre = c2.slider("Jumlah genre ditampilkan", 5, int(genre["genre"].nunique()), 12)

    ringkas = (genre.groupby("genre").agg(Jumlah=("title", "size"), Rata_rata=("rating", "mean"))
               .reset_index())
    atas = ringkas.sort_values("Jumlah", ascending=False).head(n_genre)
    layak = ringkas[ringkas["Jumlah"] >= minimum].sort_values("Rata_rata", ascending=False).head(n_genre)

    a, b = st.columns(2)
    with a:
        tampil(batang(atas.sort_values("Jumlah"), "Jumlah", "genre", "Judul per genre",
                      horizontal=True, teks="Jumlah"), 460)
    with b:
        if layak.empty:
            st.info("Tidak ada genre yang memenuhi minimum judul.")
        else:
            fig = batang(layak.sort_values("Rata_rata"), "Rata_rata", "genre",
                         f"Rata-rata rating per genre (min. {minimum} judul)", horizontal=True)
            fig.update_xaxes(range=[0, 10], title="Rata-rata rating")
            tampil(fig, 460)

    g1 = ringkas.loc[ringkas["Jumlah"].idxmax()]
    teks = (f"Genre terbanyak adalah <b>{g1['genre']}</b> dengan {angka(g1['Jumlah'])} judul "
            f"({persen(g1['Jumlah'] / len(genre))} dari pasangan judul–genre).")
    if not layak.empty:
        g2 = layak.iloc[0]
        teks += (f" Rating rata-rata tertinggi (minimal {minimum} judul) dimiliki "
                 f"<b>{g2['genre']}</b> sebesar {angka(g2['Rata_rata'], 2)}.")
    sorotan(teks)
    st.caption("Satu judul dapat memiliki beberapa genre, sehingga jumlah dihitung per pasangan judul–genre.")

# ───────────────────────── Tab 3: Model AI ─────────────────────────
with tab3:
    tabel = evaluasi.sort_values("RMSE").reset_index(drop=True)
    terbaik = tabel.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kartu("Model terbaik", terbaik["Model"], "RMSE terendah")
    with k2:
        kartu("RMSE", angka(terbaik["RMSE"], 3), "makin kecil makin baik")
    with k3:
        kartu("MAE", angka(terbaik["MAE"], 3), "rata-rata selisih absolut")
    with k4:
        kartu("R²", angka(terbaik["R2"], 3), f"menjelaskan ±{persen(terbaik['R2'])} variasi rating")

    st.write("")
    a, b = st.columns(2)
    with a:
        st.subheader("Perbandingan model")
        st.dataframe(tabel.style.format({"RMSE": "{:.3f}", "MAE": "{:.3f}", "R2": "{:.3f}"}),
                     hide_index=True, width="stretch")
    with b:
        d = tabel.sort_values("RMSE", ascending=False)
        fig = batang(d, "Model", "RMSE", "RMSE per model (lebih kecil lebih baik)",
                     teks=d["RMSE"].round(3), sorot_terkecil=True)
        fig.update_yaxes(range=[0, d["RMSE"].max() * 1.15])
        tampil(fig, 320)

    # Verifikasi: hitung ulang metrik dari file prediksi
    sel = prediksi["rating_aktual"] - prediksi["rating_prediksi"]
    rmse_p = float(np.sqrt((sel**2).mean()))
    mae_p = float(sel.abs().mean())
    r2_p = float(1 - (sel**2).sum() / ((prediksi["rating_aktual"] - prediksi["rating_aktual"].mean()) ** 2).sum())
    cocok = abs(rmse_p - terbaik["RMSE"]) < 0.005 and abs(mae_p - terbaik["MAE"]) < 0.005
    if cocok:
        st.success(f"Sinkron: metrik dihitung ulang dari {angka(len(prediksi))} baris prediksi "
                   f"(RMSE {angka(rmse_p, 3)}, MAE {angka(mae_p, 3)}, R² {angka(r2_p, 3)}) "
                   f"sama dengan tabel evaluasi.")
    else:
        st.warning(f"Tidak sinkron: tabel evaluasi memuat RMSE {angka(terbaik['RMSE'], 3)}, sedangkan hitung ulang dari "
                   f"file prediksi menghasilkan {angka(rmse_p, 3)} (MAE {angka(mae_p, 3)}, R² {angka(r2_p, 3)}). "
                   "Periksa apakah kedua file berasal dari proses pelatihan yang sama.")

    st.subheader("Rating aktual vs prediksi (data uji)")
    fig = px.scatter(prediksi, x="rating_aktual", y="rating_prediksi", hover_name="title",
                     opacity=0.55, color="selisih_absolut", color_continuous_scale="Reds",
                     labels={"rating_aktual": "Rating aktual", "rating_prediksi": "Rating prediksi",
                             "selisih_absolut": "Selisih"})
    fig.add_shape(type="line", x0=0, y0=0, x1=10, y1=10, line=dict(dash="dash", color="#9a9a9a"))
    fig.update_xaxes(range=[0, 10])
    fig.update_yaxes(range=[0, 10])
    st.plotly_chart(tema(fig, 480), width="stretch")

    dekat = (prediksi["selisih_absolut"] < 0.5).mean()
    sd = float(prediksi["rating_aktual"].std(ddof=0))
    perbaikan = 1 - terbaik["RMSE"] / sd
    sorotan(f"<b>{persen(dekat)}</b> prediksi meleset kurang dari 0,5 poin; median selisih "
            f"{angka(prediksi['selisih_absolut'].median(), 2)}. RMSE model ({angka(terbaik['RMSE'], 3)}) lebih rendah "
            f"{persen(perbaikan)} dibanding menebak rata-rata (simpangan baku rating uji {angka(sd, 3)}).")
    st.caption("Garis putus-putus menunjukkan prediksi sempurna; makin pekat warna titik, makin besar selisihnya.")

    st.subheader("Detail prediksi")
    cari = st.text_input("Cari judul")
    d = prediksi[prediksi["title"].str.contains(cari, case=False, na=False, regex=False)] if cari else prediksi
    st.dataframe(d.sort_values("selisih_absolut", ascending=False).drop(columns=["split"], errors="ignore"),
                 hide_index=True, width="stretch")
