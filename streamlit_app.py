"""Dashboard Rating Film Netflix (Streamlit) — versi interaktif.

Jalankan:  streamlit run streamlit_app.py
Semua angka dan kalimat sorotan dihitung dari data di folder data/.
"""
import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "data"
MERAH, ABU, TERANG = "#E50914", "#5b5b5b", "#f5f5f1"
SKALA = [[0, "#3b3b3b"], [1, MERAH]]

st.set_page_config(page_title="Rating Film Netflix", page_icon="🎬", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 1.1rem; max-width: 1250px;}
@keyframes geser {0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%}}
@keyframes muncul {from{opacity:0; transform: translateY(10px)} to{opacity:1; transform:none}}
.hero {background: linear-gradient(120deg,#E50914,#8a0710,#141414,#b20710); background-size: 300% 300%;
       animation: geser 14s ease infinite; border-radius: 18px; padding: 30px 36px; margin-bottom: 16px;}
.hero h1 {margin:0; font-size:2.3rem; color:#fff; letter-spacing:-.5px;}
.hero p {margin:8px 0 0; color:#ffd9db; font-size:.95rem;}
.kpi {background:#1f1f1f; border:1px solid #2c2c2c; border-left:4px solid #E50914; border-radius:14px;
      padding:14px 18px; animation: muncul .5s ease both; transition: transform .2s, box-shadow .2s;}
.kpi:hover {transform: translateY(-4px); box-shadow: 0 10px 24px rgba(229,9,20,.25);}
.kpi .l {color:#a8a8a8; font-size:.76rem; text-transform:uppercase; letter-spacing:.07em;}
.kpi .v {color:#fff; font-size:1.8rem; font-weight:800; line-height:1.25;}
.kpi .s {color:#8f8f8f; font-size:.78rem;}
.insight {background:#1f1f1f; border-radius:12px; border-left:3px solid #E50914; padding:10px 16px;
          margin:6px 0 14px; color:#e6e6e6; font-size:.93rem; animation: muncul .6s ease both;}
.film {background:#1c1c1c; border:1px solid #2c2c2c; border-radius:14px; padding:14px 16px; height:100%;
       min-height:210px; transition: transform .2s, border-color .2s, box-shadow .2s; animation: muncul .5s ease both;}
.film:hover {transform: translateY(-5px); border-color:#E50914; box-shadow:0 12px 28px rgba(229,9,20,.22);}
.film .t {font-weight:700; font-size:1.02rem; color:#fff; margin-bottom:2px;}
.film .m {color:#9b9b9b; font-size:.78rem; margin-bottom:8px;}
.film .d {color:#cfcfcf; font-size:.82rem; margin-top:8px; line-height:1.35;}
.chip {display:inline-block; background:#2b2b2b; color:#ddd; border-radius:20px; padding:2px 10px;
       font-size:.72rem; margin:0 5px 4px 0;}
.badge {display:inline-block; border-radius:8px; padding:2px 9px; font-weight:700; font-size:.82rem; margin-right:6px;}
.b-hi {background:#1f7a3d; color:#fff;} .b-mid {background:#b8860b; color:#fff;}
.b-lo {background:#a31621; color:#fff;} .b-na {background:#3a3a3a; color:#bbb;}
.stTabs [data-baseweb="tab-list"] {gap:6px;}
.stTabs [data-baseweb="tab"] {font-size:1rem; padding:10px 18px; border-radius:10px 10px 0 0;}
.stTabs [aria-selected="true"] {color:#E50914;}
footer, #MainMenu {visibility:hidden;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def muat(nama: str) -> pd.DataFrame:
    return pd.read_csv(DATA / nama)


@st.cache_data
def muat_film() -> pd.DataFrame:
    d = muat("ds_film.csv")
    d["daftar_genre"] = d["genres"].fillna("").str.split(r",\s*")
    return d


def agregasi(d: pd.DataFrame) -> pd.DataFrame:
    """Gabungkan baris (episode) dengan judul dan tahun yang sama menjadi satu judul."""
    return (d.groupby(["title", "start_year"], dropna=False, sort=False)
            .agg(rating=("rating", "mean"), votes=("votes", "sum"), n=("title", "size"),
                 genres=("genres", "first"), directors=("directors", "first"),
                 description=("description", "first"), daftar_genre=("daftar_genre", "first"))
            .reset_index())


film, genre = muat_film(), muat("ds_genre.csv")
judul = agregasi(film)
prediksi, evaluasi = muat("ds_prediksi.csv"), muat("ds_evaluasi.csv")


# ───────────────────────── Helper ─────────────────────────
def angka(x: float, desimal: int = 0) -> str:
    s = f"{x:,.{desimal}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def persen(x: float) -> str:
    return angka(x * 100, 1) + "%"


def kartu(label, nilai, sub=""):
    st.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{nilai}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def sorotan(teks):
    st.markdown(f'<div class="insight">💡 {teks}</div>', unsafe_allow_html=True)


def lencana(r):
    if pd.isna(r):
        return '<span class="badge b-na">belum dinilai</span>'
    kelas = "b-hi" if r >= 8 else "b-mid" if r >= 6.5 else "b-lo"
    return f'<span class="badge {kelas}">★ {angka(r, 1)}</span>'


def html_film(r) -> str:
    thn = "" if pd.isna(r.start_year) else int(r.start_year)
    chips = "".join(f'<span class="chip">{html.escape(g)}</span>' for g in r.daftar_genre[:3] if g)
    desk = "" if pd.isna(r.description) else html.escape(str(r.description).strip()[:140]) + "…"
    sut = "" if pd.isna(r.directors) or not str(r.directors).strip() else f" · 🎬 {html.escape(str(r.directors)[:40])}"
    votes = "" if pd.isna(r.votes) else f"👥 {angka(r.votes)}"
    ep = f'<span class="chip">📺 {angka(r.n)} episode</span>' if getattr(r, "n", 1) > 1 else ""
    return (f'<div class="film"><div class="t">{html.escape(str(r.title))}</div>'
            f'<div class="m">{thn}{sut}</div>{lencana(r.rating)} <span class="m">{votes}</span>'
            f'<div style="margin-top:8px">{ep}{chips}</div><div class="d">{desk}</div></div>')


def grid_film(df: pd.DataFrame, kolom: int = 3):
    baris = list(df.itertuples())
    for i in range(0, len(baris), kolom):
        cols = st.columns(kolom)
        for c, r in zip(cols, baris[i:i + kolom]):
            c.markdown(html_film(r), unsafe_allow_html=True)
        st.write("")


def tema(fig, tinggi=380):
    fig.update_layout(height=tinggi, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=TERANG), title_font_size=16, margin=dict(t=55, b=15, l=10, r=10),
                      showlegend=False)
    fig.update_xaxes(gridcolor="#2c2c2c", zeroline=False)
    fig.update_yaxes(gridcolor="#2c2c2c", zeroline=False)
    return fig


def tampil(fig, tinggi=380, legenda=False):
    tema(fig, tinggi)
    if legenda:
        fig.update_layout(showlegend=True, legend_title_text="")
    st.plotly_chart(fig, width="stretch")


def batang(df, x, y, judul, horizontal=False, teks=None, sorot_terkecil=False):
    d = df.copy()
    nilai = x if horizontal else y
    target = d[nilai].min() if sorot_terkecil else d[nilai].max()
    d["_sorot"] = d[nilai] == target
    fig = px.bar(d, x=x, y=y, orientation="h" if horizontal else "v", title=judul,
                 color="_sorot", color_discrete_map={True: MERAH, False: ABU}, text=teks)
    fig.update_traces(textposition="outside", cliponaxis=False)
    return fig


# ───────────────────────── Header ─────────────────────────
n_rating = int(film["rating"].notna().sum())
st.markdown(
    f"""<div class="hero"><h1>🎬 Rating Film Netflix, Diprediksi AI</h1>
<p>{angka(len(film))} data · {angka(film['title'].nunique())} judul unik · {angka(n_rating)} berating · {angka(genre['genre'].nunique())} genre ·
Big Data + Machine Learning · Kelompok 8 · TRPL-3A · Politeknik Negeri Madiun</p></div>""",
    unsafe_allow_html=True,
)

t_beranda, t_tren, t_genre, t_jelajah, t_model = st.tabs(
    ["🏠 Beranda", "📈 Tren", "🎭 Genre", "🔎 Jelajah Film", "🤖 Model AI"])

# ───────────────────────── Beranda ─────────────────────────
with t_beranda:
    tahun_ada = film["start_year"].dropna().astype(int)
    penuh = (int(tahun_ada.min()), int(tahun_ada.max()))
    c1, c2 = st.columns([2, 3])
    rentang = c1.slider("Rentang tahun rilis", *penuh, penuh, key="b_thn")
    semua_sert = sorted(film["certificate_group"].dropna().unique())
    sertifikat = c2.multiselect("Kelompok sertifikat", semua_sert, default=semua_sert, key="b_sert")

    f = film[film["certificate_group"].isin(sertifikat)]
    if rentang != penuh:
        f = f[f["start_year"].between(*rentang)]

    if f.empty:
        st.warning("Tidak ada data untuk filter ini.")
    else:
        k = st.columns(4)
        with k[0]:
            kartu("Jumlah data", angka(len(f)), f"{angka(f['title'].nunique())} judul unik · satu baris = satu film/episode")
        with k[1]:
            kartu("Rata-rata rating", angka(f["rating"].mean(), 2) if f["rating"].notna().any() else "-",
                  f"dari {angka(f['rating'].notna().sum())} judul berating")
        with k[2]:
            kartu("Total votes", angka(f["votes"].sum()), "suara penonton")
        with k[3]:
            kartu("Median votes", angka(f["votes"].median()), "per judul")

        st.write("")
        bernilai = agregasi(f).dropna(subset=["rating"])
        bernilai = bernilai[bernilai["votes"] > 0]
        s = st.columns(3)
        if not bernilai.empty:
            populer = bernilai.loc[bernilai["votes"].idxmax()]
            kandidat = bernilai[bernilai["votes"] >= 10000]
            with s[0]:
                kartu("🔥 Paling populer", html.escape(str(populer["title"])[:28]),
                      f"{angka(populer['votes'])} votes · ★ {angka(populer['rating'], 1)} (rata-rata)")
            if not kandidat.empty:
                top = kandidat.loc[kandidat["rating"].idxmax()]
                with s[1]:
                    kartu("⭐ Rating tertinggi", html.escape(str(top["title"])[:28]),
                          f"★ {angka(top['rating'], 1)} (min. 10.000 votes)")
            jml = f.groupby("start_year").size()
            with s[2]:
                kartu("📅 Tahun puncak", str(int(jml.idxmax())), f"{angka(jml.max())} data dirilis")

        st.write("")
        a, b = st.columns(2)
        sert = f["certificate_group"].value_counts().rename_axis("Kelompok").reset_index(name="Jumlah")
        with a:
            fig = px.pie(sert, names="Kelompok", values="Jumlah", hole=0.55,
                         title="Komposisi sertifikat usia",
                         color_discrete_sequence=[MERAH, "#8a0710", "#b8b8b8", "#5b5b5b"])
            fig.update_traces(textinfo="percent+label", pull=[0.04, 0, 0, 0][:len(sert)])
            tampil(fig)
        with b:
            fig = px.histogram(f.dropna(subset=["rating"]), x="rating", nbins=36,
                               title="Sebaran rating", labels={"rating": "Rating"})
            fig.update_traces(marker_color=MERAH, marker_line_color="#141414", marker_line_width=1)
            fig.update_layout(bargap=0.05, yaxis_title="Jumlah data")
            tampil(fig)

        tdk = (f["certificate_group"] == "Tidak Diketahui").mean()
        med = f["rating"].median()
        sorotan(f"Sebanyak <b>{persen(tdk)}</b> data belum memiliki sertifikat usia. "
                f"Median rating <b>{angka(med, 1)}</b>, artinya separuh data berating di atas angka itu.")

# ───────────────────────── Tren ─────────────────────────
with t_tren:
    st.subheader("🏁 Balapan genre dari tahun ke tahun")
    top10 = genre.groupby("genre").size().nlargest(10).index.tolist()
    g = genre[genre["genre"].isin(top10)].dropna(subset=["start_year"]).copy()
    g["start_year"] = g["start_year"].astype(int)
    per = (g.groupby(["start_year", "genre"]).size().unstack(fill_value=0)
           .reindex(range(2000, 2023), fill_value=0).stack().reset_index(name="Jumlah"))
    per.columns = ["Tahun", "Genre", "Jumlah"]
    fig = px.bar(per, x="Jumlah", y="Genre", orientation="h", animation_frame="Tahun",
                 range_x=[0, per["Jumlah"].max() * 1.12], color="Genre",
                 color_discrete_sequence=px.colors.sequential.Reds_r[:9] + ["#7a7a7a"],
                 category_orders={"Genre": top10[::-1]}, title="Tekan ▶ untuk memutar (2000–2022)")
    fig.update_layout(updatemenus=[dict(type="buttons", x=0, y=-0.12, direction="left",
                                         buttons=[dict(label="▶ Putar", method="animate",
                                                       args=[None, {"frame": {"duration": 700}}])])])
    tampil(fig, 480)
    puncak = per.loc[per["Jumlah"].idxmax()]
    sorotan(f"Rekor tertinggi: <b>{puncak['Genre']}</b> pada <b>{int(puncak['Tahun'])}</b> "
            f"dengan {angka(puncak['Jumlah'])} data dalam satu tahun.")

    st.subheader("📉 Bandingkan genre pilihanmu")
    pilih = st.multiselect("Pilih genre", sorted(genre["genre"].unique()), default=top10[:4], key="t_genre")
    if pilih:
        d = (genre[genre["genre"].isin(pilih)].dropna(subset=["start_year"]).assign(
            Tahun=lambda x: x["start_year"].astype(int)).groupby(["Tahun", "genre"])
            .agg(Jumlah=("title", "size"), Rating=("rating", "mean")).reset_index())
        d = d[d["Tahun"] >= 1990]
        metrik = st.radio("Tampilkan", ["Jumlah", "Rating"], horizontal=True, key="t_metrik")
        fig = px.line(d, x="Tahun", y=metrik, color="genre", markers=True,
                      title=f"{'Jumlah data' if metrik == 'Jumlah' else 'Rata-rata rating'} per tahun",
                      color_discrete_sequence=px.colors.qualitative.Set1)
        tampil(fig, 400, legenda=True)
        st.caption("Rata-rata rating pada tahun dengan sedikit judul bisa naik-turun tajam; baca bersama grafik jumlah.")

# ───────────────────────── Genre ─────────────────────────
with t_genre:
    ringkas = (genre.groupby("genre").agg(Jumlah=("title", "size"), Rata_rata=("rating", "mean"),
                                          Votes=("votes", "sum")).reset_index())
    minimum = st.slider("Minimum data per genre", 1, 500, 100, key="g_min")
    layak = ringkas[ringkas["Jumlah"] >= minimum]
    a, b = st.columns(2)
    with a:
        lo, hi = layak["Rata_rata"].quantile([0.1, 0.9]) if len(layak) > 2 else (6, 8)
        fig = px.treemap(layak, path=["genre"], values="Jumlah", color="Rata_rata",
                         color_continuous_scale=SKALA, range_color=[lo, hi],
                         title="Peta genre — ukuran = jumlah data, warna = rating")
        fig.update_traces(texttemplate="%{label}<br>%{value}")
        fig.update_layout(coloraxis_showscale=False)
        tampil(fig, 440)
    with b:
        fig = px.scatter(layak, x="Jumlah", y="Rata_rata", size="Votes", text="genre", log_x=True,
                         size_max=55, color="Rata_rata", color_continuous_scale=SKALA,
                         title="Banyaknya data vs rating (ukuran = total votes)",
                         labels={"Jumlah": "Jumlah data (skala log)", "Rata_rata": "Rata-rata rating"})
        fig.update_traces(textposition="top center")
        fig.update_layout(coloraxis_showscale=False)
        tampil(fig, 440)

    g1 = ringkas.loc[ringkas["Jumlah"].idxmax()]
    teks = (f"Genre terbanyak: <b>{g1['genre']}</b> ({angka(g1['Jumlah'])} data, "
            f"{persen(g1['Jumlah'] / len(genre))} dari pasangan judul–genre).")
    if not layak.empty:
        g2 = layak.loc[layak["Rata_rata"].idxmax()]
        teks += f" Rating tertinggi (min. {minimum} data): <b>{g2['genre']}</b> ({angka(g2['Rata_rata'], 2)})."
    sorotan(teks)

    st.subheader("🔍 Intip film terbaik per genre")
    pilih_g = st.selectbox("Pilih genre", ringkas.sort_values("Jumlah", ascending=False)["genre"], key="g_pilih")
    sub = judul[judul["daftar_genre"].map(lambda L: pilih_g in L)].dropna(subset=["rating"])
    sub = sub[sub["votes"] >= 1000].sort_values("rating", ascending=False).head(6)
    if sub.empty:
        st.info("Belum ada film dengan minimal 1.000 votes pada genre ini.")
    else:
        st.caption("Rating tertinggi dengan minimal 1.000 votes. Judul dengan banyak episode ditampilkan sebagai rata-rata episodenya.")
        grid_film(sub)
    st.caption("Satu judul dapat memiliki beberapa genre, sehingga jumlah dihitung per pasangan judul–genre.")

# ───────────────────────── Jelajah Film ─────────────────────────
with t_jelajah:
    st.subheader("Cari film favoritmu")
    c = st.columns([3, 3, 2])
    cari = c[0].text_input("Cari judul", placeholder="mis. Avatar, Friends…", key="j_cari")
    genre_pilih = c[1].multiselect("Genre", sorted(genre["genre"].unique()), key="j_genre")
    urut = c[2].selectbox("Urutkan", ["Rating tertinggi", "Paling populer", "Terbaru"], key="j_urut")
    c = st.columns([3, 3, 2])
    thn = c[0].slider("Tahun rilis", *penuh, penuh, key="j_thn")
    min_rating = c[1].slider("Rating minimum", 0.0, 10.0, 0.0, 0.1, key="j_rating")
    min_votes = c[2].number_input("Votes minimum", 0, 1_000_000, 1000, 500, key="j_votes")

    d = judul.dropna(subset=["rating"])
    d = d[(d["rating"] >= min_rating) & (d["votes"] >= min_votes) & d["start_year"].between(*thn)]
    if cari:
        d = d[d["title"].str.contains(cari, case=False, na=False, regex=False)]
    if genre_pilih:
        d = d[d["daftar_genre"].map(lambda L: any(x in L for x in genre_pilih))]
    kunci = {"Rating tertinggi": ("rating", False), "Paling populer": ("votes", False),
             "Terbaru": ("start_year", False)}[urut]
    d = d.sort_values(kunci[0], ascending=kunci[1])

    kiri, kanan = st.columns([3, 1])
    kiri.markdown(f"**{angka(len(d))}** judul cocok dengan filtermu. _Rating = rata-rata episode, votes = total._")
    jumlah_tampil = kanan.selectbox("Tampilkan", [12, 24, 48], key="j_n")
    if d.empty:
        st.info("Tidak ada film yang cocok. Coba longgarkan filter.")
    else:
        grid_film(d.head(jumlah_tampil))

# ───────────────────────── Model AI ─────────────────────────
with t_model:
    tabel = evaluasi.sort_values("RMSE").reset_index(drop=True)
    terbaik = tabel.iloc[0]
    k = st.columns(4)
    with k[0]:
        kartu("Model terbaik", terbaik["Model"], "RMSE terendah")
    with k[1]:
        kartu("RMSE", angka(terbaik["RMSE"], 3), "makin kecil makin baik")
    with k[2]:
        kartu("MAE", angka(terbaik["MAE"], 3), "rata-rata selisih absolut")
    with k[3]:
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

    sel = prediksi["rating_aktual"] - prediksi["rating_prediksi"]
    rmse_p, mae_p = float(np.sqrt((sel**2).mean())), float(sel.abs().mean())
    r2_p = float(1 - (sel**2).sum() / ((prediksi["rating_aktual"] - prediksi["rating_aktual"].mean()) ** 2).sum())
    if abs(rmse_p - terbaik["RMSE"]) < 0.005 and abs(mae_p - terbaik["MAE"]) < 0.005:
        st.success(f"Sinkron: metrik dihitung ulang dari {angka(len(prediksi))} baris prediksi "
                   f"(RMSE {angka(rmse_p, 3)}, MAE {angka(mae_p, 3)}, R² {angka(r2_p, 3)}) sama dengan tabel evaluasi.")
    else:
        st.warning(f"Tidak sinkron: tabel evaluasi memuat RMSE {angka(terbaik['RMSE'], 3)}, sedangkan hitung ulang "
                   f"dari file prediksi menghasilkan {angka(rmse_p, 3)} (MAE {angka(mae_p, 3)}, R² {angka(r2_p, 3)}). "
                   "Periksa apakah kedua file berasal dari proses pelatihan yang sama.")

    st.subheader("Rating aktual vs prediksi (data uji)")
    fig = px.scatter(prediksi, x="rating_aktual", y="rating_prediksi", hover_name="title", opacity=0.55,
                     color="selisih_absolut", color_continuous_scale="Reds",
                     labels={"rating_aktual": "Rating aktual", "rating_prediksi": "Rating prediksi",
                             "selisih_absolut": "Selisih"})
    fig.add_shape(type="line", x0=0, y0=0, x1=10, y1=10, line=dict(dash="dash", color="#9a9a9a"))
    fig.update_xaxes(range=[0, 10])
    fig.update_yaxes(range=[0, 10])
    tampil(fig, 480)
    dekat = (prediksi["selisih_absolut"] < 0.5).mean()
    sd = float(prediksi["rating_aktual"].std(ddof=0))
    sorotan(f"<b>{persen(dekat)}</b> prediksi meleset kurang dari 0,5 poin; median selisih "
            f"{angka(prediksi['selisih_absolut'].median(), 2)}. RMSE model ({angka(terbaik['RMSE'], 3)}) lebih rendah "
            f"{persen(1 - terbaik['RMSE'] / sd)} dibanding menebak rata-rata (simpangan baku rating uji {angka(sd, 3)}).")

    # ───── Permainan: Kamu vs Model ─────
    st.subheader("🎮 Adu Tebak: Kamu vs Model AI")
    st.caption("Tebak rating dari data uji (bisa berupa film atau satu episode serial). Siapa yang lebih dekat dengan rating asli?")

    info = film.drop_duplicates(["title", "start_year"])
    kolom_info = ["title", "start_year", "genres", "description", "directors", "votes", "daftar_genre"]
    soal = prediksi.merge(info[kolom_info], on=["title", "start_year"], how="left").reset_index(drop=True)

    def film_baru():
        st.session_state.g_idx = int(np.random.default_rng().integers(len(soal)))
        st.session_state.g_sudah = False

    def tebak():
        r = soal.iloc[st.session_state.g_idx]
        t = float(st.session_state.g_slider)
        st.session_state.g_tebak = t
        st.session_state.g_sudah = True
        st.session_state.g_efek = True
        st.session_state.g_u.append(abs(t - r["rating_aktual"]))
        st.session_state.g_m.append(abs(r["rating_prediksi"] - r["rating_aktual"]))

    for kunci, nilai in {"g_u": [], "g_m": [], "g_sudah": False, "g_efek": False}.items():
        st.session_state.setdefault(kunci, nilai)
    if "g_idx" not in st.session_state:
        film_baru()

    @st.fragment
    def permainan():
        r = soal.iloc[st.session_state.g_idx]
        chips = "".join(f'<span class="chip">{html.escape(x)}</span>'
                        for x in (r["daftar_genre"] if isinstance(r["daftar_genre"], list) else [])[:4] if x)
        desk = "" if pd.isna(r["description"]) else html.escape(str(r["description"])[:260]) + "…"
        thn = "" if pd.isna(r["start_year"]) else int(r["start_year"])
        votes = ""
        st.markdown(f'<div class="film" style="min-height:0"><div class="t" style="font-size:1.25rem">'
                    f'{html.escape(str(r["title"]))}</div><div class="m">{thn}{votes}</div>{chips}'
                    f'<div class="d">{desk}</div></div>', unsafe_allow_html=True)
        st.write("")
        st.slider("Tebakanmu (rating)", 1.0, 10.0, 6.5, 0.1, key="g_slider", disabled=st.session_state.g_sudah)
        if not st.session_state.g_sudah:
            st.button("🎯 Tebak!", on_click=tebak, key="g_btn_tebak", type="primary")
        else:
            t = st.session_state.g_tebak
            eu, em = abs(t - r["rating_aktual"]), abs(r["rating_prediksi"] - r["rating_aktual"])
            k = st.columns(3)
            with k[0]:
                kartu("Tebakanmu", angka(t, 1), f"selisih {angka(eu, 2)}")
            with k[1]:
                kartu("Prediksi model", angka(r["rating_prediksi"], 2), f"selisih {angka(em, 2)}")
            with k[2]:
                kartu("Rating asli", angka(r["rating_aktual"], 1), "sumber: data uji")
            menang = eu < em
            if st.session_state.g_efek:
                st.session_state.g_efek = False
                if menang:
                    st.balloons()
                    st.toast("Kamu mengalahkan model! 🎉")
            st.markdown("")
            if menang:
                st.success("🏆 Kamu menang ronde ini!")
            elif eu == em:
                st.info("🤝 Seri!")
            else:
                st.error("🤖 Model menang ronde ini.")
            st.button("➡️ Film berikutnya", on_click=film_baru, key="g_btn_next")

        n = len(st.session_state.g_u)
        if n:
            mu, mm = float(np.mean(st.session_state.g_u)), float(np.mean(st.session_state.g_m))
            menang_n = sum(u < m for u, m in zip(st.session_state.g_u, st.session_state.g_m))
            st.markdown("---")
            s = st.columns(3)
            with s[0]:
                kartu("Ronde dimainkan", str(n), f"kamu menang {menang_n} kali")
            with s[1]:
                kartu("Rata-rata selisihmu", angka(mu, 2), "makin kecil makin baik")
            with s[2]:
                kartu("Rata-rata selisih model", angka(mm, 2), "pada ronde yang sama")

    permainan()

    st.subheader("Detail prediksi")
    cari = st.text_input("Cari judul", key="m_cari")
    d = prediksi[prediksi["title"].str.contains(cari, case=False, na=False, regex=False)] if cari else prediksi
    st.dataframe(d.sort_values("selisih_absolut", ascending=False).drop(columns=["split"], errors="ignore"),
                 hide_index=True, width="stretch")
