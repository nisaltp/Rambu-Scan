import base64

import cv2
import numpy as np
import streamlit as st

from pcd_rambu import CFG, jalankan_pipeline, gambar_garis_sesuai_bentuk

st.set_page_config(
    page_title="RambuScan | Pengenalan Rambu Lalu Lintas",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# DATA KELAS RAMBU  (ubah warna / teks di sini)
# =============================================================================
KELAS = {
    "Peringatan": {
        "hex": "#F5B700", "bgr": (0, 183, 245), "ikon": "⚠️",
        "ciri": "Dominan kuning, umumnya berbentuk belah ketupat atau segitiga.",
        "arti": "Memberi peringatan adanya bahaya atau kondisi berbahaya di depan.",
    },
    "Larangan": {
        "hex": "#FF4D5E", "bgr": (94, 77, 255), "ikon": "⛔",
        "ciri": "Dominan merah, umumnya berbentuk lingkaran.",
        "arti": "Menyatakan perbuatan yang dilarang dilakukan oleh pengguna jalan.",
    },
    "Perintah/Petunjuk": {
        "hex": "#3B8BFF", "bgr": (255, 139, 59), "ikon": "➡️",
        "ciri": "Dominan biru, umumnya berbentuk lingkaran atau persegi.",
        "arti": "Menyatakan perintah atau petunjuk yang harus diikuti pengguna jalan.",
    },
}

# =============================================================================
# CSS
# =============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--bg:#0A0F1F;--text:#E8ECF6;--muted:#9AA6C0;--card:rgba(255,255,255,.055);--line:rgba(255,255,255,.10);}
.stApp,.rs{font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;}
.stApp{background-color:var(--bg);background-image:radial-gradient(900px 520px at 10% -5%,rgba(245,183,0,.17),transparent 60%),radial-gradient(820px 520px at 96% 4%,rgba(59,139,255,.24),transparent 60%),radial-gradient(720px 520px at 50% 108%,rgba(255,77,94,.16),transparent 60%);background-attachment:fixed;color:var(--text);}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer,[data-testid="stDeployButton"],[data-testid="stAppDeployButton"],.stAppDeployButton{display:none!important;}
.block-container{max-width:1160px;padding-top:1.2rem;padding-bottom:2rem;}
.rs{color:var(--text);}
.rs div,.rs span,.rs b{color:inherit;}
@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(52,211,153,.6)}50%{box-shadow:0 0 0 7px rgba(52,211,153,0)}}

.nav{display:flex;align-items:center;justify-content:space-between;padding:.3rem 0 1rem;gap:1rem;flex-wrap:wrap;}
.brand{display:flex;align-items:center;gap:.75rem;font-weight:800;font-size:1.3rem;letter-spacing:-.02em;color:#fff;}
.logo{width:42px;height:42px;border-radius:13px;display:grid;place-items:center;font-size:1.35rem;background:linear-gradient(135deg,#F5B700,#FF4D5E 55%,#3B8BFF);box-shadow:0 10px 28px rgba(255,77,94,.35);}
.nav-pills{display:flex;gap:.5rem;flex-wrap:wrap;}
.pill{padding:.4rem .9rem;border-radius:999px;border:1px solid var(--line);background:var(--card);font-size:.78rem;font-weight:600;color:var(--muted)!important;}

.hero{text-align:center;padding:2.4rem 0 1.4rem;animation:up .7s both;}
.badge{display:inline-flex;gap:.55rem;align-items:center;padding:.42rem 1rem;border-radius:999px;background:rgba(255,255,255,.07);border:1px solid var(--line);font-size:.8rem;font-weight:600;color:#d3dbf0!important;}
.dot{width:8px;height:8px;border-radius:50%;background:#34D399;animation:pulse 2s infinite;}
.h1{font-size:clamp(2.2rem,5.6vw,4rem);line-height:1.08;letter-spacing:-.035em;font-weight:800;margin:1.2rem auto .9rem;max-width:860px;color:#fff!important;}
.grad{background:linear-gradient(90deg,#F5B700,#FF7A59 45%,#4C9AFF);-webkit-background-clip:text;background-clip:text;color:transparent!important;-webkit-text-fill-color:transparent;}
.lead{max-width:640px;margin:0 auto;color:var(--muted)!important;font-size:1.05rem;line-height:1.7;}

.sec{margin:2.6rem 0 1.1rem;animation:up .6s both;}
.sec .t{font-size:1.5rem;font-weight:800;letter-spacing:-.02em;color:#fff!important;}
.sec .s{color:var(--muted)!important;font-size:.95rem;margin-top:.25rem;}

.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:1rem;}
.card{background:var(--card);border:1px solid var(--line);border-radius:22px;padding:1.3rem 1.4rem;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);transition:transform .25s,border-color .25s,box-shadow .25s;animation:up .6s both;}
.card:hover{transform:translateY(-5px);border-color:rgba(255,255,255,.24);box-shadow:0 18px 40px rgba(0,0,0,.35);}
.kcard{border-top:3px solid var(--c);}
.ico{width:48px;height:48px;border-radius:15px;display:grid;place-items:center;font-size:1.45rem;margin-bottom:.9rem;background:var(--cs);}
.kname{font-weight:800;font-size:1.12rem;color:var(--c)!important;margin-bottom:.35rem;}
.kdesc{color:var(--muted)!important;font-size:.88rem;line-height:1.55;}

.how{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem;}
.hnum{width:34px;height:34px;border-radius:11px;display:grid;place-items:center;font-weight:800;font-size:.95rem;margin-bottom:.8rem;background:linear-gradient(135deg,#F5B700,#FF4D5E);color:#fff!important;}
.htitle{font-weight:700;color:#fff!important;margin-bottom:.3rem;}

[data-testid="stFileUploader"] label{display:none;}
[data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.045)!important;border:2px dashed rgba(255,255,255,.26)!important;border-radius:24px!important;padding:2.2rem 1.5rem!important;transition:all .25s;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:#F5B700!important;background:rgba(245,183,0,.07)!important;}
[data-testid="stFileUploaderDropzone"] *{color:#cbd5e8!important;}
[data-testid="stFileUploaderDropzone"] button{background:linear-gradient(135deg,#F5B700,#FF4D5E)!important;color:#fff!important;border:none!important;border-radius:999px!important;padding:.55rem 1.4rem!important;font-weight:700!important;}
[data-testid="stFileUploaderDropzone"] button *{color:#fff!important;}
[data-testid="stFileChips"]{background:rgba(255,255,255,.09)!important;border-radius:14px!important;padding:.2rem .5rem!important;}
[data-testid="stFileChips"] div{background:transparent!important;}
[data-testid="stFileChips"] *{color:#e8ecf6!important;}
[data-testid="stFileChips"] svg{fill:#e8ecf6!important;}
[data-testid="stFileChips"] button,[data-testid="stFileUploaderDropzone"] [data-testid="stFileChips"] button{background:transparent!important;box-shadow:none!important;border:none!important;}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"]{background:transparent!important;box-shadow:none!important;padding:.2rem .4rem!important;}
[data-testid="stFileUploaderPagination"] *{color:#cbd5e8!important;}
[data-testid="stSpinner"] *{color:var(--muted)!important;}

.res{display:grid;grid-template-columns:1.05fr 1fr;gap:1.2rem;animation:up .6s both;}
@media(max-width:860px){.res{grid-template-columns:1fr;}}
.imgbox{border-radius:24px;overflow:hidden;border:1px solid var(--line);background:#000;box-shadow:0 20px 50px rgba(0,0,0,.45);}
.imgbox img,.step img,.mcard img{width:100%;height:auto!important;display:block;object-fit:contain!important;}
.cap{padding:.7rem 1rem;font-size:.8rem;color:var(--muted)!important;background:rgba(255,255,255,.04);}
.verdict{display:flex;flex-direction:column;justify-content:center;position:relative;overflow:hidden;border-radius:24px;padding:1.9rem 1.8rem;background:linear-gradient(160deg,var(--cs),rgba(255,255,255,.03) 70%);border:1px solid var(--cl);box-shadow:0 20px 50px rgba(0,0,0,.4);}
.verdict:before{content:"";position:absolute;width:260px;height:260px;right:-80px;top:-90px;border-radius:50%;background:var(--cs);filter:blur(50px);}
.vsmall{position:relative;font-size:.78rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)!important;}
.vlabel{position:relative;font-size:clamp(2rem,4.2vw,3.1rem);font-weight:800;letter-spacing:-.03em;line-height:1.12;margin:.5rem 0 .6rem;color:var(--c)!important;text-shadow:0 0 34px var(--cl);}
.varti{position:relative;color:#d3dbf0!important;font-size:1rem;line-height:1.65;}
.chips{position:relative;display:flex;gap:.6rem;flex-wrap:wrap;margin-top:1.4rem;}
.chip{padding:.55rem .95rem;border-radius:13px;background:rgba(255,255,255,.07);border:1px solid var(--line);font-size:.82rem;color:var(--muted)!important;}
.chip b{color:#fff!important;font-weight:700;margin-left:.25rem;}

.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:1rem;}
@media(max-width:1000px){.steps{grid-template-columns:repeat(3,1fr);}}
@media(max-width:640px){.steps{grid-template-columns:repeat(2,1fr);}}
.step{padding:.8rem;}
.step img{width:100%;border-radius:15px;display:block;background:#000;}
.sh{display:flex;align-items:center;gap:.55rem;margin:.75rem .2rem .15rem;}
.sn{width:24px;height:24px;border-radius:8px;display:grid;place-items:center;font-size:.75rem;font-weight:800;background:linear-gradient(135deg,#F5B700,#FF4D5E);color:#fff!important;}
.st{font-weight:700;font-size:.92rem;color:#fff!important;}
.sd{font-size:.78rem;color:var(--muted)!important;margin:0 .2rem .3rem;}

.mcard{padding:.8rem;position:relative;}
.mcard img{width:100%;border-radius:15px;display:block;background:#000;}
.mcard.win{border-color:var(--c);box-shadow:0 0 0 1px var(--c),0 16px 40px rgba(0,0,0,.4);}
.mname{display:flex;justify-content:space-between;align-items:center;margin:.75rem .2rem .1rem;font-weight:700;font-size:.92rem;color:#fff!important;}
.tag{font-size:.68rem;font-weight:800;padding:.22rem .6rem;border-radius:999px;background:var(--c);color:#0A0F1F!important;}

.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;}
@media(max-width:900px){.stats{grid-template-columns:repeat(2,1fr);}}
.stat{padding:1.1rem 1.2rem;}
.sv{font-size:1.6rem;font-weight:800;letter-spacing:-.02em;color:#fff!important;}
.sk{font-size:.8rem;font-weight:700;color:#d3dbf0!important;margin-top:.15rem;}
.sx{font-size:.74rem;color:var(--muted)!important;margin-top:.25rem;line-height:1.45;}

.warn .vlabel{font-size:clamp(1.7rem,3.4vw,2.4rem);}
.warn{border-radius:24px;padding:1.9rem 1.8rem;background:rgba(255,255,255,.05);border:1px solid rgba(255,196,0,.4);}
.foot{text-align:center;color:var(--muted)!important;font-size:.82rem;margin:3.2rem 0 1rem;padding-top:1.5rem;border-top:1px solid var(--line);}
</style>
"""


def html(s):
    """Tampilkan HTML. Setiap baris di-strip agar tidak dianggap blok kode oleh markdown."""
    st.markdown(" ".join(baris.strip() for baris in s.splitlines()), unsafe_allow_html=True)


def ke_data_uri(gambar_bgr, png=False):
    """Ubah gambar OpenCV (BGR atau grayscale) menjadi data URI untuk dipasang di <img>."""
    ekstensi, mime = (".png", "image/png") if png else (".jpg", "image/jpeg")
    ok, buf = cv2.imencode(ekstensi, gambar_bgr)
    b64 = base64.b64encode(buf).decode()
    return f"data:{mime};base64,{b64}"


def mask_berwarna(mask, bgr):
    """Mask biner -> gambar berwarna di atas latar hitam."""
    out = np.zeros((*mask.shape[:2], 3), np.uint8)
    out[mask > 0] = bgr
    return out


html(CSS)

# =============================================================================
# NAVBAR + HERO
# =============================================================================
html("""
<div class="rs nav">
  <div class="brand"><div class="logo">🚦</div>RambuScan</div>
  <div class="nav-pills">
    <span class="pill">Segmentasi HSV</span>
    <span class="pill">Morfologi</span>
    <span class="pill">Fitur Bentuk</span>
  </div>
</div>
<div class="rs hero">
  <span class="badge"><span class="dot"></span>Proyek Pengolahan Citra Digital · Kelompok 4</span>
  <div class="h1">Kenali <span class="grad">rambu lalu lintas</span> dalam sekejap</div>
  <div class="lead">Unggah foto rambu, dan sistem akan mengenali jenisnya berdasarkan warna dan bentuk,
  lengkap dengan tahapan pengolahan citranya.</div>
</div>
""")

# =============================================================================
# UPLOAD
# =============================================================================
_, tengah, _ = st.columns([1, 2.4, 1])
with tengah:
    file = st.file_uploader(
        "Upload foto rambu",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

# =============================================================================
# KONDISI BELUM ADA GAMBAR
# =============================================================================
if file is None:
    kartu_kelas = ""
    for i, (nama, k) in enumerate(KELAS.items()):
        kartu_kelas += f"""
        <div class="card kcard" style="--c:{k['hex']};--cs:{k['hex']}26;animation-delay:{i*0.1}s">
          <div class="ico">{k['ikon']}</div>
          <div class="kname">{nama}</div>
          <div class="kdesc">{k['arti']}<br><br>{k['ciri']}</div>
        </div>"""

    html(f"""
    <div class="rs">
      <div class="sec"><div class="t">Tiga kelompok rambu</div>
        <div class="s">Sistem mengelompokkan rambu berdasarkan warna dominan dan bentuknya.</div></div>
      <div class="grid3">{kartu_kelas}</div>

      <div class="sec"><div class="t">Cara kerjanya</div>
        <div class="s">Empat tahap sederhana dari foto sampai hasil.</div></div>
      <div class="how">
        <div class="card"><div class="hnum">1</div><div class="htitle">Praproses</div>
          <div class="kdesc">Gambar diseragamkan ke 400×400 piksel lalu disaring dengan Median Filter untuk meredam noise.</div></div>
        <div class="card"><div class="hnum">2</div><div class="htitle">Segmentasi warna</div>
          <div class="kdesc">Ruang warna HSV memisahkan area kuning, merah, dan biru.</div></div>
        <div class="card"><div class="hnum">3</div><div class="htitle">Morfologi</div>
          <div class="kdesc">Closing persegi 5×5 menutup lubang kecil, lalu opening silang 3×3 membersihkan noise pada mask.</div></div>
        <div class="card"><div class="hnum">4</div><div class="htitle">Analisis bentuk</div>
          <div class="kdesc">Fitur kontur menentukan bentuk dan memilih kelas rambu yang paling sesuai.</div></div>
      </div>
      <div class="foot">Dibuat dengan Python, OpenCV &amp; Streamlit · Kelompok 4</div>
    </div>
    """)
    st.stop()

# =============================================================================
# PROSES
# =============================================================================
citra = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
if citra is None:
    st.error("Gambar tidak bisa dibaca. Coba file lain.")
    st.stop()

with st.spinner("Memproses gambar..."):
    hasil = jalankan_pipeline(citra, CFG)

label = hasil["pred_label"]
fitur = hasil["fitur"]
resize = hasil["citra_resize"]
terdeteksi = label in KELAS
hasil_garis = gambar_garis_sesuai_bentuk(resize, fitur, warna=(0, 255, 0), tebal=3)

# =============================================================================
# BAGIAN HASIL
# =============================================================================
if terdeteksi:
    k = KELAS[label]
    kartu_hasil = f"""
    <div class="verdict" style="--c:{k['hex']};--cs:{k['hex']}30;--cl:{k['hex']}66">
      <div class="vsmall">Hasil prediksi</div>
      <div class="vlabel">{k['ikon']} {label}</div>
      <div class="varti">{k['arti']}</div>
      <div class="chips">
        <div class="chip">Bentuk<b>{fitur['bentuk']}</b></div>
        <div class="chip">Aspect ratio<b>{fitur['aspect_ratio']:.2f}</b></div>
        <div class="chip">Waktu proses<b>{hasil['waktu_ms']:.0f} ms</b></div>
      </div>
    </div>"""
else:
    kartu_hasil = """
    <div class="warn">
      <div class="vsmall">Hasil prediksi</div>
      <div class="vlabel" style="--c:#FFC400;--cl:#FFC40066">🔍 Tidak terdeteksi</div>
      <div class="varti">Tidak ada kontur yang lolos seleksi. Coba foto yang lebih jelas,
      pencahayaan cukup, dan rambu berada di tengah gambar.</div>
    </div>"""

html(f"""
<div class="rs">
  <div class="sec"><div class="t">Hasil pengenalan</div>
    <div class="s">Garis hijau mengikuti bentuk rambu yang berhasil dideteksi.</div></div>
  <div class="res">
    <div class="imgbox"><img src="{ke_data_uri(hasil_garis)}"/>
      <div class="cap">Citra hasil deteksi · 400×400 px</div></div>
    {kartu_hasil}
  </div>
</div>
""")

# =============================================================================
# TAHAPAN PROSES
# =============================================================================
warna_tampil = KELAS[label]["bgr"] if terdeteksi else (200, 200, 200)
if terdeteksi:
    m_awal = hasil["mask_awal"][label]
    m_bersih = hasil["mask_bersih"][label]
    nama_mask = f"Mask HSV · {label}"
else:
    m_awal = cv2.bitwise_or(cv2.bitwise_or(*list(hasil["mask_awal"].values())[:2]), list(hasil["mask_awal"].values())[2])
    m_bersih = cv2.bitwise_or(cv2.bitwise_or(*list(hasil["mask_bersih"].values())[:2]), list(hasil["mask_bersih"].values())[2])
    nama_mask = "Mask HSV · gabungan"

langkah = [
    ("Resize", "Diseragamkan ke 400×400", ke_data_uri(resize)),
    ("Median Filter", "Meredam noise bintik (ksize 3)", ke_data_uri(hasil["citra_blur"])),
    (nama_mask, "Memisahkan warna rambu", ke_data_uri(mask_berwarna(m_awal, warna_tampil), png=True)),
    ("Morfologi", "Closing 5×5 lalu opening silang 3×3", ke_data_uri(mask_berwarna(m_bersih, warna_tampil), png=True)),
    ("Hasil deteksi", "Kontur &amp; bentuk rambu", ke_data_uri(hasil_garis)),
]
kartu_langkah = ""
for i, (judul, ket, uri) in enumerate(langkah, 1):
    kartu_langkah += f"""
    <div class="card step" style="animation-delay:{i*0.08}s">
      <img src="{uri}"/>
      <div class="sh"><div class="sn">{i}</div><div class="st">{judul}</div></div>
      <div class="sd">{ket}</div>
    </div>"""

html(f"""
<div class="rs">
  <div class="sec"><div class="t">Tahapan pemrosesan</div>
    <div class="s">Dari gambar asli sampai rambu berhasil dikenali.</div></div>
  <div class="steps">{kartu_langkah}</div>
</div>
""")

# =============================================================================
# SEMUA MASK WARNA
# =============================================================================
kartu_mask = ""
for nama, kk in KELAS.items():
    menang = " win" if (terdeteksi and nama == label) else ""
    tag = '<span class="tag">TERPILIH</span>' if menang else ""
    uri = ke_data_uri(mask_berwarna(hasil["mask_bersih"][nama], kk["bgr"]), png=True)
    kartu_mask += f"""
    <div class="card mcard{menang}" style="--c:{kk['hex']}">
      <img src="{uri}"/>
      <div class="mname"><span>{kk['ikon']} {nama}</span>{tag}</div>
    </div>"""

html(f"""
<div class="rs">
  <div class="sec"><div class="t">Perbandingan mask tiap kelas</div>
    <div class="s">Sistem memeriksa ketiga warna, lalu memilih kelas dengan kandidat kontur terbaik.</div></div>
  <div class="grid3">{kartu_mask}</div>
</div>
""")

# =============================================================================
# DETAIL FITUR
# =============================================================================
if terdeteksi:
    data_fitur = [
        (f"{fitur['luas']:.0f} px", "Luas kontur", "Jumlah piksel area rambu."),
        (f"{fitur['aspect_ratio']:.2f}", "Aspect ratio", "Lebar dibagi tinggi kotak pembatas."),
        (f"{fitur['extent']:.2f}", "Extent", "Luas kontur dibagi luas kotak pembatas."),
        (f"{fitur['solidity']:.2f}", "Solidity", "Luas kontur dibagi luas convex hull."),
        (f"{fitur['rasio_warna_box']:.2f}", "Rasio warna box", "Porsi piksel warna target dalam kotak."),
        (f"{fitur['vertices']}", "Jumlah sudut", "Hasil penyederhanaan kontur."),
        (f"{hasil['skor']:.0f}", "Skor kandidat", "Nilai gabungan pemilih kontur terbaik."),
        (f"{hasil['waktu_ms']:.0f} ms", "Waktu proses", "Lama seluruh pipeline berjalan."),
    ]
    kartu_fitur = ""
    for i, (v, kunci, ket) in enumerate(data_fitur):
        kartu_fitur += f"""
        <div class="card stat" style="animation-delay:{i*0.05}s">
          <div class="sv">{v}</div><div class="sk">{kunci}</div><div class="sx">{ket}</div>
        </div>"""
    html(f"""
    <div class="rs">
      <div class="sec"><div class="t">Detail fitur bentuk</div>
        <div class="s">Nilai-nilai yang dihitung dari kontur rambu terpilih.</div></div>
      <div class="stats">{kartu_fitur}</div>
    </div>
    """)

html("""
<div class="rs"><div class="foot">Dibuat dengan Python, OpenCV &amp; Streamlit · Kelompok 4</div></div>
""")