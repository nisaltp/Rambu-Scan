"""
pcd_rambu.py
Pipeline pengenalan rambu lalu lintas, mengikuti notebook revisi terbaru.

Konfigurasi dasar : Konfig_2_Seimbang_Pudar_5x5 (terbaik di 10 citra dev)
                    + penyesuaian HSV kuning dan merah (cfg_dasar_rev)
Opsi terbaik      : Opsi_2_Tahan_Salt_Pepper
                    Median (ksize 3) + closing persegi 5x5 + opening silang 3x3
Deteksi           : prediksi_bentuk_v2_rev, garis hijau gambar_garis_presisi_v2
"""
import time
import cv2
import numpy as np

# Konfig_2_Seimbang_Pudar_5x5 + penyesuaian HSV (cfg_dasar_rev di notebook)
CFG = {
    "ukuran": (400, 400),
    "ukuran_median": 3,
    "ukuran_gaussian_opsi3": 3,
    "ukuran_blur": 5,
    "pakai_median": True,
    "s_kuning": 60,
    "s_merah": 75,
    "s_biru": 94,
    "v_min": 30,
    "v_biru_min": 40,
    "h_kuning": (12, 34),
    "h_merah": (7, 170),
    "h_biru": (102, 124),
    "ukuran_kernel": 5,
    "batas_luas": 500,
    "max_luas": 40000,
    "min_ar": 0.50,
    "max_ar": 1.80,
    "min_extent": 0.28,
    "min_solidity": 0.38,
    "min_rasio_warna_box": 0.24,
}

# Opsi filter dan morfologi terbaik hasil perbandingan di notebook (dipakai deploy)
OPSI_TERBAIK = "Opsi_2_Tahan_Salt_Pepper"

def _ksize_ganjil(ksize, default=3, min_val=3):
    k = int(ksize) if ksize is not None else default
    if k < min_val:
        k = min_val
    return k if k % 2 == 1 else k + 1


def segmentasi_hsv_v2(citra_blur, cfg):
    hsv = cv2.cvtColor(citra_blur, cv2.COLOR_BGR2HSV)
    v_min = cfg["v_min"]

    # 1. Peringatan (Kuning / kuning ke-oranye-an karena karat/kusam)
    hk_min, hk_max = cfg["h_kuning"]
    mask_peringatan = cv2.inRange(
        hsv,
        np.array([hk_min, cfg["s_kuning"], v_min]),
        np.array([hk_max, 255, 255])
    )

    # 2. Larangan (Merah -> saturasi lebih rendah agar rambu merah memudar/aus tetap terbaca)
    hm_bawah, hm_atas = cfg["h_merah"]
    merah_bawah = cv2.inRange(
        hsv,
        np.array([0, cfg["s_merah"], v_min]),
        np.array([hm_bawah, 255, 255])
    )
    merah_atas = cv2.inRange(
        hsv,
        np.array([hm_atas, cfg["s_merah"], v_min]),
        np.array([180, 255, 255])
    )
    mask_larangan = cv2.bitwise_or(merah_bawah, merah_atas)

    # 3. Perintah/Petunjuk (Biru -> mendukung ambang kecerahan khusus biru gelap bila ada)
    hb_min, hb_max = cfg["h_biru"]
    v_biru = max(10, cfg.get("v_biru_min", v_min))
    mask_perintah = cv2.inRange(
        hsv,
        np.array([hb_min, cfg["s_biru"], v_biru]),
        np.array([hb_max, 255, 255])
    )

    return {
        "Peringatan": mask_peringatan,
        "Larangan": mask_larangan,
        "Perintah/Petunjuk": mask_perintah
    }


def terapkan_filter_dan_morfologi(citra_resize, fn_hsv, cfg, opsi):
    """
    Menerapkan filter spasial & operasi morfologi sesuai 3 opsi pada tabel:
    - Opsi 1: Bilateral(d=7, 50, 50) + MORPH_ELLIPSE (Opening lalu Closing)
    - Opsi 2: Median(ksize=3/5) + MORPH_RECT(5x5) Closing + MORPH_CROSS(3x3) Opening
    - Opsi 3: Gaussian(ksize=3/5, sigma=0) + MORPH_RECT(3x3) Opening (1 iterasi)
    """
    k_med = _ksize_ganjil(cfg.get("ukuran_median", 3), default=3, min_val=3)
    k_gauss = _ksize_ganjil(cfg.get("ukuran_gaussian_opsi3", 3), default=3, min_val=3)
    k_ell = _ksize_ganjil(cfg.get("ukuran_kernel", 5), default=5, min_val=3)

    if opsi == "Opsi_1_Presisi_Tepi":
        citra_filter = cv2.bilateralFilter(citra_resize, d=7, sigmaColor=50, sigmaSpace=50)
        mask_awal = fn_hsv(citra_filter, cfg)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ell, k_ell))
        mask_bersih = {}
        for label, mask in mask_awal.items():
            opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
            mask_bersih[label] = closing

    elif opsi == "Opsi_2_Tahan_Salt_Pepper":
        citra_filter = cv2.medianBlur(citra_resize, k_med)
        mask_awal = fn_hsv(citra_filter, cfg)
        k_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        mask_bersih = {}
        for label, mask in mask_awal.items():
            closing = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_rect)
            opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, k_cross)
            mask_bersih[label] = opening

    elif opsi == "Opsi_3_Real_Time":
        citra_filter = cv2.GaussianBlur(citra_resize, (k_gauss, k_gauss), 0)
        mask_awal = fn_hsv(citra_filter, cfg)
        k_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask_bersih = {
            label: cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_rect, iterations=1)
            for label, mask in mask_awal.items()
        }

    else:
        raise ValueError(f"Opsi tidak dikenali: {opsi}")

    return citra_filter, mask_awal, mask_bersih


def ekstrak_fitur_bentuk_v2_rev(kontur, mask_label, ukuran_citra=(400, 400), label_kelas=None):
    lebar_img, tinggi_img = ukuran_citra
    luas = cv2.contourArea(kontur)
    x, y, w, h = cv2.boundingRect(kontur)
    aspect_ratio = (w / float(h)) if h > 0 else 0.0
    luas_bbox = float(w * h)
    extent = min(1.0, luas / luas_bbox) if luas_bbox > 0 else 0.0

    roi_mask = mask_label[y:y+h, x:x+w]
    piksel_aktif_roi = float(np.count_nonzero(roi_mask))
    rasio_warna_box = min(1.0, piksel_aktif_roi / luas_bbox) if luas_bbox > 0 else 0.0

    hull = cv2.convexHull(kontur)
    luas_hull = cv2.contourArea(hull)
    solidity = min(1.0, luas / float(luas_hull)) if luas_hull > 0 else 0.0

    keliling = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.04 * keliling, True)
    vertices = len(approx)
    circularity = (4.0 * np.pi * luas_hull / float(keliling * keliling)) if keliling > 0 else 0.0

    if label_kelas == "Peringatan" and 0.60 <= aspect_ratio <= 1.45:
        bentuk = "Belah Ketupat"
    elif vertices == 3:
        bentuk = "Segitiga/Belah Ketupat"
    elif circularity >= 0.68 and 0.68 <= aspect_ratio <= 1.40 and extent < 0.80:
        bentuk = "Lingkaran/Elips"
    elif 0.50 <= aspect_ratio <= 2.00 and extent >= 0.42:
        bentuk = "Persegi/Poligon"
    else:
        bentuk = "Poligon/Lainnya"

    menyentuh_tepi = (
        x <= 2 or y <= 2 or (x + w) >= (lebar_img - 2) or (y + h) >= (tinggi_img - 2)
    )

    return {
        "luas": luas,
        "bbox": (x, y, w, h),
        "kontur": kontur,
        "hull": hull,
        "approx": approx,
        "aspect_ratio": aspect_ratio,
        "extent": extent,
        "rasio_warna_box": rasio_warna_box,
        "solidity": solidity,
        "vertices": vertices,
        "bentuk": bentuk,
        "menyentuh_tepi": menyentuh_tepi
    }


def satukan_bbox_terdekat(mask_kelas, bbox_awal, margin=4, min_luas_pecahan=180):
    """
    Hanya menyatukan pecahan yang benar-benar menempel/berada di dalam satu papan rambu
    (margin ketat 4px) agar tidak ikut menarik daun/pohon/tiang di sekitar rambu.
    """
    if mask_kelas is None or bbox_awal is None:
        return bbox_awal

    x0, y0, w0, h0 = bbox_awal
    x1, y1, x2, y2 = x0, y0, x0 + w0, y0 + h0

    kontur_list, _ = cv2.findContours(mask_kelas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for k in kontur_list:
        if cv2.contourArea(k) < min_luas_pecahan:
            continue
        kx, ky, kw, kh = cv2.boundingRect(k)
        kx2, ky2 = kx + kw, ky + kh
        if kw > w0 * 1.4 or kh > h0 * 1.4:
            continue
        if not (kx2 < x1 - margin or kx > x2 + margin or ky2 < y1 - margin or ky > y2 + margin):
            x1 = min(x1, kx)
            y1 = min(y1, ky)
            x2 = max(x2, kx2)
            y2 = max(y2, ky2)

    return (x1, y1, x2 - x1, y2 - y1)


def gambar_garis_presisi_v2(citra_bgr, fitur, warna=(0, 255, 0), tebal=3, mode_bentuk=True):
    hasil = citra_bgr.copy()
    bbox = (fitur.get("bbox_utuh") or fitur.get("bbox")) if fitur else None
    kontur = fitur.get("hull") if (fitur and fitur.get("hull") is not None) else (fitur.get("kontur") if fitur else None)
    bentuk = fitur.get("bentuk", "-") if fitur else "-"

    if not mode_bentuk or bbox is None:
        if bbox is not None:
            x, y, w, h = bbox
            cv2.rectangle(hasil, (x, y), (x + w, y + h), warna, tebal)
        return hasil

    x, y, w, h = bbox

    if "Belah Ketupat" in bentuk:
        atas = (int(x + w / 2), int(y))
        kanan = (int(x + w), int(y + h / 2))
        bawah = (int(x + w / 2), int(y + h))
        kiri = (int(x), int(y + h / 2))
        titik_diamond = np.array([atas, kanan, bawah, kiri], dtype=np.int32)
        cv2.polylines(hasil, [titik_diamond], isClosed=True, color=warna, thickness=tebal)
        return hasil

    if kontur is not None and len(kontur) >= 5 and "Lingkaran" in bentuk:
        elips = cv2.fitEllipse(kontur)
        cv2.ellipse(hasil, elips, warna, tebal)
        return hasil

    cv2.rectangle(hasil, (x, y), (x + w, y + h), warna, tebal)
    return hasil


def prediksi_bentuk_v2_rev(mask_bersih, cfg):
    kandidat_kelas = {}
    ukuran_citra = cfg.get("ukuran", (400, 400))
    lebar_img, tinggi_img = ukuran_citra

    for label, mask in mask_bersih.items():
        kontur_list, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        terbaik_di_kelas = None
        skor_terbaik_kelas = -1.0

        for kontur in kontur_list:
            fitur = ekstrak_fitur_bentuk_v2_rev(kontur, mask, ukuran_citra=ukuran_citra, label_kelas=label)
            luas = fitur["luas"]
            ar = fitur["aspect_ratio"]
            ext = fitur["extent"]
            sol = fitur["solidity"]
            rasio_wb = fitur["rasio_warna_box"]
            x, y, w, h = fitur["bbox"]

            if luas < cfg["batas_luas"] or luas > cfg["max_luas"]:
                continue
            if ar < cfg["min_ar"] or ar > cfg["max_ar"]:
                continue
            if ext < cfg["min_extent"]:
                continue
            if sol < cfg["min_solidity"]:
                continue
            if rasio_wb < cfg["min_rasio_warna_box"]:
                continue

            cx = x + (w / 2.0)
            cy = y + (h / 2.0)

            penalti_ar = 1.0 / (1.0 + 0.30 * abs(ar - 1.0))
            penalti_tepi = 0.40 if fitur["menyentuh_tepi"] else 1.0

            if cy > 0.62 * tinggi_img or (y + h) > 0.85 * tinggi_img:
                penalti_bawah = 0.05
            else:
                penalti_bawah = 1.0

            di_tengah = (
                0.20 * lebar_img <= cx <= 0.80 * lebar_img
                and 0.15 * tinggi_img <= cy <= 0.65 * tinggi_img
            )
            dukungan_larangan = 1.10 if (label == "Larangan" and di_tengah and 0.65 <= ar <= 1.38) else 1.0

            faktor_biru = 1.0
            if label == "Perintah/Petunjuk":
                if di_tengah and ext >= 0.42 and not fitur["menyentuh_tepi"]:
                    faktor_biru = 1.30
                elif fitur["menyentuh_tepi"] and w > 0.48 * lebar_img:
                    faktor_biru = 0.45

            bonus_bentuk = 1.0
            if label == "Peringatan" and fitur["bentuk"] == "Belah Ketupat":
                bonus_bentuk = 1.50
            elif label == "Larangan" and fitur["bentuk"] == "Belah Ketupat":
                bonus_bentuk = 0.60

            skor = (
                (luas ** 0.56)
                * (0.45 + ext)
                * (0.45 + rasio_wb)
                * (0.45 + sol)
                * penalti_ar
                * penalti_tepi
                * penalti_bawah
                * dukungan_larangan
                * faktor_biru
                * bonus_bentuk
            )

            if skor > skor_terbaik_kelas:
                skor_terbaik_kelas = skor
                terbaik_di_kelas = {**fitur, "skor": skor}

        if terbaik_di_kelas is not None:
            kandidat_kelas[label] = terbaik_di_kelas

    if not kandidat_kelas:
        return "Tidak Terdeteksi", -1.0, {
            "luas": 0.0,
            "bbox": None,
            "bbox_utuh": None,
            "kontur": None,
            "hull": None,
            "approx": None,
            "aspect_ratio": 0.0,
            "extent": 0.0,
            "rasio_warna_box": 0.0,
            "solidity": 0.0,
            "vertices": 0,
            "bentuk": "-",
            "menyentuh_tepi": False
        }

    label_pemenang = max(kandidat_kelas.keys(), key=lambda k: kandidat_kelas[k]["skor"])
    data_pemenang = kandidat_kelas[label_pemenang]

    bbox_utuh = satukan_bbox_terdekat(
        mask_bersih[label_pemenang],
        data_pemenang["bbox"],
        margin=4,
        min_luas_pecahan=180
    )

    return label_pemenang, data_pemenang["skor"], {
        "luas": data_pemenang["luas"],
        "bbox": data_pemenang["bbox"],
        "bbox_utuh": bbox_utuh,
        "kontur": data_pemenang["kontur"],
        "hull": data_pemenang["hull"],
        "approx": data_pemenang["approx"],
        "aspect_ratio": data_pemenang["aspect_ratio"],
        "extent": data_pemenang["extent"],
        "rasio_warna_box": data_pemenang["rasio_warna_box"],
        "solidity": data_pemenang["solidity"],
        "vertices": data_pemenang["vertices"],
        "bentuk": data_pemenang["bentuk"],
        "menyentuh_tepi": data_pemenang["menyentuh_tepi"]
    }


def jalankan_pipeline(citra_bgr, cfg=CFG, opsi=OPSI_TERBAIK):
    """Sama dengan jalankan_opsi_mandiri_rev di notebook, tetapi menerima array gambar hasil upload."""
    waktu_mulai = time.perf_counter()
    if citra_bgr is None:
        raise ValueError("Gambar tidak valid / tidak terbaca.")

    citra_resize = cv2.resize(citra_bgr, cfg.get("ukuran", (400, 400)), interpolation=cv2.INTER_AREA)
    citra_filter, mask_awal, mask_bersih = terapkan_filter_dan_morfologi(
        citra_resize, segmentasi_hsv_v2, cfg, opsi
    )
    pred_label, skor, fitur = prediksi_bentuk_v2_rev(mask_bersih, cfg)
    waktu_ms = (time.perf_counter() - waktu_mulai) * 1000

    return {
        "citra_resize": citra_resize,
        "citra_blur": citra_filter,
        "mask_awal": mask_awal,
        "mask_bersih": mask_bersih,
        "pred_label": pred_label,
        "skor": skor,
        "fitur": fitur,
        "waktu_ms": waktu_ms,
    }


# Nama lama dipertahankan agar app.py tetap kompatibel
gambar_garis_sesuai_bentuk = gambar_garis_presisi_v2