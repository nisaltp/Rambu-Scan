"""
pcd_rambu.py
Pipeline pengenalan rambu lalu lintas (HSV + Morfologi + Fitur Bentuk).
Diambil dari notebook, versi revisi, tanpa kode Google Colab/Drive.
"""
import time
import cv2
import numpy as np

# Konfigurasi terbaik dari eksperimen di notebook (Konfig_2, kernel 5x5)
CFG = {
        "ukuran": (400, 400),
        "ukuran_blur": 5,
        "s_kuning": 42,
        "s_merah": 28,
        "s_biru": 94,
        "v_min": 35,
        "v_biru_min": 40,
        "h_kuning": (9, 41),
        "h_merah": (15, 165),
        "h_biru": (102, 124),
        "ukuran_kernel": 5,
        "batas_luas": 500,
        "max_luas": 40000,
        "min_ar": 0.50,
        "max_ar": 1.80,
        "min_extent": 0.28,
        "min_solidity": 0.38,
        "min_rasio_warna_box": 0.24
    }


def proses_awal(citra_bgr, ukuran=(400, 400), ukuran_blur=5):
    """
    TAHAP 1: PREPROCESSING
    - Resize ke 400x400 agar ukuran seragam dan waktu komputasi konsisten.
    - Gaussian Blur untuk mereduksi noise halus sebelum segmentasi warna.
    """
    citra_resize = cv2.resize(citra_bgr, ukuran, interpolation=cv2.INTER_AREA)
    citra_blur   = cv2.GaussianBlur(citra_resize, (ukuran_blur, ukuran_blur), 0)
    return citra_resize, citra_blur


def terapkan_mask_warna(citra_bgr, mask):
    """Mengambil warna asli dari citra_bgr hanya pada piksel yang bernilai > 0 di binary mask."""
    return cv2.bitwise_and(citra_bgr, citra_bgr, mask=mask)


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


def morfologi_v2(kumpulan_mask, ukuran_kernel=5):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ukuran_kernel, ukuran_kernel))
    mask_bersih = {}
    for label, mask in kumpulan_mask.items():
        opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
        mask_bersih[label] = closing
    return mask_bersih


def ekstrak_fitur_bentuk_v2(kontur, mask_label, ukuran_citra=(400, 400)):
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

    keliling = cv2.arcLength(kontur, True)
    approx = cv2.approxPolyDP(kontur, 0.035 * keliling, True)
    vertices = len(approx)
    circularity = (4.0 * np.pi * luas / float(keliling * keliling)) if keliling > 0 else 0.0

    # Deteksi belah ketupat (diamond) terutama pada rambu peringatan kuning
    is_diamond = (
        0.78 <= aspect_ratio <= 1.28
        and 0.42 <= extent <= 0.78
        and circularity < 0.85
        and vertices in (4, 5, 6)
    )

    if vertices == 3:
        bentuk = "Segitiga/Belah Ketupat"
    elif is_diamond:
        bentuk = "Belah Ketupat"
    elif circularity >= 0.72 and 0.70 <= aspect_ratio <= 1.35:
        bentuk = "Lingkaran/Elips"
    elif vertices in (4, 5, 6) and 0.45 <= aspect_ratio <= 2.20:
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
        "approx": approx,
        "aspect_ratio": aspect_ratio,
        "extent": extent,
        "rasio_warna_box": rasio_warna_box,
        "solidity": solidity,
        "vertices": vertices,
        "bentuk": bentuk,
        "menyentuh_tepi": menyentuh_tepi
    }


def _titik_belah_ketupat_dari_kontur(kontur, bbox):
    """Membentuk 4 titik belah ketupat (atas, kanan, bawah, kiri) yang pas mengikuti kontur."""
    x, y, w, h = bbox
    pts = kontur.reshape(-1, 2)
    top_pt = pts[np.argmin(pts[:, 1])]
    bottom_pt = pts[np.argmax(pts[:, 1])]
    left_pt = pts[np.argmin(pts[:, 0])]
    right_pt = pts[np.argmax(pts[:, 0])]

    # Pastikan titik ekstrem berada di dalam batas wajar bbox
    atas = (int(np.clip(top_pt[0], x, x + w)), int(np.clip(top_pt[1], y, y + h)))
    kanan = (int(np.clip(right_pt[0], x, x + w)), int(np.clip(right_pt[1], y, y + h)))
    bawah = (int(np.clip(bottom_pt[0], x, x + w)), int(np.clip(bottom_pt[1], y, y + h)))
    kiri = (int(np.clip(left_pt[0], x, x + w)), int(np.clip(left_pt[1], y, y + h)))
    return np.array([atas, kanan, bawah, kiri], dtype=np.int32)


def gambar_garis_sesuai_bentuk(citra_bgr, fitur, warna=(0, 255, 0), tebal=3, mode_bentuk=True):
    """
    Menggambar garis hijau mengikuti bentuk rambu (Lingkaran/Elips, Belah Ketupat,
    Segitiga/Poligon, atau Persegi/kotak) bila mode_bentuk=True.
    """
    hasil = citra_bgr.copy()
    bbox = fitur.get("bbox") if fitur else None
    kontur = fitur.get("kontur") if fitur else None
    bentuk = fitur.get("bentuk", "-") if fitur else "-"

    if not mode_bentuk:
        if bbox is not None:
            x, y, w, h = bbox
            cv2.rectangle(hasil, (x, y), (x + w, y + h), warna, tebal)
        return hasil

    if kontur is not None and len(kontur) >= 5 and "Lingkaran" in bentuk:
        elips = cv2.fitEllipse(kontur)
        cv2.ellipse(hasil, elips, warna, tebal)
        return hasil

    if kontur is not None and len(kontur) >= 4 and "Belah Ketupat" in bentuk and bbox is not None:
        titik_diamond = _titik_belah_ketupat_dari_kontur(kontur, bbox)
        cv2.polylines(hasil, [titik_diamond], isClosed=True, color=warna, thickness=tebal)
        return hasil

    if kontur is not None and len(kontur) >= 3 and (
        "Segitiga" in bentuk or "Poligon" in bentuk
    ):
        rect = cv2.minAreaRect(kontur)
        titik = np.int32(cv2.boxPoints(rect))
        cv2.polylines(hasil, [titik], isClosed=True, color=warna, thickness=tebal)
        return hasil

    if bbox is not None:
        x, y, w, h = bbox
        cv2.rectangle(hasil, (x, y), (x + w, y + h), warna, tebal)

    return hasil


def prediksi_bentuk_v2(mask_bersih, cfg):
    kandidat_kelas = {}
    ukuran_citra = cfg.get("ukuran", (400, 400))
    lebar_img, tinggi_img = ukuran_citra

    for label, mask in mask_bersih.items():
        kontur_list, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        terbaik_di_kelas = None
        skor_terbaik_kelas = -1.0

        for kontur in kontur_list:
            fitur = ekstrak_fitur_bentuk_v2(kontur, mask, ukuran_citra=ukuran_citra)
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

            penalti_ar = 1.0 / (1.0 + 0.20 * abs(ar - 1.0))
            penalti_tepi = 0.65 if fitur["menyentuh_tepi"] else 1.0
            penalti_bawah = 0.40 if (cy > 0.62 * tinggi_img and luas < 3000) else 1.0

            di_tengah_larangan = (
                0.25 * lebar_img <= cx <= 0.75 * lebar_img
                and 0.20 * tinggi_img <= cy <= 0.65 * tinggi_img
            )
            dukungan_larangan = 1.35 if (label == "Larangan" and di_tengah_larangan and 0.65 <= ar <= 1.35) else 1.0

            faktor_biru = 1.0
            if label == "Perintah/Petunjuk":
                di_tengah_biru = (
                    0.28 * lebar_img <= cx <= 0.72 * lebar_img
                    and 0.28 * tinggi_img <= cy <= 0.72 * tinggi_img
                )
                if di_tengah_biru and ext >= 0.45 and 2500 <= luas <= 16000 and w <= 0.36 * lebar_img:
                    faktor_biru = 1.45
                elif w > 0.45 * lebar_img and fitur["menyentuh_tepi"]:
                    faktor_biru = 0.45

            skor = (
                (luas ** 0.58)
                * (0.45 + ext)
                * (0.45 + rasio_wb)
                * (0.45 + sol)
                * penalti_ar
                * penalti_tepi
                * penalti_bawah
                * dukungan_larangan
                * faktor_biru
            )

            if skor > skor_terbaik_kelas:
                skor_terbaik_kelas = skor
                terbaik_di_kelas = {
                    **fitur,
                    "skor": skor
                }

        if terbaik_di_kelas is not None:
            kandidat_kelas[label] = terbaik_di_kelas

    if not kandidat_kelas:
        return "Tidak Terdeteksi", -1.0, {
            "luas": 0.0,
            "bbox": None,
            "kontur": None,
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

    return label_pemenang, data_pemenang["skor"], {
        "luas": data_pemenang["luas"],
        "bbox": data_pemenang["bbox"],
        "kontur": data_pemenang["kontur"],
        "approx": data_pemenang["approx"],
        "aspect_ratio": data_pemenang["aspect_ratio"],
        "extent": data_pemenang["extent"],
        "rasio_warna_box": data_pemenang["rasio_warna_box"],
        "solidity": data_pemenang["solidity"],
        "vertices": data_pemenang["vertices"],
        "bentuk": data_pemenang["bentuk"],
        "menyentuh_tepi": data_pemenang["menyentuh_tepi"]
    }


def jalankan_pipeline(citra_bgr, cfg=CFG):
    """Sama seperti jalankan_v2 di notebook, tapi menerima array gambar (bukan path file)."""
    waktu_mulai = time.perf_counter()
    if citra_bgr is None:
        raise ValueError("Gambar tidak valid / tidak terbaca.")

    citra_resize, citra_blur = proses_awal(
        citra_bgr,
        ukuran=cfg.get("ukuran", (400, 400)),
        ukuran_blur=cfg.get("ukuran_blur", 5)
    )
    mask_awal = segmentasi_hsv_v2(citra_blur, cfg)
    mask_bersih = morfologi_v2(mask_awal, ukuran_kernel=cfg["ukuran_kernel"])
    pred_label, skor, fitur = prediksi_bentuk_v2(mask_bersih, cfg)
    waktu_ms = (time.perf_counter() - waktu_mulai) * 1000

    return {
        "citra_resize": citra_resize,
        "citra_blur": citra_blur,
        "mask_awal": mask_awal,
        "mask_bersih": mask_bersih,
        "pred_label": pred_label,
        "skor": skor,
        "fitur": fitur,
        "waktu_ms": waktu_ms,
    }
