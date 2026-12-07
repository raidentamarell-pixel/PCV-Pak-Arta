# Pengukuran Jarak 3D dengan Kamera Stereo (OpenCV)

Laporan proyek **stereo vision**: kalibrasi dua kamera, perekaman video *side-by-side*, estimasi peta kedalaman (*disparity* → 3D), dan pengukuran jarak nyata (cm) antar titik yang diklik pada video.

**Penulis:** Raiden Arzu Tamarell
**Tanggal:** 7 Desember 2026
**Bahasa / Library:** Python 3, OpenCV (`cv2`), NumPy

---

## Daftar Isi

1. [Latar Belakang dan Tujuan](#1-latar-belakang-dan-tujuan)
2. [Dasar Teori Singkat](#2-dasar-teori-singkat)
3. [Arsitektur Program](#3-arsitektur-program)
4. [Alur Kerja (Pipeline)](#4-alur-kerja-pipeline)
5. [Cara Penggunaan](#5-cara-penggunaan)
6. [Hasil Demo](#6-hasil-demo)
7. [Analisis dan Pembahasan](#7-analisis-dan-pembahasan)
8. [Keterbatasan dan Saran Perbaikan](#8-keterbatasan-dan-saran-perbaikan)
9. [Kesimpulan](#9-kesimpulan)

---

## 1. Latar Belakang dan Tujuan

Kamera tunggal tidak dapat mengetahui jarak nyata suatu objek. Dengan dua kamera yang dipasang sejajar (**stereo**), perbedaan posisi objek pada kedua gambar (*disparity*) dapat diubah menjadi kedalaman (jarak) melalui triangulasi.

**Tujuan proyek:**

- Mengkalibrasi sepasang kamera menggunakan papan catur (*chessboard*).
- Merekam video stereo dalam format *side-by-side* (kiri | kanan).
- Menghitung peta kedalaman tiap *frame*.
- Mengukur jarak 3D antar titik yang dipilih pengguna secara interaktif, lalu menyimpannya ke CSV.

---

## 2. Dasar Teori Singkat

Untuk dua kamera yang sudah **terrektifikasi** (baris piksel sejajar), kedalaman suatu titik adalah:

```
Z = (f · B) / d
```

| Simbol | Arti |
|--------|------|
| `Z` | jarak titik ke kamera |
| `f` | panjang fokus (piksel) |
| `B` | *baseline*, jarak antar pusat kedua kamera |
| `d` | *disparity*, selisih koordinat x titik pada gambar kiri dan kanan |

Pada program ini, konversi dari *disparity* ke koordinat 3D `(X, Y, Z)` dilakukan oleh `cv2.reprojectImageTo3D` menggunakan matriks reproyeksi **Q** hasil `cv2.stereoRectify`. Satuan jarak mengikuti ukuran kotak papan catur (default **cm**).

Jarak antara dua titik `P_a` dan `P_b` dihitung sebagai norma Euclidean:

```
jarak = ‖P_b − P_a‖ = √(Δx² + Δy² + Δz²)
```

---

## 3. Arsitektur Program

Program berupa satu skrip CLI dengan empat subperintah:

| Subperintah | Fungsi |
|-------------|--------|
| `calibrate` | Kalibrasi dari folder pasangan gambar papan catur (kiri/kanan) |
| `live-calibrate` | Kalibrasi langsung dari dua kamera (Space = ambil, Enter = kalibrasi) |
| `record` | Merekam video *side-by-side* dari dua kamera sesuai resolusi kalibrasi |
| `measure` | Memutar video, menampilkan *depth overlay*, dan mengukur jarak antar titik |

Fungsi-fungsi utama:

| Fungsi | Peran |
|--------|-------|
| `chessboard_points` | Deteksi sudut papan catur + penghalusan sub-piksel (`cornerSubPix`) |
| `calibrate` | Kalibrasi intrinsik tiap kamera, kalibrasi stereo, rektifikasi, simpan `.npz` |
| `create_stereo_matcher` | Membuat `StereoSGBM` (mode `3WAY`) |
| `disparity_map` | Menghitung disparity (dibagi 16 karena format fixed-point OpenCV) |
| `depth_data` | Reproyeksi ke 3D + mask validitas (rentang jarak, ROI, nilai finite) |
| `depth_colormap` | Pewarnaan kedalaman (dekat = merah, jauh = biru) dengan colormap TURBO |
| `raw_to_rectified_map` | Memetakan klik pada gambar asli ke koordinat gambar terrektifikasi |
| `point_3d` | Posisi 3D median di sekitar titik klik (tahan terhadap *noise*) |
| `append_point_distances` | Menyimpan hasil ukur ke CSV |
| `load_calibration` | Memuat `.npz`, mendukung format lama (satuan mm → cm) |

---

## 4. Alur Kerja (Pipeline)

```
Papan catur ──► Deteksi sudut ──► Kalibrasi tiap kamera ──► Kalibrasi stereo
                                                              │
                                                              ▼
                                                     stereoRectify (Q, R1, R2, P1, P2)
                                                              │
Video side-by-side ──► Pisah kiri|kanan ──► remap (rektifikasi) ──► StereoSGBM
                                                              │
                                                              ▼
                                          disparity ──► reprojectImageTo3D ──► mask valid
                                                              │
                                                              ▼
                                  klik 2 titik ──► median 3D ──► jarak (cm) ──► CSV
```

### 4.1 Kalibrasi

1. Deteksi sudut dalam (*inner corners*) papan catur di gambar kiri dan kanan; pasangan yang gagal dilewati.
2. Minimal **8 pasangan valid** diperlukan.
3. `cv2.calibrateCamera` dijalankan untuk kamera kiri dan kanan (intrinsik + distorsi).
4. `cv2.stereoCalibrate` dengan `CALIB_FIX_INTRINSIC` menghasilkan rotasi `R` dan translasi `T`.
5. `cv2.stereoRectify` (`CALIB_ZERO_DISPARITY`, `alpha=1`) menghasilkan peta rektifikasi. Dengan `alpha=1` seluruh gambar dipertahankan (tanpa *crop*), sehingga dapat muncul tepi hitam.
6. Gambar pemeriksaan rektifikasi disimpan, lengkap dengan garis horizontal dan **galat vertikal sudut** (rata-rata dan maksimum, dalam piksel). Nilai kecil berarti baris piksel kedua kamera sudah sejajar.
7. Validasi *baseline* (`‖T‖`) agar tidak nol/tidak valid.

### 4.2 Pencocokan Stereo (StereoSGBM)

| Parameter | Nilai |
|-----------|-------|
| `numDisparities` | 128 (default, kelipatan 16) |
| `blockSize` | 7 (default, harus ganjil) |
| `P1 / P2` | `8·b²` / `32·b²` |
| `uniquenessRatio` | 3 |
| `disp12MaxDiff` | 5 |
| `preFilterCap` | 63 |
| `mode` | `SGBM_3WAY` |

### 4.3 Mask Validitas Kedalaman

Sebuah piksel dianggap valid jika:

- *disparity* terbatas (finite) dan `> min_disparity + 0.5`,
- koordinat 3D terbatas,
- berada di dalam ROI (area yang tumpang-tindih pada kedua kamera setelah rektifikasi, di-*erode* sebesar ukuran blok),
- `min_distance_cm ≤ Z ≤ max_distance_cm` (default 20–400 cm).

### 4.4 Pengukuran Interaktif

- Video dijeda dengan **Space**, lalu klik titik pada gambar kamera kiri (gambar asli, bukan hasil rektifikasi).
- Klik dipetakan ke koordinat terrektifikasi memakai `cv2.undistortPoints`.
- Posisi 3D tiap titik = **median** dari jendela piksel valid di sekitarnya. Jendela diperlebar bertahap (radius 3 → 6 → 12) sampai ada minimal 5 piksel valid; jika tetap gagal, hasil `n/a`.
- Jarak tiap segmen berurutan (`P1–P2`, `P2–P3`, ...) dan total ditampilkan; tombol **S** menyimpan ke CSV.

Format CSV (`point_distances.csv`):

```
timestamp_seconds, segment, point_a_px, point_b_px, distance_cm, dx_cm, dy_cm, dz_cm
```

---

## 5. Cara Penggunaan

### Instalasi

```bash
pip install opencv-python numpy
```

### Kalibrasi dari folder gambar

```bash
python stereo.py calibrate \
  --left-dir data/left --right-dir data/right \
  --pattern-cols 9 --pattern-rows 6 \
  --square-size-cm 2.5 \
  --output stereo_calibration.npz
```

> `--pattern-cols/rows` adalah jumlah **sudut dalam**, bukan jumlah kotak. Ganti `9` dan `6` sesuai papan yang dipakai.

### Kalibrasi langsung dari kamera

```bash
python stereo.py live-calibrate --left-index 1 --right-index 2 \
  --pattern-cols 9 --pattern-rows 6
```

### Merekam video stereo

```bash
python stereo.py record --calibration stereo_calibration.npz \
  --output Demo_Project.mp4 --fps 30
```

### Mengukur jarak dari video

```bash
python stereo.py measure --calibration stereo_calibration.npz \
  --video Demo_Project.mp4 \
  --num-disparities 128 --block-size 7 \
  --min-distance-cm 20 --max-distance-cm 400 \
  --points-csv point_distances.csv
```

### Kontrol keyboard / mouse (mode `measure`)

| Input | Fungsi |
|-------|--------|
| `Space` | Jeda / lanjut |
| Klik kiri | Tambah titik (saat jeda) |
| `U` / klik kanan | Hapus titik terakhir |
| `C` | Hapus semua titik |
| `D` | Ganti tampilan *depth overlay* / kamera saja |
| `S` | Simpan jarak ke CSV (saat jeda, minimal 2 titik) |
| `Q` / `Esc` | Keluar |

---

## 6. Hasil Demo

Video demo: `Demo_Project.mkv` (letakkan di repositori atau lampirkan tautan, misalnya via GitHub Releases karena ukuran file besar).

### 6.1 Tampilan *Depth Overlay* (Frame 53, t = 1,77 s)

![Depth overlay](assets/hasil-depth-overlay.png)

Peta kedalaman ditumpuk pada gambar kamera kiri (merah = dekat, biru = jauh). Legenda di kanan atas menunjukkan skala jarak.

| Parameter | Nilai |
|-----------|-------|
| Status | Playing |
| Valid depth | **48,4 %** |
| Median Z | **509,1 cm** |
| Batas atas legenda | ± 929 cm |

### 6.2 Pengukuran Jarak Antar Titik (Frame 75, t = 2,50 s)

![Pengukuran](assets/hasil-pengukuran.png)

Video dijeda, dua titik diklik pada ujung atas dan bawah sebuah objek silindris yang dipegang orang di tengah gambar. Garis hijau menandakan kedua titik memiliki kedalaman valid.

| Parameter | Nilai |
|-----------|-------|
| Jumlah titik | 2 |
| **Jarak P1–P2** | **22,3 cm** |
| Valid depth | 47,3 % |
| Median Z (seluruh *frame*) | 598,9 cm |

### 6.3 Validasi terhadap Ukuran Sebenarnya

Isi tabel berikut setelah mengukur objek dengan penggaris/meteran:

| Objek | Ukuran sebenarnya (cm) | Hasil stereo (cm) | Galat mutlak (cm) | Galat relatif (%) |
|-------|------------------------|-------------------|-------------------|-------------------|
| Objek silindris (frame 75) | _isi_ | 22,3 | _isi_ | _isi_ |

Rumus galat relatif:

```
Galat relatif (%) = |hasil − sebenarnya| / sebenarnya × 100
```

---

## 7. Analisis dan Pembahasan

1. **Sistem berjalan end-to-end.** Kalibrasi, rektifikasi, peta kedalaman, dan pengukuran interaktif berfungsi pada video nyata; hasil ukur dapat dibaca langsung di layar dan disimpan ke CSV.
2. **Cakupan kedalaman valid hanya sekitar 47–48 %.** Ini wajar pada pencocokan stereo berbasis blok. Area tanpa tekstur (dinding putih, plafon, permukaan polos) sulit dicocokkan sehingga tidak mendapat nilai disparity.
3. **Objek dekat dan berstruktur tampak lebih stabil.** Orang yang berdiri di tengah dan kursi/meja di dekatnya memperoleh warna kedalaman yang relatif konsisten (oranye-merah). Latar belakang jauh (jendela, rak) tampak berwarna acak dan bergaris-garis horizontal, tanda ketidakpastian disparity pada jarak jauh.
4. **Resolusi kedalaman menurun terhadap jarak.** Dari `Z = f·B/d`, perubahan `d` sebesar 1 piksel menyebabkan galat `ΔZ ≈ Z²/(f·B)`, jadi galat membesar secara kuadratik terhadap jarak. Median Z pada *frame* berada di kisaran 5–6 m, sehingga bagian latar rentan galat besar. Pengukuran paling andal dilakukan pada objek yang lebih dekat ke kamera.
5. **Pemakaian median** pada `point_3d` membuat pengukuran lebih tahan terhadap piksel pencilan dibanding membaca satu piksel saja.
6. **Catatan konfigurasi.** Median Z (509 dan 599 cm) dan legenda hingga ± 929 cm melebihi batas default `--max-distance-cm 400`, sehingga pada demo ini kemungkinan nilai batas jarak dinaikkan saat menjalankan `measure`.

---

## 8. Keterbatasan dan Saran Perbaikan

| Keterbatasan | Saran |
|--------------|-------|
| Area tanpa tekstur tidak punya disparity | Tambahkan pencahayaan/pola tekstur, atau gunakan proyektor pola (*structured light*) |
| Galat membesar pada jarak jauh | Perbesar *baseline* kamera, pakai resolusi lebih tinggi |
| Artefak garis horizontal dan *speckle* | Aktifkan `speckleWindowSize` (saat ini 0), tambah filter WLS/median pada disparity |
| Kalibrasi sensitif terhadap variasi pose | Ambil >15 pasangan dengan sudut, jarak, dan posisi papan yang bervariasi; periksa RMS dan galat vertikal rektifikasi |
| Kedua kamera tidak tersinkron perangkat keras | Gunakan kamera dengan sinkronisasi (*genlock*) atau minimalkan gerakan objek saat merekam |
| Titik dipilih manual | Tambahkan deteksi objek otomatis (misalnya segmentasi) untuk mengukur dimensi tanpa klik |
| Pengukuran hanya offline dari video | Tambahkan mode langsung dari dua kamera |

---

## 9. Kesimpulan

Proyek ini berhasil membangun *pipeline* stereo vision lengkap dengan OpenCV: kalibrasi kamera, rektifikasi, perhitungan disparity dengan StereoSGBM, rekonstruksi 3D, dan pengukuran jarak antar titik dalam satuan cm. Pada demo, jarak objek yang diukur terbaca **22,3 cm** dengan cakupan kedalaman valid ± 48 %. Akurasi paling baik pada objek dekat dengan tekstur jelas, sedangkan area jauh dan polos masih bernoise. Validasi terhadap ukuran sebenarnya (bagian 6.3) disarankan untuk mengkuantifikasi galat sistem.

---

## Struktur Repositori yang Disarankan

```
.
├── README.md
├── stereo.py
├── requirements.txt
├── assets/
│   ├── hasil-depth-overlay.png
│   └── hasil-pengukuran.png
├── stereo_calibration.npz
├── point_distances.csv
└── Demo_Project.mkv        # atau tautan ke video
```

`requirements.txt`:

```
opencv-python
numpy
```
