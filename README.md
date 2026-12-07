# Real-Time Human and Object Measurement Using Stereo Vision

## Deskripsi Kode

Kode disini merupakan proyek dari Pengolahan Citra dan Video yang mengimplementasikan **Stereo Vision** untuk mengukur dimensi manusia dan objek secara real time/video menggunakan Stereo Cam.

Kode dirancang untuk mendeteksi manusia secara otomatis, melakukan tracking terhadap objek yang dipegang, serta mengestimasi tinggi badan, panjang dan lebar objek, dan kedalaman objek terhadap kamera dalam sentimeter.

Kode ini dibuat dan dikembangkan dengan Python dengan library OpenCV dan NumPy.

## Konsep Kode

Kode memanfaatkan perbedaan sudut pandang antara kamera kiri dan kanan untuk memperoleh informasi kedalaman suatu objek. Perbedaan posisi piksel pada kedua citra disebut disparity.

Informasi disparity digunakan untuk melakukan rekonstruksi tiga dimensi sehingga ukuran objek dapat diperkirakan tanpa melakukan pengukuran secara langsung menggunakan alat ukur.

Spesifikasi yang digunakan:

- Baseline stereo camera: 10,5 cm.
- Resolusi kamera: 1280 × 720 piksel per kamera.
- Chessboard: 9 × 6 titik sudut internal.
- Ukuran kotak chessboard: 25 × 25 mm.

## Proses Pengolahan Citra dan Video

### 1. Camera Calibration

Kalibrasi dilakukan menggunakan 20 pasangan citra chessboard untuk memperoleh parameter intrinsik, ekstrinsik, dan distorsi kamera. Parameter hasil kalibrasi disimpan dalam file `stereo_params.npz`.

### 2. Stereo Rectification

Citra kamera kiri dan kanan diselaraskan agar titik-titik yang bersesuaian berada pada baris horizontal yang sama atau mendekati sama sehingga mempermudah proses pencarian disparity.

### 3. Disparity Map

Disparity map dibentuk menggunakan metode Stereo Semi-Global Block Matching (StereoSGBM) untuk menghitung perbedaan posisi piksel antara citra kamera kiri dan kanan.

### 4. Depth Estimation

Informasi disparity dikonversi menjadi koordinat tiga dimensi menggunakan matriks Q dan fungsi `cv2.reprojectImageTo3D()`. Median kedalaman digunakan untuk mengurangi pengaruh noise dan meningkatkan kestabilan pengukuran.

### 5. Human Detection

Deteksi manusia memanfaatkan Haar Cascade, Histogram of Oriented Gradients (HOG), dan informasi kedalaman untuk menentukan area tubuh yang digunakan dalam pengukuran tinggi badan.

### 6. Region of Interest dan Object Tracking

Objek ditentukan melalui pemilihan Region of Interest (ROI) secara manual pada awal program. Selanjutnya, MIL Tracker digunakan untuk mengikuti pergerakan objek secara otomatis pada setiap frame.

### 7. Dimension Measurement

Pengukuran tinggi badan, panjang, dan lebar objek dilakukan berdasarkan informasi geometris citra dan kedalaman hasil rekonstruksi stereo. Hasil pengukuran ditampilkan dalam satuan sentimeter.

### 8. Video Recording

Hasil pengolahan dapat disimpan dalam format MP4 menggunakan `cv2.VideoWriter()`, yang mencakup visualisasi pengukuran, disparity map, dan stereo rectification.

### 9. Evaluation

Evaluasi dilakukan dengan membandingkan hasil pengukuran program dengan ukuran aktual manusia dan objek. Program menghitung selisih pengukuran, persentase error, rata-rata error relatif, dan standar deviasi apabila tersedia beberapa sampel. Hasil evaluasi ditampilkan pada terminal dan disimpan dalam format CSV.

## Struktur dan Fungsi Dari Kode

| File | Fungsi |
|---|---|
| `capture_calibration.py` | Mengambil citra chessboard dari kedua kamera. |
| `calibrate.py` | Melakukan kalibrasi kamera dan stereo calibration. |
| `capture_video.py` | Merekam video stereo sebagai data pengukuran. |
| `measure_v5_live.py` | Menjalankan deteksi, tracking, dan pengukuran secara real-time. |
| `evaluate.py` | Menghitung kesalahan hasil pengukuran terhadap ukuran aktual. |
| `stereo_params.npz` | Menyimpan parameter hasil kalibrasi. |
| `haarcascade_frontalface_default.xml` | Classifier untuk membantu proses deteksi wajah. |
| `calibration/` | Folder penyimpanan citra kalibrasi. |
| `videos/` | Folder penyimpanan video stereo dan hasil pengolahan. |

## Pekerjaan yang Dilakukan

- Pengambilan dataset citra chessboard secara mandiri.
- Kalibrasi kamera kiri dan kanan.
- Stereo calibration dan stereo rectification.
- Pengambilan video stereo sebagai data pengukuran.
- Pembentukan disparity map.
- Estimasi kedalaman dan rekonstruksi 3D.
- Optimasi pengukuran menggunakan ROI dan median kedalaman.
- Implementasi deteksi manusia secara otomatis.
- Implementasi object tracking menggunakan MIL Tracker.
- Pengembangan sistem pengukuran secara real-time.
- Implementasi penyimpanan video hasil pengolahan.
- Perhitungan dan evaluasi error pengukuran.

## Keterbatasan

Hasil pengukuran dipengaruhi oleh pencahayaan, kualitas kalibrasi, posisi objek, dan kestabilan tracking. Pemilihan ROI objek masih dilakukan secara manual pada awal program, dan pengukuran ketebalan objek belum bisa.


https://github.com/user-attachments/assets/f2d69b23-b341-4860-b103-8c9c46a62fdf

