# 🫁 TBC Detect Pro - AI-Powered Tuberculosis Screening System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-orange)
![Flask](https://img.shields.io/badge/Framework-Flask-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

> *"Program ini kami dedikasikan untuk mendukung Indonesia Bebas TBC melalui inovasi teknologi yang bermanfaat bagi masyarakat."*

---

## 📑 Daftar Isi
1. [Tentang Proyek](#-tentang-proyek)
2. [Fitur Unggulan](#-fitur-unggulan)
3. [Arsitektur & Teknologi](#-arsitektur--teknologi)
4. [Alur Pengolahan Data (Preprocessing)](#-alur-pengolahan-data)
5. [Instalasi & Menjalankan](#-instalasi--menjalankan)
6. [Tim Pengembang](#-tim-pengembang)

---

## 📖 Tentang Proyek
**TBC Detect Pro** adalah sistem pakar berbasis web yang memanfaatkan kecerdasan buatan (*Deep Learning*) untuk mendeteksi indikasi Tuberkulosis dari citra X-Ray dada.

Sistem ini dirancang untuk membantu tenaga medis melakukan skrining awal dengan cepat, akurat, dan dilengkapi visualisasi area infeksi menggunakan metode **Grad-CAM (Explainable AI)**.

---

## ✨ Fitur Unggulan

### 🤖 AI Diagnosis & Heatmap
* Menggunakan model **MobileNetV2** untuk klasifikasi (Normal vs TBC).
* **Grad-CAM Visualization:** Menampilkan area paru-paru yang dicurigai terinfeksi dengan peta panas (heatmap).

### 🛡️ Smart Image Filter (Anti-Spam)
* Sistem otomatis menolak gambar yang bukan X-Ray (seperti foto selfie atau pemandangan).
* Menggunakan algoritma **HSV Saturation Check** & **Brightness Threshold** untuk memastikan validitas citra medis.

### ⚡ UX Modern
* **Loading Animation:** Indikator visual saat AI sedang memproses data.
* **Dashboard Responsif:** Tampilan rapi di Desktop maupun Mobile.

### 📂 Manajemen Data Lengkap
* **PDF Reporting:** Cetak hasil diagnosis medis resmi secara otomatis.
* **Riwayat & Pencarian:** Simpan data pasien dan fitur *Search* untuk mencari riwayat pasien dengan cepat.
* **Keamanan:** Password pengguna dienkripsi (Hashed SHA-256).

---

## 🛠 Arsitektur & Teknologi

Aplikasi ini dibangun menggunakan ekosistem Python:

* **Backend:** Flask (Python Microframework).
* **AI Core:** TensorFlow & Keras (MobileNetV2).
* **Image Processing:**
    * **NumPy:** Komputasi matriks gambar.
    * **Pillow (PIL):** Validasi warna dan manipulasi citra.
    * **Matplotlib:** Generasi heatmap visual.
* **Database:** SQLAlchemy (SQLite) untuk penyimpanan data user & riwayat.
* **Security:** Werkzeug Security (Password Hashing).

---

## 🔄 Alur Pengolahan Data

Sebelum diagnosis keluar, gambar melewati tahapan berikut:

1.  **Input:** User mengupload file (`.jpg`, `.png`).
2.  **Validasi:**
    * Cek Saturasi Warna (HSV). Jika gambar terlalu berwarna (>25), otomatis **DITOLAK**.
    * Cek Kecerahan. Jika terlalu gelap/terang, otomatis **DITOLAK**.
3.  **Preprocessing:**
    * Resize ke **224x224 pixel**.
    * Normalisasi pixel (Rescaling 1./255).
4.  **Inference (AI):** Model MobileNetV2 memprediksi probabilitas TBC.
5.  **Post-Processing:**
    * Generate Heatmap Grad-CAM.
    * Simpan hasil ke Database.
    * Generate laporan PDF.

---

## 🚀 Instalasi & Menjalankan

Ikuti langkah ini untuk menjalankan proyek di komputer lokal (Localhost).

### 1. Clone Repository
```bash
git clone [https://github.com/yesaprayugo/TBC-DetectAI-Kelompok-1.git](https://github.com/yesaprayugo/TBC-DetectAI-Kelompok-1.git)
cd TBC-DetectAI-Kelompok-1
