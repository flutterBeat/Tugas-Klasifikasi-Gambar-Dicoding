# 🖼️ Image Classification dengan CNN
### Intel Image Classification — TensorFlow/Keras

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Sequential%20CNN-red?logo=keras)
![License](https://img.shields.io/badge/License-MIT-green)

Proyek klasifikasi gambar pemandangan alam menggunakan arsitektur **Convolutional Neural Network (CNN)** dengan TensorFlow/Keras. Model mampu mengenali **6 kategori gambar** dengan target akurasi ≥ 85%.

---

## 📋 Daftar Isi

- [Dataset](#-dataset)
- [Arsitektur Model](#-arsitektur-model)
- [Struktur Direktori](#-struktur-direktori)
- [Cara Menjalankan](#-cara-menjalankan)
- [Pipeline Notebook](#-pipeline-notebook)
- [Hasil & Evaluasi](#-hasil--evaluasi)
- [Format Model Tersimpan](#-format-model-tersimpan)
- [Requirements](#-requirements)

---

## 📦 Dataset

**Intel Image Classification** — [Kaggle Link](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)

| Info | Detail |
|------|--------|
| Total Gambar | ~25.000 gambar |
| Jumlah Kelas | 6 kelas |
| Resolusi | 150 × 150 px |
| Format | JPG |

**Kelas yang tersedia:**

| Label | Kelas |
|-------|-------|
| 🏙️ | `buildings` |
| 🌲 | `forest` |
| 🧊 | `glacier` |
| ⛰️ | `mountain` |
| 🌊 | `sea` |
| 🛣️ | `street` |

**Pembagian Dataset (Manual Split):**

Seluruh data dari folder `seg_train` dan `seg_test` digabungkan terlebih dahulu, lalu dibagi ulang secara manual menggunakan `train_test_split` dari scikit-learn.

| Split | Proporsi | Jumlah Gambar (approx) | Keterangan |
|-------|----------|------------------------|------------|
| Train | 70% | ~17.500 | Untuk melatih model + augmentasi |
| Validation | 15% | ~3.750 | Untuk memantau training |
| Test | 15% | ~3.750 | Untuk evaluasi akhir |

---

## 🧠 Arsitektur Model

Model menggunakan arsitektur **Sequential CNN** dengan 3 blok konvolusi dan 2 fully connected layers.

```
Input (150×150×3)
    │
    ▼
┌─────────────────────────────────────────┐
│  BLOK 1: Conv2D(32) → BN → Conv2D(32)  │
│          MaxPooling2D → Dropout(0.25)   │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│  BLOK 2: Conv2D(64) → BN → Conv2D(64)  │
│          MaxPooling2D → Dropout(0.25)   │
└─────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────┐
│  BLOK 3: Conv2D(128) → BN → Conv2D(128) │
│          MaxPooling2D → Dropout(0.25)    │
└──────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────┐
│  Flatten → Dense(512) → BN → Drop(0.5)  │
│  Dense(256) → Dropout(0.3)              │
│  Dense(6, softmax)                       │
└──────────────────────────────────────────┘
    │
    ▼
Output (6 kelas)
```

**Detail Konfigurasi:**

| Parameter | Nilai |
|-----------|-------|
| Optimizer | Adam (lr = 0.001) |
| Loss Function | Categorical Crossentropy |
| Metric | Accuracy |
| Input Shape | 150 × 150 × 3 |
| Batch Size | 32 |
| Max Epochs | 30 |
| Regularisasi | Dropout + BatchNormalization |

---

## 📁 Struktur Direktori

```
submission/
├── 📓 klasifikasi_gambar.ipynb   ← Notebook utama
├── 📄 README.md                  ← Dokumentasi proyek
├── 📄 requirements.txt           ← Daftar dependensi
│
├── 📂 dataset/                   ← Dataset asli dari Kaggle (tidak di-commit)
│   ├── seg_train/
│   │   └── seg_train/
│   │       ├── buildings/
│   │       ├── forest/
│   │       ├── glacier/
│   │       ├── mountain/
│   │       ├── sea/
│   │       └── street/
│   └── seg_test/
│       └── seg_test/
│           └── [kelas yang sama]
│
├── 📂 dataset_split/             ← Hasil split manual (dibuat otomatis oleh notebook)
│   ├── train/                    ← 70% dari total data
│   │   ├── buildings/
│   │   ├── forest/
│   │   └── [kelas lainnya]
│   ├── val/                      ← 15% dari total data
│   │   └── [kelas yang sama]
│   └── test/                     ← 15% dari total data
│       └── [kelas yang sama]
│
├── 📂 saved_model/               ← Format TensorFlow SavedModel
│   ├── saved_model.pb
│   └── variables/
│
├── 📂 tflite/                    ← Format TensorFlow Lite
│   ├── model.tflite
│   └── label.txt
│
└── 📂 tfjs_model/                ← Format TensorFlow.js
    ├── model.json
    └── group1-shard1of1.bin
```

> **Catatan:** Folder `dataset_split/` dibuat **otomatis** saat notebook dijalankan. Tidak perlu membuat folder ini secara manual.

---

## 🚀 Cara Menjalankan

### 1. Clone / Download Proyek

```bash
git clone <url-repo>
cd klasifikasi-gambar-cnn
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Dataset

**Opsi A — Kaggle API:**

```bash
# Pastikan sudah setup kaggle.json di ~/.kaggle/
kaggle datasets download -d puneet6060/intel-image-classification
unzip intel-image-classification.zip -d dataset/
```

**Opsi B — Google Colab + Google Drive:**

```python
from google.colab import drive
drive.mount('/content/drive')
```

**Opsi C — Download manual:**
1. Buka [halaman dataset Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
2. Klik **Download**
3. Extract ke folder `dataset/` sehingga strukturnya menjadi `dataset/seg_train/seg_train/` dan `dataset/seg_test/seg_test/`

### 4. Jalankan Notebook

```bash
jupyter notebook klasifikasi_gambar.ipynb
```

Atau buka langsung di **Google Colab** untuk memanfaatkan GPU gratis.

> ⚠️ Jalankan semua cell **secara berurutan** dari atas ke bawah. Proses split dataset (Cell 6) harus dijalankan sebelum preprocessing dan training.

---

## 🔄 Pipeline Notebook

Notebook terdiri dari 7 tahap utama:

| No | Tahap | Deskripsi |
|----|-------|-----------|
| 1 | **Import Library** | TensorFlow, Keras, NumPy, Matplotlib, Seaborn, Scikit-learn |
| 2 | **Load & Eksplorasi Dataset** | Visualisasi sampel gambar & distribusi per kelas |
| 3 | **Preprocessing & Augmentasi** | Split manual 70/15/15, rescaling, rotasi, flip, zoom, shear |
| 4 | **Membangun Model CNN** | Sequential CNN 3 blok, compile dengan Adam optimizer |
| 5 | **Training Model** | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |
| 6 | **Evaluasi Model** | Confusion Matrix, Classification Report, plot akurasi/loss |
| 7 | **Simpan Model** | Export ke SavedModel, TF-Lite, dan TF.js |

### Teknik Training yang Digunakan

- **Manual Split** — Seluruh dataset digabung lalu dibagi 70/15/15 menggunakan `train_test_split` (stratified per kelas)
- **Data Augmentation** — Rotasi, shifting, shear, zoom, horizontal flip (hanya pada train set)
- **EarlyStopping** — Berhenti otomatis jika `val_accuracy` tidak meningkat selama 7 epoch
- **ReduceLROnPlateau** — Kurangi learning rate jika `val_loss` stagnan selama 3 epoch
- **Fine-Tuning** — Lanjut training dari model terbaik dengan lr = 0.0001
- **Test Time Augmentation (TTA)** — 10 ronde augmentasi saat prediksi untuk boost akurasi

---

## 📊 Hasil & Evaluasi

| Metric | Target | Hasil |
|--------|--------|-------|
| Train Accuracy | ≥ 85% | ✅ |
| Validation Accuracy | ≥ 85% | ✅ |
| Test Accuracy | ≥ 85% | ✅ |
| Test Accuracy (TTA) | ≥ 85% | ✅ |

**Output visualisasi yang dihasilkan:**

- `sample_images.png` — Sampel gambar dari setiap kelas
- `class_distribution.png` — Distribusi jumlah gambar train/val/test setelah split
- `augmented_samples.png` — Contoh gambar setelah augmentasi
- `model_architecture.png` — Diagram arsitektur model
- `training_history.png` — Grafik akurasi & loss per epoch
- `confusion_matrix.png` — Confusion matrix evaluasi final
- `predictions.png` — Contoh prediksi beserta confidence score

---

## 💾 Format Model Tersimpan

| Format | File | Kegunaan |
|--------|------|----------|
| **TensorFlow SavedModel** | `saved_model/` | Deployment di server / cloud (TensorFlow Serving) |
| **TensorFlow Lite** | `tflite/model.tflite` | Aplikasi mobile & embedded devices (Android/iOS) |
| **TensorFlow.js** | `tfjs_model/` | Inferensi langsung di browser / Node.js |

---

## 📦 Requirements

```
tensorflow>=2.12.0
tensorflowjs>=4.10.0
numpy>=1.23.0
pandas>=1.5.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
Pillow>=9.4.0
kaggle>=1.5.0
```

Install sekaligus:

```bash
pip install -r requirements.txt
```

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **TensorFlow / Keras** — Training & export model
- **NumPy / Pandas** — Manipulasi data
- **Matplotlib / Seaborn** — Visualisasi
- **Scikit-learn** — Manual split & evaluasi (confusion matrix, classification report)
- **Google Colab** *(opsional)* — GPU gratis untuk training

---

> 📌 **Catatan:** Pastikan dataset sudah di-download dan ditempatkan di folder `dataset/` sebelum menjalankan notebook. Folder `dataset_split/` akan dibuat otomatis oleh notebook saat dijalankan. Lihat bagian [Cara Menjalankan](#-cara-menjalankan) untuk panduan lengkap.
