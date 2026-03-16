# 🦷 DentalClear AI — Dental X-Ray Denoising

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00?style=for-the-badge&logo=tensorflow" />
  <img src="https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=for-the-badge&logo=streamlit" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

> A **Convolutional Autoencoder** trained to remove Gaussian noise from dental radiographs — deployed as a fully interactive **Streamlit** web app.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔬 **Interactive Denoiser** | Upload any X-ray image, add synthetic noise, compare methods side-by-side |
| 📊 **Method Benchmark** | Automated PSNR/SSIM sweep across 6 noise intensities |
| 🧠 **Architecture Explorer** | Full layer breakdown of both autoencoder variants |
| 📐 **Quality Metrics** | MSE, RMSE, PSNR, SSIM computed live |
| 🕸️ **Radar Chart** | Multi-metric polar chart for at-a-glance method ranking |
| 📊 **Pixel Histogram** | Intensity distribution: original vs noisy vs denoised |
| ⬇️ **Download Results** | Save all denoised images as PNG |
| 🎛️ **Adjustable Params** | Tune noise level/type and filter hyper-parameters in real time |

---

## 🧠 Model Architecture

Two convolutional autoencoder variants are implemented:

### Model 1 — Deep (64 filters)
```
Input (64×64×1)
  → Conv2D(64, 3×3, relu) → MaxPool(2×2)
  → Conv2D(64, 3×3, relu) → MaxPool(2×2)       ← Encoder
  → Conv2D(64, 3×3, relu) → UpSample(2×2)
  → Conv2D(64, 3×3, relu) → UpSample(2×2)       ← Decoder
  → Conv2D(1,  3×3, sigmoid)                     ← Output
```
**Training:** Adam · MSE loss · 300 epochs · batch=4

### Model 2 — Efficient (32→64 filters)
```
Input (64×64×1)
  → Conv2D(32, 3×3, relu) → MaxPool(2×2)
  → Conv2D(64, 3×3, relu) → MaxPool(2×2)       ← Encoder
  → Conv2D(64, 3×3, relu) → UpSample(2×2)
  → Conv2D(32, 3×3, relu) → UpSample(2×2)       ← Decoder
  → Conv2D(1,  3×3, sigmoid)                     ← Output
```
**Training:** Adam · MSE loss · 150 epochs · batch=16 · shuffle=True

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/HafsaIbrahim5/dental-xray-denoising.git
cd dental-xray-denoising

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501` 🎉

---

## 📁 Project Structure

```
dental-xray-denoising/
│
├── app.py               # Streamlit web application
├── requirements.txt     # Python dependencies
├── README.md            # This file
│
├── Dataset/             # (not included) dental X-ray images
│   └── *.jpg / *.png
│
└── notebooks/
    └── Dentists_denoising.ipynb   # Original training notebook
```

---

## 📊 Evaluation Metrics

| Metric | Description | Goal |
|---|---|---|
| **MSE** | Mean Squared Error | ↓ Lower = better |
| **RMSE** | Root Mean Squared Error | ↓ Lower = better |
| **PSNR** | Peak Signal-to-Noise Ratio (dB) | ↑ Higher = better (>25 dB is good) |
| **SSIM** | Structural Similarity Index | ↑ Higher = better (max 1.0) |

---

## 🛠️ Tech Stack

- **TensorFlow / Keras** — Autoencoder model
- **OpenCV** — Classical denoising (Gaussian, Median, Bilateral, NL-Means)
- **scikit-image** — PSNR & SSIM metrics
- **Streamlit** — Web interface
- **Plotly** — Interactive charts
- **NumPy / Matplotlib** — Numerical ops & visualisation

---

## 👩‍💻 Author

**Hafsa Ibrahim** — AI & Medical Imaging Engineer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat&logo=linkedin)](https://www.linkedin.com/in/hafsa-ibrahim-ai-mi/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat&logo=github)](https://github.com/HafsaIbrahim5)

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.
