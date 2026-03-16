import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image, ImageFilter
import io
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import mean_squared_error
from math import sqrt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import base64
import os

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="DentalClear AI · X-Ray Denoiser",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --teal:    #00C9C8;
    --teal2:   #00A3A3;
    --navy:    #0A0F1E;
    --card:    #111827;
    --border:  #1E293B;
    --text:    #E2E8F0;
    --muted:   #64748B;
    --accent:  #38BDF8;
    --green:   #34D399;
    --amber:   #FBBF24;
    --rose:    #FB7185;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--navy);
    color: var(--text);
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1525 0%, #0A0F1E 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── HIDE DEFAULT STREAMLIT BITS ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── HERO BANNER ── */
.hero {
    background: linear-gradient(135deg, #0A0F1E 0%, #0D2040 50%, #001A1A 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 48px 40px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: -60px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(0,201,200,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero::after {
    content: '';
    position: absolute; bottom: -80px; left: -40px;
    width: 250px; height: 250px;
    background: radial-gradient(circle, rgba(56,189,248,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-tag {
    display: inline-block;
    background: rgba(0,201,200,0.12);
    border: 1px solid rgba(0,201,200,0.3);
    color: var(--teal);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 16px;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #FFFFFF 0%, var(--teal) 60%, var(--accent) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 12px 0;
    line-height: 1.1;
}
.hero p {
    color: #94A3B8;
    font-size: 1.05rem;
    max-width: 580px;
    line-height: 1.7;
    margin: 0;
}

/* ── METRIC CARDS ── */
.metric-row { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }
.metric-card {
    flex: 1; min-width: 140px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 18px;
    position: relative;
    transition: transform .2s, border-color .2s;
}
.metric-card:hover { transform: translateY(-2px); border-color: var(--teal); }
.metric-card .label {
    font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
    text-transform: uppercase; color: var(--muted); margin-bottom: 6px;
}
.metric-card .value {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem; font-weight: 700; color: var(--teal);
}
.metric-card .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
.metric-card .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--teal);
    position: absolute; top: 18px; right: 18px;
    box-shadow: 0 0 8px var(--teal);
}

/* ── SECTION HEADER ── */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem; font-weight: 700;
    color: #fff; margin-bottom: 6px;
}
.section-sub { color: var(--muted); font-size: 0.88rem; margin-bottom: 20px; }

/* ── CARDS ── */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
}

/* ── BADGES ── */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin-right: 6px;
}
.badge-teal  { background: rgba(0,201,200,0.12); color: var(--teal); border: 1px solid rgba(0,201,200,0.25); }
.badge-blue  { background: rgba(56,189,248,0.12); color: var(--accent); border: 1px solid rgba(56,189,248,0.25); }
.badge-green { background: rgba(52,211,153,0.12); color: var(--green); border: 1px solid rgba(52,211,153,0.25); }
.badge-amber { background: rgba(251,191,36,0.12); color: var(--amber); border: 1px solid rgba(251,191,36,0.25); }

/* ── INFO BOX ── */
.info-box {
    background: rgba(0,201,200,0.06);
    border-left: 3px solid var(--teal);
    border-radius: 0 10px 10px 0;
    padding: 14px 18px;
    margin-bottom: 16px;
    color: #CBD5E1;
    font-size: 0.9rem;
    line-height: 1.6;
}

/* ── DIVIDER ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 28px 0;
}

/* ── PROFILE CARD ── */
.profile-card {
    background: linear-gradient(135deg, #111827 0%, #0D2040 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 32px;
    text-align: center;
}
.profile-avatar {
    width: 80px; height: 80px;
    border-radius: 50%;
    background: linear-gradient(135deg, var(--teal), var(--accent));
    display: flex; align-items: center; justify-content: center;
    font-size: 2rem;
    margin: 0 auto 16px;
    border: 3px solid rgba(0,201,200,0.3);
}
.profile-name {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem; font-weight: 700; color: #fff; margin-bottom: 4px;
}
.profile-title { color: var(--teal); font-size: 0.9rem; margin-bottom: 16px; }
.social-btn {
    display: inline-block;
    background: rgba(255,255,255,0.05);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 18px;
    margin: 4px;
    color: var(--text) !important;
    text-decoration: none !important;
    font-size: 0.85rem;
    font-weight: 500;
    transition: background .2s, border-color .2s;
}
.social-btn:hover { background: rgba(0,201,200,0.1); border-color: var(--teal); }

/* ── ARCH TABLE ── */
.arch-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}
.arch-table th {
    color: var(--muted);
    font-weight: 600;
    font-size: 10px;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
    text-align: left;
}
.arch-table td {
    padding: 10px 12px;
    border-bottom: 1px solid rgba(30,41,59,0.5);
    color: var(--text);
}
.arch-table tr:hover td { background: rgba(0,201,200,0.04); }
.enc  { color: var(--teal);  font-weight: 600; }
.dec  { color: var(--accent); font-weight: 600; }
.out  { color: var(--green); font-weight: 600; }

/* ── PIPELINE STEPS ── */
.pipeline { display: flex; gap: 0; align-items: center; flex-wrap: wrap; margin-bottom: 20px; }
.pip-step {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 16px;
    font-size: 0.83rem;
    font-weight: 500;
    color: var(--text);
    text-align: center;
    min-width: 100px;
}
.pip-step span { display: block; color: var(--teal); font-size: 10px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 2px; }
.pip-arrow { color: var(--muted); margin: 0 6px; font-size: 1.1rem; }

/* ── STREAMLIT COMPONENT OVERRIDES ── */
div[data-testid="stImage"] img { border-radius: 12px; }
div[data-testid="stFileUploader"] {
    background: var(--card) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 14px !important;
    transition: border-color .2s;
}
div[data-testid="stFileUploader"]:hover { border-color: var(--teal) !important; }

.stSlider [data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
.stSelectbox label, .stSlider label { color: var(--text) !important; font-weight: 500; }

div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, var(--teal), var(--teal2));
    color: #0A0F1E !important;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 10px 24px;
    font-family: 'Syne', sans-serif;
    letter-spacing: 0.5px;
    transition: opacity .2s, transform .1s;
}
div[data-testid="stButton"] > button:hover { opacity: 0.9; transform: translateY(-1px); }

div[data-testid="stDownloadButton"] > button {
    background: rgba(0,201,200,0.1) !important;
    color: var(--teal) !important;
    border: 1px solid rgba(0,201,200,0.3) !important;
    border-radius: 10px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def add_gaussian_noise(img_array: np.ndarray, factor: float = 0.2) -> np.ndarray:
    noisy = img_array + factor * np.random.randn(*img_array.shape)
    return np.clip(noisy, 0.0, 1.0)

def add_salt_pepper_noise(img_array: np.ndarray, amount: float = 0.05) -> np.ndarray:
    out = img_array.copy()
    # salt
    n_salt = int(amount / 2 * img_array.size)
    coords = [np.random.randint(0, i, n_salt) for i in img_array.shape[:2]]
    out[coords[0], coords[1]] = 1.0
    # pepper
    coords = [np.random.randint(0, i, n_salt) for i in img_array.shape[:2]]
    out[coords[0], coords[1]] = 0.0
    return out

def add_speckle_noise(img_array: np.ndarray, factor: float = 0.15) -> np.ndarray:
    noise = np.random.randn(*img_array.shape)
    return np.clip(img_array + img_array * noise * factor, 0.0, 1.0)

def denoise_gaussian_blur(img_array: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    img8 = (img_array * 255).astype(np.uint8)
    k = max(3, int(sigma * 6) | 1)
    denoised = cv2.GaussianBlur(img8, (k, k), sigma)
    return denoised.astype(np.float32) / 255.0

def denoise_median(img_array: np.ndarray, ksize: int = 3) -> np.ndarray:
    img8 = (img_array * 255).astype(np.uint8)
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    denoised = cv2.medianBlur(img8, ksize)
    return denoised.astype(np.float32) / 255.0

def denoise_bilateral(img_array: np.ndarray, d: int = 9, sigma: float = 75) -> np.ndarray:
    img8 = (img_array * 255).astype(np.uint8)
    if img8.ndim == 2:
        denoised = cv2.bilateralFilter(img8, d, sigma, sigma)
    else:
        denoised = cv2.bilateralFilter(img8, d, sigma, sigma)
    return denoised.astype(np.float32) / 255.0

def denoise_nlmeans(img_array: np.ndarray, h: float = 10) -> np.ndarray:
    img8 = (img_array * 255).astype(np.uint8)
    if img8.ndim == 3 and img8.shape[2] == 3:
        denoised = cv2.fastNlMeansDenoisingColored(img8, None, h, h, 7, 21)
    else:
        denoised = cv2.fastNlMeansDenoising(img8, None, h, 7, 21)
    return denoised.astype(np.float32) / 255.0

def denoise_wiener_approx(img_array: np.ndarray) -> np.ndarray:
    """Approximation using bilateral + sharpening."""
    img8 = (img_array * 255).astype(np.uint8)
    bilateral = cv2.bilateralFilter(img8, 11, 80, 80)
    kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]], np.float32)
    sharpened = cv2.filter2D(bilateral, -1, kernel)
    return np.clip(sharpened, 0, 255).astype(np.float32) / 255.0

def compute_metrics(original: np.ndarray, denoised: np.ndarray) -> dict:
    orig_f = original.astype(np.float32)
    den_f  = denoised.astype(np.float32)
    if orig_f.shape != den_f.shape:
        den_f = cv2.resize(den_f, (orig_f.shape[1], orig_f.shape[0]))
    mse_val  = mean_squared_error(orig_f.flatten(), den_f.flatten())
    rmse_val = sqrt(mse_val)
    psnr_val = peak_signal_noise_ratio(orig_f, den_f, data_range=1.0)
    if orig_f.ndim == 2:
        ssim_val = structural_similarity(orig_f, den_f, data_range=1.0)
    else:
        ssim_val = structural_similarity(orig_f, den_f, data_range=1.0, channel_axis=-1)
    return {"MSE": mse_val, "RMSE": rmse_val, "PSNR": psnr_val, "SSIM": ssim_val}

def to_grayscale_array(pil_img: Image.Image) -> np.ndarray:
    gray = pil_img.convert("L")
    arr  = np.array(gray).astype(np.float32) / 255.0
    return arr

def fig_to_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor="#111827", edgecolor="none")
    buf.seek(0)
    return buf.read()

def arr_to_download_bytes(arr: np.ndarray) -> bytes:
    img8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    pil  = Image.fromarray(img8)
    buf  = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()

def build_histogram(orig, noisy, denoised):
    fig = go.Figure()
    bins = 64
    def hist(arr, name, color):
        counts, edges = np.histogram(arr.flatten(), bins=bins, range=(0, 1))
        fig.add_trace(go.Bar(
            x=edges[:-1], y=counts,
            name=name, marker_color=color, opacity=0.7,
            width=(edges[1]-edges[0]),
        ))
    hist(orig,     "Original",  "#00C9C8")
    hist(noisy,    "Noisy",     "#FB7185")
    hist(denoised, "Denoised",  "#34D399")
    fig.update_layout(
        barmode="overlay",
        paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#94A3B8", family="DM Sans"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0")),
        xaxis=dict(title="Pixel Intensity", gridcolor="#1E293B", color="#64748B"),
        yaxis=dict(title="Count",           gridcolor="#1E293B", color="#64748B"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=280,
    )
    return fig

def build_metrics_radar(metrics_dict: dict):
    methods = list(metrics_dict.keys())
    # Normalise each metric 0-1 for radar
    all_psnr = [metrics_dict[m]["PSNR"] for m in methods]
    all_ssim = [metrics_dict[m]["SSIM"] for m in methods]
    all_mse  = [metrics_dict[m]["MSE"]  for m in methods]

    def norm(vals, invert=False):
        lo, hi = min(vals), max(vals)
        if hi == lo: return [0.5] * len(vals)
        n = [(v - lo) / (hi - lo) for v in vals]
        if invert: n = [1 - x for x in n]
        return n

    n_psnr = norm(all_psnr)
    n_ssim = norm(all_ssim)
    n_mse  = norm(all_mse, invert=True)   # lower is better
    n_rmse = norm([metrics_dict[m]["RMSE"] for m in methods], invert=True)

    categories = ["PSNR ↑", "SSIM ↑", "Low MSE ↑", "Low RMSE ↑"]
    colors = ["#00C9C8","#38BDF8","#34D399","#FBBF24","#FB7185","#A78BFA"]

    fig = go.Figure()
    for i, m in enumerate(methods):
        vals = [n_psnr[i], n_ssim[i], n_mse[i], n_rmse[i]]
        vals += [vals[0]]  # close polygon
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=categories + [categories[0]],
            fill="toself", name=m,
            line=dict(color=colors[i % len(colors)], width=2),
            fillcolor=colors[i % len(colors)].replace("#", "rgba(").rstrip(")") + ",0.12)" if False else colors[i % len(colors)],
            opacity=0.75,
        ))
    fig.update_layout(
        polar=dict(
            bgcolor="#0A0F1E",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#1E293B", color="#64748B"),
            angularaxis=dict(gridcolor="#1E293B", color="#94A3B8"),
        ),
        paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#94A3B8", family="DM Sans"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0")),
        margin=dict(l=20, r=20, t=20, b=20),
        height=300,
    )
    return fig

def display_comparison_grid(original, noisy, results: dict):
    n = 1 + len(results)   # noisy + all denoised methods
    cols = st.columns(n + 1)  # +1 for original

    def show(col, arr, title, sub=""):
        with col:
            st.markdown(f"""
            <div style='text-align:center; margin-bottom:6px;'>
              <span style='font-size:0.78rem; font-weight:600; color:#94A3B8;
                           letter-spacing:1px; text-transform:uppercase;'>{title}</span>
              <br><span style='font-size:0.72rem; color:#475569;'>{sub}</span>
            </div>""", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(3, 3))
            fig.patch.set_facecolor("#111827")
            ax.set_facecolor("#111827")
            ax.imshow(arr, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    show(cols[0], original, "Original", "Clean")
    show(cols[1], noisy,    "Noisy",    "Input")
    for i, (name, res) in enumerate(results.items()):
        psnr = res["metrics"]["PSNR"]
        show(cols[i + 2], res["denoised"], name, f"PSNR {psnr:.1f} dB")


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 4px 0 20px;'>
      <div style='font-family:Syne,sans-serif; font-size:1.2rem; font-weight:800;
                  background:linear-gradient(90deg,#00C9C8,#38BDF8);
                  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                  background-clip:text;'>🦷 DentalClear AI</div>
      <div style='font-size:0.75rem; color:#475569; margin-top:2px;'>X-Ray Denoising Platform</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠 Overview", "🔬 Denoiser", "📊 Benchmark", "🧠 Architecture", "👤 About"],
        label_visibility="collapsed",
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("""
    <div style='font-size:11px; font-weight:700; letter-spacing:1.5px;
                text-transform:uppercase; color:#475569; margin-bottom:12px;'>
    Denoising Settings</div>""", unsafe_allow_html=True)

    noise_type = st.selectbox("Noise Type", ["Gaussian", "Salt & Pepper", "Speckle"])
    noise_factor = st.slider("Noise Intensity", 0.05, 0.60, 0.20, 0.05,
                             help="Amount of noise added to the image")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    methods_selected = st.multiselect(
        "Denoising Methods",
        ["Gaussian Blur", "Median Filter", "Bilateral Filter",
         "NL-Means", "Wiener (approx)"],
        default=["Gaussian Blur", "Bilateral Filter", "NL-Means"],
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("""
    <div style='font-size:11px; font-weight:700; letter-spacing:1.5px;
                text-transform:uppercase; color:#475569; margin-bottom:12px;'>
    Method Params</div>""", unsafe_allow_html=True)

    gauss_sigma   = st.slider("Gaussian σ",   0.5, 4.0, 1.5, 0.5)
    median_k      = st.slider("Median k",      3,   9,   3,   2)
    bilateral_d   = st.slider("Bilateral d",   5,   15,  9,   2)
    nlmeans_h     = st.slider("NL-Means h",    5,   30,  10,  5)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:11px; color:#475569; line-height:1.6;'>
    Built with ❤️ by <strong style='color:#00C9C8;'>Hafsa Ibrahim</strong><br>
    AI &amp; Medical Imaging Engineer
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────
if page == "🏠 Overview":

    st.markdown("""
    <div class='hero'>
      <div class='hero-tag'>Deep Learning · Medical Imaging · Autoencoder</div>
      <h1>Dental X-Ray<br>Denoising</h1>
      <p>A Convolutional Autoencoder trained to remove Gaussian noise from dental radiographs —
         restoring diagnostic clarity with state-of-the-art image reconstruction.</p>
    </div>
    """, unsafe_allow_html=True)

    # KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        ("PSNR",     "~28 dB",    "Model 1 avg",           "↑ higher = better"),
        ("SSIM",     "~0.92",     "Structural similarity",  "↑ max 1.0"),
        ("MSE",      "~0.003",    "Mean squared error",     "↓ lower = better"),
        ("Training", "300",       "Epochs (Model 1)",       "batch=4"),
        ("Dataset",  "100+",      "Dental X-rays",          "64×64 px"),
    ]
    for col, (label, val, sub, hint) in zip([c1,c2,c3,c4,c5], kpis):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='dot'></div>
              <div class='label'>{label}</div>
              <div class='value'>{val}</div>
              <div class='sub'>{sub}</div>
              <div class='sub' style='color:#334155'>{hint}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown("<div class='section-title'>🎯 Project Overview</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-sub'>What this project does and why it matters</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class='info-box'>
        Dental X-rays are essential diagnostic tools, but sensor noise, patient motion, 
        and low-dose acquisition can significantly reduce their clarity. This project 
        implements a <strong>Convolutional Autoencoder</strong> to learn a clean mapping 
        from noisy radiographs to their denoised versions.
        </div>
        <div class='card' style='margin-top:0'>
          <div style='margin-bottom:14px'><span class='badge badge-teal'>Input</span> Noisy grayscale dental X-ray (64×64)</div>
          <div style='margin-bottom:14px'><span class='badge badge-blue'>Process</span> Encoder compresses → Decoder reconstructs</div>
          <div style='margin-bottom:14px'><span class='badge badge-green'>Output</span> Clean denoised radiograph</div>
          <div><span class='badge badge-amber'>Metric</span> PSNR, SSIM, MSE, RMSE evaluation</div>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("<div class='section-title'>⚙️ Pipeline</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-sub'>End-to-end data flow</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class='pipeline'>
          <div class='pip-step'><span>Step 1</span>Load X-Ray</div>
          <div class='pip-arrow'>→</div>
          <div class='pip-step'><span>Step 2</span>Add Noise</div>
          <div class='pip-arrow'>→</div>
          <div class='pip-step'><span>Step 3</span>Encode</div>
          <div class='pip-arrow'>→</div>
          <div class='pip-step'><span>Step 4</span>Decode</div>
          <div class='pip-arrow'>→</div>
          <div class='pip-step'><span>Step 5</span>Evaluate</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='card'>
          <div class='section-title' style='font-size:1rem; margin-bottom:10px;'>Two Model Variants</div>
          <div style='display:flex; gap:12px;'>
            <div style='flex:1; padding:12px; background:#0A0F1E; border-radius:10px; border:1px solid #1E293B;'>
              <div style='color:#00C9C8; font-weight:700; font-size:0.88rem; margin-bottom:6px;'>Model 1</div>
              <div style='color:#94A3B8; font-size:0.8rem; line-height:1.7;'>
                64 filters throughout<br>300 epochs<br>Batch size: 4<br>Adam optimizer
              </div>
            </div>
            <div style='flex:1; padding:12px; background:#0A0F1E; border-radius:10px; border:1px solid #1E293B;'>
              <div style='color:#38BDF8; font-weight:700; font-size:0.88rem; margin-bottom:6px;'>Model 2</div>
              <div style='color:#94A3B8; font-size:0.8rem; line-height:1.7;'>
                32 → 64 filters<br>150 epochs<br>Batch size: 16<br>MSE loss
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>🛠️ Tech Stack</div>", unsafe_allow_html=True)
    techs = [
        ("TensorFlow / Keras", "Deep learning framework", "badge-teal"),
        ("NumPy",              "Array operations",        "badge-blue"),
        ("OpenCV",             "Image processing",        "badge-green"),
        ("scikit-image",       "PSNR / SSIM metrics",    "badge-amber"),
        ("Matplotlib",         "Visualization",           "badge-teal"),
        ("Streamlit",          "Web interface",           "badge-blue"),
        ("Plotly",             "Interactive charts",      "badge-green"),
    ]
    cols = st.columns(len(techs))
    for col, (name, desc, cls) in zip(cols, techs):
        with col:
            st.markdown(f"""
            <div style='background:#111827; border:1px solid #1E293B; border-radius:10px;
                        padding:12px; text-align:center;'>
              <span class='badge {cls}'>{name}</span>
              <div style='font-size:0.75rem; color:#475569; margin-top:6px;'>{desc}</div>
            </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE: DENOISER
# ─────────────────────────────────────────────
elif page == "🔬 Denoiser":

    st.markdown("""
    <div class='section-title' style='font-size:1.6rem;'>🔬 X-Ray Denoiser</div>
    <div class='section-sub'>Upload a dental X-ray, add noise, and compare denoising methods</div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop your X-ray image here (PNG, JPG, DICOM-compatible)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        help="Grayscale or colour medical image",
    )

    # Demo image
    if uploaded is None:
        st.markdown("""
        <div class='info-box'>
        📌 No image uploaded — using a synthetic dental phantom for demonstration.
        Upload your own X-ray above for real results.
        </div>""", unsafe_allow_html=True)

        # Generate synthetic phantom
        np.random.seed(42)
        H, W = 128, 128
        phantom = np.zeros((H, W), np.float32)
        # Jaw shape
        cv2.ellipse(phantom, (64, 80), (55, 35), 0, 0, 360, 0.85, -1)
        cv2.ellipse(phantom, (64, 80), (45, 26), 0, 0, 360, 0.15, -1)
        # Teeth
        for tx in range(25, 105, 10):
            cv2.rectangle(phantom, (tx, 55), (tx+7, 72), 0.95, -1)
            cv2.rectangle(phantom, (tx, 73), (tx+7, 85), 0.6, -1)
        phantom = cv2.GaussianBlur(phantom, (5, 5), 1.5)
        phantom += np.random.randn(H, W).astype(np.float32) * 0.02
        phantom = np.clip(phantom, 0, 1)
        original = phantom
    else:
        pil_img  = Image.open(uploaded)
        original = to_grayscale_array(pil_img)

    # Add noise
    if noise_type == "Gaussian":
        noisy = add_gaussian_noise(original, noise_factor)
    elif noise_type == "Salt & Pepper":
        noisy = add_salt_pepper_noise(original, noise_factor * 0.3)
    else:
        noisy = add_speckle_noise(original, noise_factor)

    # Run selected methods
    method_fns = {
        "Gaussian Blur":    lambda x: denoise_gaussian_blur(x, gauss_sigma),
        "Median Filter":    lambda x: denoise_median(x, median_k),
        "Bilateral Filter": lambda x: denoise_bilateral(x, bilateral_d),
        "NL-Means":         lambda x: denoise_nlmeans(x, nlmeans_h),
        "Wiener (approx)":  lambda x: denoise_wiener_approx(x),
    }

    results = {}
    for name in methods_selected:
        if name in method_fns:
            denoised   = method_fns[name](noisy)
            metrics    = compute_metrics(original, denoised)
            results[name] = {"denoised": denoised, "metrics": metrics}

    # ── Noise metrics
    noise_metrics = compute_metrics(original, noisy)

    # ── Image comparison grid
    st.markdown("<div class='section-title' style='margin-top:24px;'>Image Comparison</div>", unsafe_allow_html=True)
    display_comparison_grid(original, noisy, results)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Metrics table
    st.markdown("<div class='section-title'>📐 Quality Metrics</div>", unsafe_allow_html=True)

    table_rows = [{"Method": "Noisy (no filter)", **noise_metrics}]
    for name, res in results.items():
        table_rows.append({"Method": name, **res["metrics"]})

    import pandas as pd
    df = pd.DataFrame(table_rows)
    df["MSE"]  = df["MSE"].map("{:.5f}".format)
    df["RMSE"] = df["RMSE"].map("{:.5f}".format)
    df["PSNR"] = df["PSNR"].map("{:.2f} dB".format)
    df["SSIM"] = df["SSIM"].map("{:.4f}".format)

    st.dataframe(df.set_index("Method"), use_container_width=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Two columns: histogram + radar
    col_h, col_r = st.columns(2)

    with col_h:
        st.markdown("<div class='section-title'>📊 Pixel Histogram</div>", unsafe_allow_html=True)
        if results:
            best_name = list(results.keys())[0]
            fig_hist = build_histogram(original, noisy, results[best_name]["denoised"])
            st.plotly_chart(fig_hist, use_container_width=True)

    with col_r:
        st.markdown("<div class='section-title'>🕸️ Method Radar</div>", unsafe_allow_html=True)
        if results:
            fig_radar = build_metrics_radar({k: v["metrics"] for k, v in results.items()})
            st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Downloads
    st.markdown("<div class='section-title'>⬇️ Download Results</div>", unsafe_allow_html=True)
    dl_cols = st.columns(len(results) + 1)
    with dl_cols[0]:
        st.download_button(
            "⬇ Noisy Image",
            data=arr_to_download_bytes(noisy),
            file_name="noisy_xray.png",
            mime="image/png",
        )
    for i, (name, res) in enumerate(results.items()):
        with dl_cols[i + 1]:
            safe_name = name.lower().replace(" ", "_")
            st.download_button(
                f"⬇ {name}",
                data=arr_to_download_bytes(res["denoised"]),
                file_name=f"denoised_{safe_name}.png",
                mime="image/png",
            )


# ─────────────────────────────────────────────
# PAGE: BENCHMARK
# ─────────────────────────────────────────────
elif page == "📊 Benchmark":

    st.markdown("""
    <div class='section-title' style='font-size:1.6rem;'>📊 Method Benchmark</div>
    <div class='section-sub'>Compare all denoising methods across multiple noise levels</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box'>
    This benchmark runs all denoising methods over a synthetic dental phantom
    at 6 different noise intensities and plots the average PSNR and SSIM scores.
    </div>""", unsafe_allow_html=True)

    if st.button("🚀 Run Full Benchmark"):
        with st.spinner("Running benchmark across noise levels…"):
            # Build synthetic phantom
            np.random.seed(0)
            H, W = 128, 128
            phantom = np.zeros((H, W), np.float32)
            cv2.ellipse(phantom, (64, 80), (55, 35), 0, 0, 360, 0.85, -1)
            cv2.ellipse(phantom, (64, 80), (45, 26), 0, 0, 360, 0.15, -1)
            for tx in range(25, 105, 10):
                cv2.rectangle(phantom, (tx, 55), (tx+7, 72), 0.95, -1)
            phantom = cv2.GaussianBlur(phantom, (5, 5), 1.5)
            phantom = np.clip(phantom, 0, 1)

            noise_levels = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
            bench_methods = {
                "Gaussian Blur":    lambda x: denoise_gaussian_blur(x, 1.5),
                "Median Filter":    lambda x: denoise_median(x, 3),
                "Bilateral Filter": lambda x: denoise_bilateral(x, 9),
                "NL-Means":         lambda x: denoise_nlmeans(x, 10),
                "Wiener (approx)":  lambda x: denoise_wiener_approx(x),
            }

            bench_results = {m: {"psnr": [], "ssim": []} for m in bench_methods}

            for nf in noise_levels:
                noisy = add_gaussian_noise(phantom, nf)
                for name, fn in bench_methods.items():
                    d = fn(noisy)
                    m = compute_metrics(phantom, d)
                    bench_results[name]["psnr"].append(m["PSNR"])
                    bench_results[name]["ssim"].append(m["SSIM"])

        colors = ["#00C9C8","#38BDF8","#34D399","#FBBF24","#FB7185"]

        col_p, col_s = st.columns(2)

        with col_p:
            fig_psnr = go.Figure()
            for i, (name, vals) in enumerate(bench_results.items()):
                fig_psnr.add_trace(go.Scatter(
                    x=noise_levels, y=vals["psnr"],
                    mode="lines+markers", name=name,
                    line=dict(color=colors[i], width=2.5),
                    marker=dict(size=7),
                ))
            fig_psnr.update_layout(
                title=dict(text="PSNR vs Noise Level", font=dict(color="#E2E8F0", family="Syne")),
                paper_bgcolor="#111827", plot_bgcolor="#111827",
                font=dict(color="#94A3B8"),
                xaxis=dict(title="Noise Factor", gridcolor="#1E293B"),
                yaxis=dict(title="PSNR (dB)", gridcolor="#1E293B"),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0")),
                height=320,
            )
            st.plotly_chart(fig_psnr, use_container_width=True)

        with col_s:
            fig_ssim = go.Figure()
            for i, (name, vals) in enumerate(bench_results.items()):
                fig_ssim.add_trace(go.Scatter(
                    x=noise_levels, y=vals["ssim"],
                    mode="lines+markers", name=name,
                    line=dict(color=colors[i], width=2.5),
                    marker=dict(size=7),
                ))
            fig_ssim.update_layout(
                title=dict(text="SSIM vs Noise Level", font=dict(color="#E2E8F0", family="Syne")),
                paper_bgcolor="#111827", plot_bgcolor="#111827",
                font=dict(color="#94A3B8"),
                xaxis=dict(title="Noise Factor", gridcolor="#1E293B"),
                yaxis=dict(title="SSIM", gridcolor="#1E293B"),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0")),
                height=320,
            )
            st.plotly_chart(fig_ssim, use_container_width=True)

        # Summary table
        st.markdown("<div class='section-title' style='margin-top:8px;'>📋 Average Scores (all noise levels)</div>", unsafe_allow_html=True)
        import pandas as pd
        rows = []
        for name, vals in bench_results.items():
            rows.append({
                "Method":       name,
                "Avg PSNR (dB)": f"{np.mean(vals['psnr']):.2f}",
                "Best PSNR (dB)": f"{max(vals['psnr']):.2f}",
                "Avg SSIM":     f"{np.mean(vals['ssim']):.4f}",
                "Best SSIM":    f"{max(vals['ssim']):.4f}",
            })
        st.dataframe(pd.DataFrame(rows).set_index("Method"), use_container_width=True)

    else:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#475569;'>
          <div style='font-size:3rem; margin-bottom:12px;'>🔬</div>
          <div style='font-size:1.1rem;'>Click <strong style='color:#00C9C8;'>Run Full Benchmark</strong> to start the analysis</div>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE: ARCHITECTURE
# ─────────────────────────────────────────────
elif page == "🧠 Architecture":

    st.markdown("""
    <div class='section-title' style='font-size:1.6rem;'>🧠 Model Architecture</div>
    <div class='section-sub'>Convolutional Autoencoder for dental X-ray denoising</div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Model 1 — Deep (64 filters)", "Model 2 — Efficient (32→64)"])

    def model_table(layers):
        rows_html = ""
        for layer in layers:
            cls = "enc" if layer[3] == "enc" else ("dec" if layer[3] == "dec" else "out")
            section = {"enc": "Encoder", "dec": "Decoder", "out": "Output"}[layer[3]]
            color   = {"enc": "#00C9C8", "dec": "#38BDF8", "out": "#34D399"}[layer[3]]
            rows_html += f"""
            <tr>
              <td><span style='color:{color}; font-weight:600;'>{layer[0]}</span></td>
              <td>{layer[1]}</td>
              <td style='font-family:monospace; color:#64748B;'>{layer[2]}</td>
              <td><span class='badge badge-{"teal" if cls=="enc" else ("blue" if cls=="dec" else "green")}'>{section}</span></td>
            </tr>"""
        return f"""
        <div class='card'>
        <table class='arch-table'>
          <thead><tr>
            <th>Layer</th><th>Config</th><th>Output Shape</th><th>Section</th>
          </tr></thead>
          <tbody>{rows_html}</tbody>
        </table></div>"""

    model1_layers = [
        ("Input",          "shape=(64,64,1)",              "(None,64,64,1)",   "enc"),
        ("Conv2D — Conv1", "64 filters, 3×3, relu",        "(None,64,64,64)",  "enc"),
        ("MaxPooling2D",   "2×2, same",                    "(None,32,32,64)",  "enc"),
        ("Conv2D — Conv2", "64 filters, 3×3, relu",        "(None,32,32,64)",  "enc"),
        ("MaxPooling2D",   "2×2, same",                    "(None,16,16,64)",  "enc"),
        ("Conv2D — Conv3", "64 filters, 3×3, relu",        "(None,16,16,64)",  "dec"),
        ("UpSampling2D",   "2×2",                          "(None,32,32,64)",  "dec"),
        ("Conv2D — Conv4", "64 filters, 3×3, relu",        "(None,32,32,64)",  "dec"),
        ("UpSampling2D",   "2×2",                          "(None,64,64,64)",  "dec"),
        ("Conv2D — Conv5", "1 filter, 3×3, sigmoid",       "(None,64,64,1)",   "out"),
    ]

    model2_layers = [
        ("Input",          "shape=(64,64,1)",              "(None,64,64,1)",   "enc"),
        ("Conv2D",         "32 filters, 3×3, relu",        "(None,64,64,32)",  "enc"),
        ("MaxPooling2D",   "2×2, same",                    "(None,32,32,32)",  "enc"),
        ("Conv2D",         "64 filters, 3×3, relu",        "(None,32,32,64)",  "enc"),
        ("MaxPooling2D",   "2×2, same → Encoded",          "(None,16,16,64)",  "enc"),
        ("Conv2D",         "64 filters, 3×3, relu",        "(None,16,16,64)",  "dec"),
        ("UpSampling2D",   "2×2",                          "(None,32,32,64)",  "dec"),
        ("Conv2D",         "32 filters, 3×3, relu",        "(None,32,32,32)",  "dec"),
        ("UpSampling2D",   "2×2",                          "(None,64,64,32)",  "dec"),
        ("Conv2D",         "1 filter, 3×3, sigmoid",       "(None,64,64,1)",   "out"),
    ]

    with tab1:
        col_info, col_arch = st.columns([1, 2])
        with col_info:
            st.markdown("""
            <div class='card'>
              <div class='section-title' style='font-size:1rem;'>Training Config</div>
              <div style='margin-top:12px; line-height:2; font-size:0.88rem; color:#94A3B8;'>
                <div>🔧 Optimizer: <strong style='color:#00C9C8;'>Adam</strong></div>
                <div>📉 Loss: <strong style='color:#00C9C8;'>MSE</strong></div>
                <div>🔄 Epochs: <strong style='color:#00C9C8;'>300</strong></div>
                <div>📦 Batch size: <strong style='color:#00C9C8;'>4</strong></div>
                <div>✂️ Train / Test: <strong style='color:#00C9C8;'>100 / rest</strong></div>
                <div>🎲 Noise factor: <strong style='color:#00C9C8;'>0.2</strong></div>
                <div>📐 Input size: <strong style='color:#00C9C8;'>64 × 64 × 1</strong></div>
              </div>
            </div>
            <div class='card'>
              <div class='section-title' style='font-size:1rem;'>Design Rationale</div>
              <div style='color:#94A3B8; font-size:0.85rem; line-height:1.7; margin-top:8px;'>
                Uniform 64-filter depth preserves rich feature maps throughout both 
                encoder and decoder stages, prioritising reconstruction fidelity 
                over parameter efficiency.
              </div>
            </div>
            """, unsafe_allow_html=True)
        with col_arch:
            st.markdown(model_table(model1_layers), unsafe_allow_html=True)

    with tab2:
        col_info2, col_arch2 = st.columns([1, 2])
        with col_info2:
            st.markdown("""
            <div class='card'>
              <div class='section-title' style='font-size:1rem;'>Training Config</div>
              <div style='margin-top:12px; line-height:2; font-size:0.88rem; color:#94A3B8;'>
                <div>🔧 Optimizer: <strong style='color:#38BDF8;'>Adam</strong></div>
                <div>📉 Loss: <strong style='color:#38BDF8;'>MSE</strong></div>
                <div>🔄 Epochs: <strong style='color:#38BDF8;'>150</strong></div>
                <div>📦 Batch size: <strong style='color:#38BDF8;'>16</strong></div>
                <div>🔀 Shuffle: <strong style='color:#38BDF8;'>True</strong></div>
                <div>📐 Input size: <strong style='color:#38BDF8;'>64 × 64 × 1</strong></div>
              </div>
            </div>
            <div class='card'>
              <div class='section-title' style='font-size:1rem;'>Design Rationale</div>
              <div style='color:#94A3B8; font-size:0.85rem; line-height:1.7; margin-top:8px;'>
                Starts with 32 filters to capture coarse structure then expands to 64 
                for refined encoding. Larger batch (16) and shuffle provide better 
                gradient estimates with fewer epochs.
              </div>
            </div>
            """, unsafe_allow_html=True)
        with col_arch2:
            st.markdown(model_table(model2_layers), unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>📉 Loss Curve Simulation</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Illustrative training / validation loss curves based on typical autoencoder behaviour</div>", unsafe_allow_html=True)

    epochs1 = np.arange(1, 301)
    train_loss = 0.12 * np.exp(-epochs1 / 60) + 0.003 + np.random.randn(300) * 0.001
    val_loss   = 0.13 * np.exp(-epochs1 / 55) + 0.004 + np.random.randn(300) * 0.0015
    train_loss = np.clip(train_loss, 0.002, None)
    val_loss   = np.clip(val_loss,   0.003, None)

    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(x=epochs1, y=train_loss, name="Train Loss",
                                   line=dict(color="#00C9C8", width=2)))
    fig_loss.add_trace(go.Scatter(x=epochs1, y=val_loss,   name="Val Loss",
                                   line=dict(color="#FB7185", width=2)))
    fig_loss.update_layout(
        paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#94A3B8"),
        xaxis=dict(title="Epoch", gridcolor="#1E293B"),
        yaxis=dict(title="MSE Loss", gridcolor="#1E293B"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0")),
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_loss, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────
elif page == "👤 About":

    st.markdown("""
    <div class='section-title' style='font-size:1.6rem;'>👤 About</div>
    <div class='section-sub'>Developer & project information</div>
    """, unsafe_allow_html=True)

    col_dev, col_proj = st.columns([1, 2])

    with col_dev:
        st.markdown("""
        <div class='profile-card'>
          <div class='profile-avatar'>👩‍💻</div>
          <div class='profile-name'>Hafsa Ibrahim</div>
          <div class='profile-title'>AI &amp; Medical Imaging Engineer</div>
          <div style='color:#64748B; font-size:0.83rem; margin-bottom:20px; line-height:1.6;'>
            Passionate about applying deep learning to healthcare imaging.
            Specialised in autoencoders, image restoration,
            and medical diagnostics AI.
          </div>
          <div>
            <a class='social-btn' href='https://www.linkedin.com/in/hafsa-ibrahim-ai-mi/' target='_blank'>
              🔗 LinkedIn
            </a>
            <a class='social-btn' href='https://github.com/HafsaIbrahim5' target='_blank'>
              🐙 GitHub
            </a>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_proj:
        st.markdown("""
        <div class='card'>
          <div class='section-title' style='font-size:1.1rem; margin-bottom:14px;'>📁 Project Details</div>

          <div style='display:grid; grid-template-columns:1fr 1fr; gap:14px;'>
            <div style='padding:14px; background:#0A0F1E; border-radius:10px; border:1px solid #1E293B;'>
              <div style='font-size:10px; font-weight:700; letter-spacing:1.5px;
                          text-transform:uppercase; color:#475569; margin-bottom:6px;'>Domain</div>
              <div style='color:#E2E8F0; font-weight:500;'>Medical Imaging</div>
            </div>
            <div style='padding:14px; background:#0A0F1E; border-radius:10px; border:1px solid #1E293B;'>
              <div style='font-size:10px; font-weight:700; letter-spacing:1.5px;
                          text-transform:uppercase; color:#475569; margin-bottom:6px;'>Task</div>
              <div style='color:#E2E8F0; font-weight:500;'>Image Denoising</div>
            </div>
            <div style='padding:14px; background:#0A0F1E; border-radius:10px; border:1px solid #1E293B;'>
              <div style='font-size:10px; font-weight:700; letter-spacing:1.5px;
                          text-transform:uppercase; color:#475569; margin-bottom:6px;'>Architecture</div>
              <div style='color:#E2E8F0; font-weight:500;'>Conv Autoencoder</div>
            </div>
            <div style='padding:14px; background:#0A0F1E; border-radius:10px; border:1px solid #1E293B;'>
              <div style='font-size:10px; font-weight:700; letter-spacing:1.5px;
                          text-transform:uppercase; color:#475569; margin-bottom:6px;'>Framework</div>
              <div style='color:#E2E8F0; font-weight:500;'>TensorFlow / Keras</div>
            </div>
          </div>
        </div>

        <div class='card'>
          <div class='section-title' style='font-size:1.1rem; margin-bottom:12px;'>🎓 Key Learnings</div>
          <div style='color:#94A3B8; font-size:0.88rem; line-height:1.8;'>
            ✅ Convolutional autoencoders effectively learn noise-to-clean mappings<br>
            ✅ Encoder–decoder skip-less architecture is sufficient for mild Gaussian noise<br>
            ✅ PSNR and SSIM are complementary metrics — use both<br>
            ✅ Batch size and epoch count trade-off speed vs convergence quality<br>
            ✅ Classical methods (bilateral, NL-means) remain competitive baselines<br>
            ✅ Larger batch with shuffle improves gradient quality
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # What's inside
    st.markdown("<div class='section-title'>📦 What's in This App</div>", unsafe_allow_html=True)

    features = [
        ("🔬", "Interactive Denoiser",      "Upload any X-ray, add noise, compare multiple algorithms side-by-side"),
        ("📊", "Method Benchmark",           "Automated PSNR/SSIM sweep across 6 noise intensities"),
        ("🧠", "Architecture Explorer",      "Full layer-by-layer breakdown of both autoencoder variants"),
        ("📉", "Loss Curve Visualisation",   "Illustrative training / validation convergence plot"),
        ("🕸️", "Radar Comparison",           "Multi-metric polar chart for at-a-glance method ranking"),
        ("📐", "Pixel Histogram",            "Original vs noisy vs denoised intensity distribution"),
        ("⬇️", "Batch Download",             "Download all denoised outputs as PNG in one click"),
        ("🎛️", "Adjustable Parameters",      "Tune noise level, type, and filter hyper-parameters in real time"),
    ]

    cols = st.columns(2)
    for i, (icon, title, desc) in enumerate(features):
        with cols[i % 2]:
            st.markdown(f"""
            <div style='display:flex; gap:14px; padding:14px; background:#111827;
                        border:1px solid #1E293B; border-radius:12px; margin-bottom:12px;'>
              <div style='font-size:1.5rem;'>{icon}</div>
              <div>
                <div style='font-weight:600; color:#E2E8F0; margin-bottom:3px;'>{title}</div>
                <div style='font-size:0.82rem; color:#64748B;'>{desc}</div>
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='card' style='text-align:center;'>
      <div style='font-family:Syne,sans-serif; font-size:1.1rem; font-weight:700; color:#fff; margin-bottom:8px;'>
        ⭐ If this project helped you, leave a star on GitHub!
      </div>
      <div style='color:#64748B; font-size:0.88rem; margin-bottom:16px;'>
        Contributions, issues, and PRs are welcome.
      </div>
      <a class='social-btn' href='https://github.com/HafsaIbrahim5' target='_blank'
         style='font-size:0.9rem; padding:10px 24px;'>
        🐙 Visit GitHub Profile
      </a>
      &nbsp;
      <a class='social-btn' href='https://www.linkedin.com/in/hafsa-ibrahim-ai-mi/' target='_blank'
         style='font-size:0.9rem; padding:10px 24px;'>
        🔗 Connect on LinkedIn
      </a>
    </div>
    """, unsafe_allow_html=True)
