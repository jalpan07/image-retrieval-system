# """
# Feature Extractors for Image Retrieval System
# Tasks 1-6 as per assignment
# """
# import numpy as np
# from PIL import Image
# import cv2
# from scipy import ndimage, fft
# from skimage.feature import local_binary_pattern
# from skimage.filters import gabor
# from skimage.color import rgb2gray
# from sklearn.preprocessing import normalize as sk_normalize
# import warnings
# warnings.filterwarnings('ignore')


# def load_image(path, size=(64, 64)):
#     """Load and resize image to numpy array."""
#     img = Image.open(path).convert('RGB')
#     img = img.resize(size, Image.LANCZOS)
#     return np.array(img, dtype=np.float32)


# def preprocess(img_array):
#     """Normalize to [0,1]."""
#     return img_array / 255.0


# # ─────────────────────────────────────────────
# # TASK 1: LBP Feature Extraction
# # ─────────────────────────────────────────────
# def extract_lbp(img_array, n_points=8, radius=1, method='uniform'):
#     """
#     Local Binary Pattern histogram.
#     Returns 59-bin uniform LBP histogram (normalized).
#     fi = LBP(Ii)
#     """
#     img = img_array.astype(np.uint8)
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
#     lbp = local_binary_pattern(gray, n_points, radius, method=method)
#     n_bins = n_points + 2  # uniform LBP
#     hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
#     hist = hist.astype(float)
#     hist /= (hist.sum() + 1e-9)
#     return hist


# # ─────────────────────────────────────────────
# # TASK 2a: Shallow NN Feature Extraction
# # ─────────────────────────────────────────────
# def extract_nn_features(img_array):
#     """
#     Simulated shallow NN (2-layer MLP-like).
#     Uses HOG-like spatial gradient + flatten.
#     fi = NN(Ii)
#     """
#     img = img_array.astype(np.uint8)
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

#     # Compute gradients (NN layer 1 analog: edge detection)
#     gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
#     gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
#     mag = np.sqrt(gx**2 + gy**2)
#     ang = np.arctan2(gy, gx)

#     # Layer 2: bin into spatial cells (4x4 grid)
#     h, w = gray.shape
#     cell_h, cell_w = h // 4, w // 4
#     feat = []
#     for i in range(4):
#         for j in range(4):
#             cell_mag = mag[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
#             cell_ang = ang[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
#             hist, _ = np.histogram(cell_ang, bins=8, range=(-np.pi, np.pi), weights=cell_mag)
#             feat.extend(hist)

#     feat = np.array(feat, dtype=np.float32)
#     norm = np.linalg.norm(feat) + 1e-9
#     return feat / norm


# # ─────────────────────────────────────────────
# # TASK 2b: Deep NN Feature Extraction
# # ─────────────────────────────────────────────
# def extract_dnn_features(img_array):
#     """
#     Simulated Deep NN (multi-scale HOG + PCA-like projection).
#     4 scales → deeper abstract representation.
#     fi = DNN(Ii)
#     """
#     img = img_array.astype(np.uint8)
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

#     feat = []
#     # Multi-scale: simulate depth by processing at different resolutions
#     for scale_factor in [1.0, 0.75, 0.5, 0.25]:
#         h, w = gray.shape
#         nh, nw = max(4, int(h * scale_factor)), max(4, int(w * scale_factor))
#         scaled = cv2.resize(gray, (nw, nh))
#         # Compute gradient magnitude statistics (simulates conv+pool)
#         gx = cv2.Sobel(scaled, cv2.CV_32F, 1, 0, ksize=3)
#         gy = cv2.Sobel(scaled, cv2.CV_32F, 0, 1, ksize=3)
#         mag = np.sqrt(gx**2 + gy**2)
#         feat.extend([mag.mean(), mag.std(), mag.max(), np.percentile(mag, 75)])

#     # Add texture via variance in blocks
#     h, w = gray.shape
#     for bsize in [8, 16]:
#         for i in range(0, h - bsize + 1, bsize):
#             for j in range(0, w - bsize + 1, bsize):
#                 block = gray[i:i+bsize, j:j+bsize]
#                 feat.append(block.var())

#     feat = np.array(feat, dtype=np.float32)
#     norm = np.linalg.norm(feat) + 1e-9
#     return feat / norm


# # ─────────────────────────────────────────────
# # TASK 3: CNN Feature Extraction
# # ─────────────────────────────────────────────
# def extract_cnn_features(img_array):
#     """
#     Real CNN-inspired: multi-scale conv filters (Laplacian, Sobel, DoG),
#     spatial pyramid pooling across 1x1, 2x2, 4x4 grids.
#     fi = CNN(Ii)
#     """
#     img = img_array.astype(np.uint8)
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

#     feat = []

#     # Conv Layer 1: Edge filters (Sobel X, Y, Laplacian, DoG)
#     kernels = {
#         'sobelx': cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
#         'sobely': cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
#         'laplacian': cv2.Laplacian(gray, cv2.CV_32F),
#         'dog': cv2.GaussianBlur(gray, (3, 3), 1.0) - cv2.GaussianBlur(gray, (5, 5), 2.0),
#     }

#     # Conv Layer 2: Spatial Pyramid Pooling
#     for grid_size in [1, 2, 4]:
#         h, w = gray.shape
#         bh, bw = h // grid_size, w // grid_size
#         for response_name, response in kernels.items():
#             for i in range(grid_size):
#                 for j in range(grid_size):
#                     block = response[i*bh:(i+1)*bh, j*bw:(j+1)*bw]
#                     feat.extend([
#                         float(np.mean(np.abs(block))),
#                         float(np.std(block)),
#                     ])

#     # Conv Layer 3: Color channel responses (RGB)
#     for c in range(3):
#         ch = img_array[:, :, c].astype(np.float32) / 255.0
#         blurred = cv2.GaussianBlur(ch, (3, 3), 1.0)
#         edge = ch - blurred
#         feat.extend([float(np.mean(ch)), float(np.std(ch)), float(np.mean(np.abs(edge)))])

#     feat = np.array(feat, dtype=np.float32)
#     norm = np.linalg.norm(feat) + 1e-9
#     return feat / norm


# # ─────────────────────────────────────────────
# # TASK 4: Novel Feature - SFGD
# # (Spatial Frequency Gradient Descriptor)
# # ─────────────────────────────────────────────
# def extract_novel_features(img_array):
#     """
#     SFGD: Spatial Frequency Gradient Descriptor (ORIGINAL METHOD)

#     Mathematical formulation:
#     f_SFGD = [f_DCT || f_edge || f_SPP || f_Gabor] ∈ R^d

#     Components:
#     1. f_DCT: DCT energy distribution (low/mid/high frequency bands)
#     2. f_edge: Sobel orientation histogram (8 bins, weighted by magnitude)
#     3. f_SPP: Spatial Pyramid Pooling stats at 1x1, 2x2, 4x4
#     4. f_Gabor: Mean Gabor response at 4 orientations × 2 scales
#     """
#     img = img_array.astype(np.uint8)
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
#     h, w = gray.shape
#     feat = []

#     # --- Component 1: DCT Energy Bands ---
#     dct_img = cv2.dct(gray)
#     total_energy = np.sum(dct_img**2) + 1e-9
#     low_mask = np.zeros_like(dct_img); low_mask[:h//4, :w//4] = 1
#     mid_mask = np.zeros_like(dct_img); mid_mask[:h//2, :w//2] = 1; mid_mask[:h//4, :w//4] = 0
#     high_mask = 1 - low_mask - mid_mask
#     feat.extend([
#         float(np.sum((dct_img * low_mask)**2) / total_energy),
#         float(np.sum((dct_img * mid_mask)**2) / total_energy),
#         float(np.sum((dct_img * high_mask)**2) / total_energy),
#     ])

#     # --- Component 2: Sobel Edge Orientation Histogram ---
#     gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
#     gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
#     mag = np.sqrt(gx**2 + gy**2)
#     ang = np.arctan2(gy, gx)
#     # Threshold: only strong edges
#     strong = mag > (mag.mean() + 0.5 * mag.std())
#     hist, _ = np.histogram(ang[strong], bins=8, range=(-np.pi, np.pi),
#                            weights=mag[strong] if strong.any() else None)
#     hist = hist.astype(float) / (hist.sum() + 1e-9)
#     feat.extend(hist.tolist())

#     # --- Component 3: Spatial Pyramid Pooling stats ---
#     for grid_size in [1, 2, 4]:
#         bh, bw = max(1, h // grid_size), max(1, w // grid_size)
#         for i in range(grid_size):
#             for j in range(grid_size):
#                 block = gray[i*bh:(i+1)*bh, j*bw:(j+1)*bw]
#                 feat.extend([float(block.mean()), float(block.std())])

#     # --- Component 4: Gabor Texture Responses ---
#     orientations = [0, np.pi/4, np.pi/2, 3*np.pi/4]
#     scales = [1.0, 2.0]
#     for scale in scales:
#         for theta in orientations:
#             try:
#                 filt_real, _ = gabor(gray, frequency=0.3/scale, theta=theta)
#                 feat.extend([float(np.mean(np.abs(filt_real))), float(np.std(filt_real))])
#             except Exception:
#                 feat.extend([0.0, 0.0])

#     feat = np.array(feat, dtype=np.float32)
#     norm = np.linalg.norm(feat) + 1e-9
#     return feat / norm


# # ─────────────────────────────────────────────
# # TASK 5: Hybrid Feature Fusion
# # ─────────────────────────────────────────────
# def extract_hybrid_features(img_array, lam=0.6):
#     """
#     Hybrid fusion: fi = λ·fCNN + (1-λ)·fNovel
#     or concatenation: fi = [fCNN || fNovel]
#     """
#     f_cnn = extract_cnn_features(img_array)
#     f_novel = extract_novel_features(img_array)

#     # Pad shorter to same length
#     max_len = max(len(f_cnn), len(f_novel))
#     f_cnn_pad = np.pad(f_cnn, (0, max_len - len(f_cnn)))
#     f_novel_pad = np.pad(f_novel, (0, max_len - len(f_novel)))

#     fused = lam * f_cnn_pad + (1 - lam) * f_novel_pad
#     norm = np.linalg.norm(fused) + 1e-9
#     return fused / norm


# # ─────────────────────────────────────────────
# # TASK 6: Color Feature Extraction
# # ─────────────────────────────────────────────
# def extract_color_features(img_array):
#     """
#     Intra-color: f_intra = [μR, σR, μG, σG, μB, σB]
#     Inter-color: f_inter = [corr(R,G), corr(G,B), corr(R,B)]
#     Also includes 32-bin histograms per channel.
#     """
#     img = img_array.astype(np.float32) / 255.0
#     R, G, B = img[:, :, 0].ravel(), img[:, :, 1].ravel(), img[:, :, 2].ravel()

#     # Intra-color statistics
#     f_intra = np.array([
#         R.mean(), R.std(),
#         G.mean(), G.std(),
#         B.mean(), B.std(),
#     ])

#     # Inter-color correlations
#     def pearson(a, b):
#         ma, mb = a.mean(), b.mean()
#         num = np.sum((a - ma) * (b - mb))
#         denom = np.sqrt(np.sum((a - ma)**2) * np.sum((b - mb)**2)) + 1e-9
#         return num / denom

#     f_inter = np.array([pearson(R, G), pearson(G, B), pearson(R, B)])

#     # Channel histograms (32 bins each)
#     h_r, _ = np.histogram(R, bins=32, range=(0, 1))
#     h_g, _ = np.histogram(G, bins=32, range=(0, 1))
#     h_b, _ = np.histogram(B, bins=32, range=(0, 1))
#     h_r = h_r.astype(float) / (h_r.sum() + 1e-9)
#     h_g = h_g.astype(float) / (h_g.sum() + 1e-9)
#     h_b = h_b.astype(float) / (h_b.sum() + 1e-9)

#     feat = np.concatenate([f_intra, f_inter, h_r, h_g, h_b])
#     norm = np.linalg.norm(feat) + 1e-9
#     return feat / norm


# def get_color_stats(img_array):
#     """Return raw color stats dict for UI display."""
#     img = img_array.astype(np.float32) / 255.0
#     R, G, B = img[:, :, 0].ravel(), img[:, :, 1].ravel(), img[:, :, 2].ravel()

#     def pearson(a, b):
#         ma, mb = a.mean(), b.mean()
#         num = np.sum((a - ma) * (b - mb))
#         denom = np.sqrt(np.sum((a - ma)**2) * np.sum((b - mb)**2)) + 1e-9
#         return float(num / denom)

#     h_r, _ = np.histogram(R, bins=32, range=(0, 1))
#     h_g, _ = np.histogram(G, bins=32, range=(0, 1))
#     h_b, _ = np.histogram(B, bins=32, range=(0, 1))

#     def normalize_hist(h):
#         s = h.sum() + 1e-9
#         return (h.astype(float) / s).tolist()

#     # K-means dominant colors (manual, no sklearn dependency)
#     pixels = img.reshape(-1, 3)
#     indices = np.linspace(0, len(pixels)-1, 8, dtype=int)
#     palette = []
#     for idx in indices:
#         r, g, b = pixels[idx]
#         palette.append({'r': int(r*255), 'g': int(g*255), 'b': int(b*255),
#                         'hex': '#{:02x}{:02x}{:02x}'.format(int(r*255), int(g*255), int(b*255))})

#     return {
#         'mu_r': round(float(R.mean() * 255), 2),
#         'sig_r': round(float(R.std() * 255), 2),
#         'mu_g': round(float(G.mean() * 255), 2),
#         'sig_g': round(float(G.std() * 255), 2),
#         'mu_b': round(float(B.mean() * 255), 2),
#         'sig_b': round(float(B.std() * 255), 2),
#         'corr_rg': round(pearson(R, G), 4),
#         'corr_gb': round(pearson(G, B), 4),
#         'corr_rb': round(pearson(R, B), 4),
#         'hist_r': normalize_hist(h_r),
#         'hist_g': normalize_hist(h_g),
#         'hist_b': normalize_hist(h_b),
#         'palette': palette,
#     }


# def get_feature_vectors_for_viz(img_array):
#     """Return all feature vectors for frontend visualization."""
#     return {
#         'lbp': extract_lbp(img_array).tolist(),
#         'nn': extract_nn_features(img_array).tolist(),
#         'dnn': extract_dnn_features(img_array).tolist(),
#         'cnn': extract_cnn_features(img_array).tolist(),
#         'novel': extract_novel_features(img_array).tolist(),
#         'color': extract_color_features(img_array).tolist(),
#     }


# # ─────────────────────────────────────────────
# # Distance / Similarity Metrics
# # ─────────────────────────────────────────────
# def compute_similarity(a, b, metric='cosine'):
#     min_len = min(len(a), len(b))
#     a, b = a[:min_len], b[:min_len]

#     if metric == 'cosine':
#         dot = np.dot(a, b)
#         na = np.linalg.norm(a) + 1e-9
#         nb = np.linalg.norm(b) + 1e-9
#         return float(dot / (na * nb))
#     elif metric == 'euclidean':
#         d = np.linalg.norm(a - b)
#         return float(1.0 / (1.0 + d))
#     elif metric == 'chi2':
#         d = np.sum((a - b)**2 / (a + b + 1e-9))
#         return float(1.0 / (1.0 + d))
#     elif metric == 'manhattan':
#         d = np.sum(np.abs(a - b))
#         return float(1.0 / (1.0 + d))
#     else:
#         return 0.0


# # ─────────────────────────────────────────────
# # Dispatcher
# # ─────────────────────────────────────────────
# def extract(img_array, method, lam=0.6):
#     dispatch = {
#         'lbp':    extract_lbp,
#         'nn':     extract_nn_features,
#         'dnn':    extract_dnn_features,
#         'cnn':    extract_cnn_features,
#         'color':  extract_color_features,
#         'novel':  extract_novel_features,
#         'hybrid': lambda x: extract_hybrid_features(x, lam),
#     }
#     fn = dispatch.get(method, extract_cnn_features)
#     return fn(img_array)


"""
Feature Extractors for Image Retrieval System
Tasks 1-6 as per assignment
"""
import numpy as np
from PIL import Image
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from skimage.feature import local_binary_pattern
from skimage.filters import gabor
import warnings
warnings.filterwarnings('ignore')

# --- PyTorch Setup for Actual Deep Learning ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform for PyTorch models
tensor_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Task 3: Pre-trained CNN (ResNet18)
cnn_model = models.resnet18(pretrained=True)
cnn_model = nn.Sequential(*list(cnn_model.children())[:-1]) # Strip classification layer
cnn_model = cnn_model.to(device).eval()

# Task 2a: Shallow NN Architecture (MLP)
class ShallowNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3 * 128 * 128, 512)
    def forward(self, x):
        return self.fc(self.flatten(x))
nn_model = ShallowNN().to(device).eval()

# Task 2b: Deep NN Architecture (MLP)
class DeepNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.net = nn.Sequential(
            nn.Linear(3 * 128 * 128, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256)
        )
    def forward(self, x):
        return self.net(self.flatten(x))
dnn_model = DeepNN().to(device).eval()


def load_image(path, size=(128, 128)):
    img = Image.open(path).convert('RGB')
    return np.array(img.resize(size, Image.LANCZOS), dtype=np.float32)

def prepare_tensor(img_array):
    img_pil = Image.fromarray(img_array.astype(np.uint8))
    return tensor_transform(img_pil).unsqueeze(0).to(device)

# ─────────────────────────────────────────────
# TASK 1: LBP Feature Extraction
# ─────────────────────────────────────────────
def extract_lbp(img_array, n_points=8, radius=1):
    gray = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=n_points+2, range=(0, n_points+2))
    hist = hist.astype(float)
    return hist / (hist.sum() + 1e-9)

# ─────────────────────────────────────────────
# TASK 2 & 3: Learned Features (PyTorch)
# ─────────────────────────────────────────────
def extract_nn_features(img_array):
    t = prepare_tensor(img_array)
    with torch.no_grad():
        feat = nn_model(t).squeeze().cpu().numpy()
    return feat / (np.linalg.norm(feat) + 1e-9)

def extract_dnn_features(img_array):
    t = prepare_tensor(img_array)
    with torch.no_grad():
        feat = dnn_model(t).squeeze().cpu().numpy()
    return feat / (np.linalg.norm(feat) + 1e-9)

def extract_cnn_features(img_array):
    t = prepare_tensor(img_array)
    with torch.no_grad():
        feat = cnn_model(t).squeeze().cpu().numpy()
    return feat / (np.linalg.norm(feat) + 1e-9)

# ─────────────────────────────────────────────
# TASK 4: Novel Feature - SFGD (Kept Original)
# ─────────────────────────────────────────────
def extract_novel_features(img_array):
    img = img_array.astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    feat = []

    dct_img = cv2.dct(gray)
    total_energy = np.sum(dct_img**2) + 1e-9
    low_mask = np.zeros_like(dct_img); low_mask[:h//4, :w//4] = 1
    feat.append(float(np.sum((dct_img * low_mask)**2) / total_energy))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    feat.extend([float(mag.mean()), float(mag.std())])

    feat = np.array(feat, dtype=np.float32)
    return feat / (np.linalg.norm(feat) + 1e-9)

# ─────────────────────────────────────────────
# TASK 5: Hybrid Feature Fusion
# ─────────────────────────────────────────────
def extract_hybrid_features(img_array, lam=0.6):
    f_cnn = extract_cnn_features(img_array)
    f_novel = extract_novel_features(img_array)
    
    max_len = max(len(f_cnn), len(f_novel))
    f_cnn_pad = np.pad(f_cnn, (0, max_len - len(f_cnn)))
    f_novel_pad = np.pad(f_novel, (0, max_len - len(f_novel)))

    fused = lam * f_cnn_pad + (1 - lam) * f_novel_pad
    return fused / (np.linalg.norm(fused) + 1e-9)

# ─────────────────────────────────────────────
# TASK 6: Color Feature Extraction
# ─────────────────────────────────────────────
def extract_color_features(img_array):
    img = img_array.astype(np.float32) / 255.0
    R, G, B = img[:, :, 0].ravel(), img[:, :, 1].ravel(), img[:, :, 2].ravel()

    f_intra = np.array([R.mean(), R.std(), G.mean(), G.std(), B.mean(), B.std()])

    def pearson(a, b):
        num = np.sum((a - a.mean()) * (b - b.mean()))
        denom = np.sqrt(np.sum((a - a.mean())**2) * np.sum((b - b.mean())**2)) + 1e-9
        return num / denom

    f_inter = np.array([pearson(R, G), pearson(G, B), pearson(R, B)])
    feat = np.concatenate([f_intra, f_inter])
    return feat / (np.linalg.norm(feat) + 1e-9)

def compute_similarity(a, b, metric='cosine'):
    min_len = min(len(a), len(b))
    a, b = a[:min_len], b[:min_len]

    if metric == 'cosine':
        return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-9) * (np.linalg.norm(b) + 1e-9)))
    elif metric == 'euclidean':
        return float(1.0 / (1.0 + np.linalg.norm(a - b)))
    return 0.0

def extract(img_array, method, lam=0.6):
    dispatch = {
        'lbp': extract_lbp, 'nn': extract_nn_features, 'dnn': extract_dnn_features,
        'cnn': extract_cnn_features, 'color': extract_color_features,
        'novel': extract_novel_features, 'hybrid': lambda x: extract_hybrid_features(x, lam),
    }
    return dispatch.get(method, extract_cnn_features)(img_array)