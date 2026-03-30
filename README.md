# NeuroRetrieve — Image Retrieval System
### Deep Learning for Computer Vision Assignment

A full-stack image retrieval system implementing Tasks 1–7.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the server
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

---

## Project Structure

```
image_retrieval/
├── app.py                  # Flask backend (REST API)
├── database.py             # Image DB manager + evaluation metrics
├── requirements.txt
├── features/
│   ├── __init__.py
│   └── extractors.py       # All feature extraction methods (Tasks 1-6)
├── templates/
│   └── index.html          # Full frontend UI
└── static/
    ├── db/                 # Database images (uploaded here)
    └── uploads/            # Query images (temp)
```

---

## Features Implemented

| Task | Method | Description |
|------|--------|-------------|
| Task 1 | LBP | Uniform Local Binary Pattern, 59-bin histogram |
| Task 2a | NN | HOG-spatial cells, 4×4 grid gradient orientation |
| Task 2b | DNN | Multi-scale (4 scales) gradient statistics |
| Task 3 | CNN | Sobel/DoG/Laplacian × Spatial Pyramid Pooling |
| Task 4 | Novel SFGD | DCT energy + Sobel histogram + SPP + Gabor |
| Task 5 | Hybrid | λ·fCNN + (1-λ)·fNovel, tunable λ |
| Task 6 | Color | Intra (μ,σ per channel) + Inter (cross-correlations) |
| Task 7 | Dashboard | Full interactive web UI |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/status | System status, DB count |
| POST | /api/db/add | Add images to database |
| GET | /api/db/list | List database images |
| DELETE | /api/db/remove/:id | Remove image from DB |
| POST | /api/db/clear | Clear entire database |
| POST | /api/retrieve | Run retrieval query |
| POST | /api/analyze/color | Color feature analysis |
| POST | /api/features | Extract all features |

## Metrics Computed
- **Precision** = Relevant Retrieved / Total Retrieved
- **Recall** = Relevant Retrieved / Total Relevant  
- **mAP** = Mean Average Precision
- **F1** = 2·P·R / (P+R)
- **NDCG** = Normalized Discounted Cumulative Gain
- **PR Curve** = 11-point interpolated
- **Rank-Score Chart** = Per-result similarity bars

## Novel Feature: SFGD
**Spatial Frequency Gradient Descriptor** — Original method combining:
1. DCT energy distribution (low/mid/high frequency)
2. Sobel edge orientation histogram (8 bins, magnitude-weighted)
3. Spatial Pyramid Pooling statistics (1×1, 2×2, 4×4)
4. Gabor texture responses (4 orientations × 2 scales)

`f_SFGD = [f_DCT || f_edge || f_SPP || f_Gabor] ∈ ℝ^d`
