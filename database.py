# """
# Image Database Manager
# Handles image storage, feature indexing, retrieval, and evaluation metrics.
# """
# import os
# import json
# import numpy as np
# from PIL import Image
# import pickle
# import hashlib
# from features.extractors import extract, load_image, compute_similarity, get_color_stats, get_feature_vectors_for_viz


# DB_DIR = os.path.join(os.path.dirname(__file__), 'static', 'db')
# INDEX_FILE = os.path.join(os.path.dirname(__file__), 'static', 'db_index.pkl')
# os.makedirs(DB_DIR, exist_ok=True)


# class ImageDatabase:
#     def __init__(self):
#         self.images = []   # list of dicts: {id, path, label, filename}
#         self.feature_cache = {}  # {img_id: {method: np.array}}
#         self._load_index()

#     def _load_index(self):
#         if os.path.exists(INDEX_FILE):
#             try:
#                 with open(INDEX_FILE, 'rb') as f:
#                     data = pickle.load(f)
#                     self.images = data.get('images', [])
#                     self.feature_cache = data.get('feature_cache', {})
#             except Exception:
#                 self.images = []
#                 self.feature_cache = {}

#     def _save_index(self):
#         with open(INDEX_FILE, 'wb') as f:
#             pickle.dump({'images': self.images, 'feature_cache': self.feature_cache}, f)

#     def add_image(self, path, label='unknown', filename=None):
#         img_id = hashlib.md5(open(path, 'rb').read()).hexdigest()[:12]
#         # Avoid duplicates
#         for img in self.images:
#             if img['id'] == img_id:
#                 return img_id
#         entry = {
#             'id': img_id,
#             'path': path,
#             'label': label,
#             'filename': filename or os.path.basename(path),
#         }
#         self.images.append(entry)
#         self.feature_cache[img_id] = {}
#         self._save_index()
#         return img_id

#     def remove_image(self, img_id):
#         self.images = [img for img in self.images if img['id'] != img_id]
#         self.feature_cache.pop(img_id, None)
#         self._save_index()

#     def clear(self):
#         self.images = []
#         self.feature_cache = {}
#         self._save_index()

#     def get_feature(self, img_id, method, lam=0.6):
#         """Get or compute+cache feature for an image."""
#         cache_key = f"{method}_{lam:.2f}" if method == 'hybrid' else method
#         if img_id in self.feature_cache and cache_key in self.feature_cache[img_id]:
#             return self.feature_cache[img_id][cache_key]
#         # Find image
#         img_entry = next((x for x in self.images if x['id'] == img_id), None)
#         if img_entry is None:
#             return None
#         img_arr = load_image(img_entry['path'])
#         feat = extract(img_arr, method, lam)
#         if img_id not in self.feature_cache:
#             self.feature_cache[img_id] = {}
#         self.feature_cache[img_id][cache_key] = feat
#         self._save_index()
#         return feat

#     def retrieve(self, query_feat, method, metric='cosine', top_k=10, lam=0.6):
#         """Retrieve top-K most similar images."""
#         results = []
#         for img in self.images:
#             db_feat = self.get_feature(img['id'], method, lam)
#             if db_feat is None:
#                 continue
#             score = compute_similarity(query_feat, db_feat, metric)
#             results.append({
#                 'id': img['id'],
#                 'label': img['label'],
#                 'filename': img['filename'],
#                 'score': round(float(score), 6),
#                 'url': f"/static/db/{img['filename']}",
#             })
#         results.sort(key=lambda x: x['score'], reverse=True)
#         return results[:top_k]

#     def count(self):
#         return len(self.images)

#     def labels(self):
#         return list(set(img['label'] for img in self.images))

#     def count_by_label(self, label):
#         return sum(1 for img in self.images if img['label'] == label)


# # ─────────────────────────────────────────────
# # Evaluation Metrics
# # ─────────────────────────────────────────────
# def compute_metrics(results, query_label, total_relevant):
#     """
#     Compute Precision, Recall, mAP, F1, NDCG for retrieved results.
#     """
#     K = len(results)
#     if K == 0:
#         return {'precision': 0, 'recall': 0, 'f1': 0, 'map': 0, 'ndcg': 0,
#                 'top1': False, 'avg_sim': 0, 'relevant_retrieved': 0}

#     relevant_flags = [1 if r['label'] == query_label else 0 for r in results]
#     relevant_retrieved = sum(relevant_flags)

#     precision = relevant_retrieved / K
#     recall = relevant_retrieved / (total_relevant + 1e-9)
#     f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

#     # Average Precision
#     ap = 0.0
#     running_relevant = 0
#     for i, flag in enumerate(relevant_flags):
#         if flag:
#             running_relevant += 1
#             ap += running_relevant / (i + 1)
#     map_score = ap / (total_relevant + 1e-9)

#     # NDCG
#     dcg = sum(flag / np.log2(i + 2) for i, flag in enumerate(relevant_flags))
#     ideal_flags = sorted(relevant_flags, reverse=True)
#     idcg = sum(flag / np.log2(i + 2) for i, flag in enumerate(ideal_flags))
#     ndcg = float(dcg / (idcg + 1e-9))

#     avg_sim = float(np.mean([r['score'] for r in results]))
#     top1 = bool(results[0]['label'] == query_label) if results else False

#     # PR curve points (11-point interpolation)
#     pr_curve = []
#     for recall_level in np.linspace(0, 1, 11):
#         precs = []
#         for i, flag in enumerate(relevant_flags):
#             if flag:
#                 r_at_i = sum(relevant_flags[:i+1]) / (total_relevant + 1e-9)
#                 p_at_i = sum(relevant_flags[:i+1]) / (i + 1)
#                 if r_at_i >= recall_level:
#                     precs.append(p_at_i)
#         pr_curve.append({'recall': round(float(recall_level), 2),
#                          'precision': round(float(max(precs)) if precs else 0.0, 4)})

#     # Rank scores list
#     rank_scores = [{'rank': i+1, 'score': r['score'], 'relevant': bool(relevant_flags[i])}
#                    for i, r in enumerate(results)]

#     return {
#         'precision': round(precision, 4),
#         'recall': round(recall, 4),
#         'f1': round(f1, 4),
#         'map': round(float(map_score), 4),
#         'ndcg': round(ndcg, 4),
#         'top1': top1,
#         'avg_sim': round(avg_sim, 4),
#         'relevant_retrieved': relevant_retrieved,
#         'total_retrieved': K,
#         'total_relevant': total_relevant,
#         'pr_curve': pr_curve,
#         'rank_scores': rank_scores,
#     }

"""
Image Database Manager
Handles basic storage, retrieval, and assignment metrics.
"""
import os
import pickle
import hashlib
import numpy as np
from features.extractors import extract, load_image, compute_similarity

INDEX_FILE = os.path.join(os.path.dirname(__file__), 'static', 'db_index.pkl')

class ImageDatabase:
    def __init__(self):
        self.images = []
        self.feature_cache = {}
        self._load_index()

    def _load_index(self):
        if os.path.exists(INDEX_FILE):
            try:
                with open(INDEX_FILE, 'rb') as f:
                    data = pickle.load(f)
                    self.images = data.get('images', [])
                    self.feature_cache = data.get('feature_cache', {})
            except (EOFError, pickle.UnpicklingError, Exception):
                # If the file is corrupted, empty, or unreadable, initialize an empty DB
                print("Warning: db_index.pkl is corrupted or empty. Creating a fresh database.")
                self.images = []
                self.feature_cache = {}

    def _load_index(self):
        if os.path.exists(INDEX_FILE):
            with open(INDEX_FILE, 'rb') as f:
                data = pickle.load(f)
                self.images = data.get('images', [])
                self.feature_cache = data.get('feature_cache', {})

    def _save_index(self):
        with open(INDEX_FILE, 'wb') as f:
            pickle.dump({'images': self.images, 'feature_cache': self.feature_cache}, f)

    def add_image(self, path, label='unknown', filename=None):
        img_id = hashlib.md5(open(path, 'rb').read()).hexdigest()[:12]
        if not any(img['id'] == img_id for img in self.images):
            self.images.append({
                'id': img_id, 'path': path, 'label': label, 
                'filename': filename or os.path.basename(path)
            })
            self.feature_cache[img_id] = {}
            self._save_index()
        return img_id

    def clear(self):
        self.images = []
        self.feature_cache = {}
        self._save_index()

    def get_feature(self, img_id, method, lam=0.6):
        cache_key = f"{method}_{lam:.2f}" if method == 'hybrid' else method
        if img_id in self.feature_cache and cache_key in self.feature_cache[img_id]:
            return self.feature_cache[img_id][cache_key]
        
        img_entry = next((x for x in self.images if x['id'] == img_id), None)
        if not img_entry: return None
        
        img_arr = load_image(img_entry['path'])
        feat = extract(img_arr, method, lam)
        self.feature_cache[img_id][cache_key] = feat
        self._save_index()
        return feat

    def retrieve(self, query_feat, method, metric='cosine', top_k=10, lam=0.6):
        results = []
        for img in self.images:
            db_feat = self.get_feature(img['id'], method, lam)
            if db_feat is not None:
                score = compute_similarity(query_feat, db_feat, metric)
                results.append({
                    'id': img['id'], 'label': img['label'],
                    'filename': img['filename'], 'score': round(float(score), 6),
                    'url': f"/static/db/{img['filename']}"
                })
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]

    def count(self): return len(self.images)
    def count_by_label(self, label): return sum(1 for img in self.images if img['label'] == label)

def compute_metrics(results, query_label, total_relevant):
    """Calculates Assignment Task 7 metrics (Precision, Recall, MAP)."""
    K = len(results)
    if K == 0: return {'precision': 0, 'recall': 0, 'map': 0}

    flags = [1 if r['label'] == query_label else 0 for r in results]
    rel_ret = sum(flags)

    precision = rel_ret / K
    recall = rel_ret / (total_relevant + 1e-9)

    ap = 0.0
    running_rel = 0
    for i, flag in enumerate(flags):
        if flag:
            running_rel += 1
            ap += running_rel / (i + 1)
    map_score = ap / (total_relevant + 1e-9)

    return {
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'map': round(float(map_score), 4),
        'relevant_retrieved': rel_ret,
        'total_retrieved': K,
    }