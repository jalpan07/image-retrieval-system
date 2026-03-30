# """
# NeuroRetrieve — Image Retrieval System Backend
# Flask REST API
# """
# import os
# import json
# import uuid
# import numpy as np
# from flask import Flask, request, jsonify, render_template, send_from_directory
# from werkzeug.utils import secure_filename
# from PIL import Image

# from features.extractors import (
#     extract, load_image, get_color_stats, get_feature_vectors_for_viz
# )
# from database import ImageDatabase, compute_metrics

# # ─────────────────────────────────────────────
# app = Flask(__name__)
# app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
# app.config['SECRET_KEY'] = 'neuroretrieve-secret'

# UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
# DB_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'db')
# ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# os.makedirs(DB_FOLDER, exist_ok=True)

# db = ImageDatabase()


# def allowed_file(filename):
#     return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# # ─────────────────────────────────────────────
# # ROUTES
# # ─────────────────────────────────────────────

# @app.route('/')
# def index():
#     return render_template('index.html')


# @app.route('/api/status')
# def status():
#     return jsonify({
#         'status': 'ok',
#         'db_count': db.count(),
#         'labels': db.labels(),
#     })


# # ─── TASK 7: Database Management ───

# @app.route('/api/db/add', methods=['POST'])
# def add_to_db():
#     """Add one or more images to the database."""
#     if 'files' not in request.files:
#         return jsonify({'error': 'No files provided'}), 400

#     files = request.files.getlist('files')
#     label = request.form.get('label', 'unknown').strip().lower()
#     added = []
#     errors = []

#     for file in files:
#         if file and allowed_file(file.filename):
#             ext = file.filename.rsplit('.', 1)[1].lower()
#             fname = f"{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
#             save_path = os.path.join(DB_FOLDER, fname)
#             file.save(save_path)
#             # Resize & save as JPEG for consistency
#             try:
#                 img = Image.open(save_path).convert('RGB').resize((128, 128), Image.LANCZOS)
#                 img.save(save_path)
#                 img_id = db.add_image(save_path, label, fname)
#                 added.append({'id': img_id, 'filename': fname, 'label': label})
#             except Exception as e:
#                 errors.append(str(e))
#         else:
#             errors.append(f"Invalid file: {file.filename}")

#     return jsonify({
#         'added': len(added),
#         'items': added,
#         'errors': errors,
#         'db_count': db.count(),
#     })


# @app.route('/api/db/list')
# def list_db():
#     """List all database images."""
#     page = int(request.args.get('page', 1))
#     per_page = int(request.args.get('per_page', 30))
#     label_filter = request.args.get('label', None)

#     items = db.images
#     if label_filter:
#         items = [x for x in items if x['label'] == label_filter]

#     total = len(items)
#     start = (page - 1) * per_page
#     page_items = items[start:start + per_page]

#     return jsonify({
#         'total': total,
#         'page': page,
#         'per_page': per_page,
#         'items': [{
#             'id': x['id'],
#             'label': x['label'],
#             'filename': x['filename'],
#             'url': f"/static/db/{x['filename']}",
#         } for x in page_items],
#         'labels': db.labels(),
#     })


# @app.route('/api/db/remove/<img_id>', methods=['DELETE'])
# def remove_from_db(img_id):
#     db.remove_image(img_id)
#     return jsonify({'status': 'removed', 'db_count': db.count()})


# @app.route('/api/db/clear', methods=['POST'])
# def clear_db():
#     db.clear()
#     return jsonify({'status': 'cleared', 'db_count': 0})


# # ─── TASKS 1-5: Retrieval ───

# @app.route('/api/retrieve', methods=['POST'])
# def retrieve():
#     """
#     Main retrieval endpoint.
#     Accepts query image + params, returns top-K results + metrics.
#     """
#     if 'query' not in request.files:
#         return jsonify({'error': 'No query image provided'}), 400
#     if db.count() == 0:
#         return jsonify({'error': 'Database is empty. Please add images first.'}), 400

#     file = request.files['query']
#     if not allowed_file(file.filename):
#         return jsonify({'error': 'Invalid file type'}), 400

#     method = request.form.get('method', 'cnn')
#     metric = request.form.get('metric', 'cosine')
#     top_k = int(request.form.get('top_k', 10))
#     lam = float(request.form.get('lambda', 0.6))
#     query_label = request.form.get('query_label', '').strip().lower() or None

#     # Save query image
#     fname = f"query_{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
#     query_path = os.path.join(UPLOAD_FOLDER, fname)
#     file.save(query_path)

#     try:
#         img_arr = load_image(query_path)

#         # Extract query features
#         query_feat = extract(img_arr, method, lam)

#         # Retrieve
#         results = db.retrieve(query_feat, method, metric, top_k, lam)

#         # Auto-detect label if not provided: use most frequent in top results
#         if not query_label and results:
#             label_counts = {}
#             for r in results[:5]:
#                 label_counts[r['label']] = label_counts.get(r['label'], 0) + 1
#             query_label = max(label_counts, key=label_counts.get)

#         # Compute metrics
#         total_relevant = db.count_by_label(query_label) if query_label else 1
#         metrics = compute_metrics(results, query_label or '', total_relevant)

#         # Feature vectors for visualization
#         feat_viz = get_feature_vectors_for_viz(img_arr)

#         # Color stats
#         color_stats = get_color_stats(img_arr)

#         return jsonify({
#             'query_url': f"/static/uploads/{fname}",
#             'query_label': query_label,
#             'method': method,
#             'metric': metric,
#             'top_k': top_k,
#             'results': results,
#             'metrics': metrics,
#             'features': feat_viz,
#             'color_stats': color_stats,
#         })

#     except Exception as e:
#         import traceback
#         return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


# # ─── TASK 6: Color Analysis endpoint ───

# @app.route('/api/analyze/color', methods=['POST'])
# def analyze_color():
#     if 'image' not in request.files:
#         return jsonify({'error': 'No image'}), 400
#     file = request.files['image']
#     fname = f"tmp_{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
#     path = os.path.join(UPLOAD_FOLDER, fname)
#     file.save(path)
#     try:
#         img_arr = load_image(path)
#         stats = get_color_stats(img_arr)
#         feat_viz = get_feature_vectors_for_viz(img_arr)
#         return jsonify({'color_stats': stats, 'features': feat_viz})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500


# # ─── Feature extraction only ───

# @app.route('/api/features', methods=['POST'])
# def extract_features_endpoint():
#     if 'image' not in request.files:
#         return jsonify({'error': 'No image'}), 400
#     file = request.files['image']
#     fname = f"tmp_{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
#     path = os.path.join(UPLOAD_FOLDER, fname)
#     file.save(path)
#     try:
#         img_arr = load_image(path)
#         return jsonify({'features': get_feature_vectors_for_viz(img_arr)})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500


# if __name__ == '__main__':
#     print("=" * 50)
#     print("  NeuroRetrieve Image Retrieval System")
#     print("  http://localhost:5000")
#     print("=" * 50)
#     app.run(debug=True, host='0.0.0.0', port=5000)


"""
NeuroRetrieve — Image Retrieval System Backend
Simplified Flask REST API
"""
import os
import uuid
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from PIL import Image

from features.extractors import extract, load_image
from database import ImageDatabase, compute_metrics

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
DB_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'db')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DB_FOLDER, exist_ok=True)

db = ImageDatabase()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/db/add', methods=['POST'])
def add_to_db():
    if 'files' not in request.files:
        return jsonify({'error': 'No files provided'}), 400

    label = request.form.get('label', 'unknown').strip().lower()
    added = []

    for file in request.files.getlist('files'):
        if file and '.' in file.filename:
            fname = f"{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
            save_path = os.path.join(DB_FOLDER, fname)
            file.save(save_path)
            
            img = Image.open(save_path).convert('RGB').resize((128, 128), Image.LANCZOS)
            img.save(save_path)
            
            db.add_image(save_path, label, fname)
            added.append(fname)

    return jsonify({'added': len(added), 'db_count': db.count()})

@app.route('/api/db/clear', methods=['POST'])
def clear_db():
    db.clear()
    return jsonify({'status': 'cleared', 'db_count': 0})

@app.route('/api/retrieve', methods=['POST'])
def retrieve():
    if 'query' not in request.files or db.count() == 0:
        return jsonify({'error': 'Missing query or empty DB'}), 400

    file = request.files['query']
    method = request.form.get('method', 'cnn')
    metric = request.form.get('metric', 'cosine')
    top_k = int(request.form.get('top_k', 10))
    query_label = request.form.get('query_label', '').strip().lower()

    fname = f"query_{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
    query_path = os.path.join(UPLOAD_FOLDER, fname)
    file.save(query_path)

    try:
        img_arr = load_image(query_path)
        query_feat = extract(img_arr, method)
        results = db.retrieve(query_feat, method, metric, top_k)

        # Metrics computation
        total_relevant = db.count_by_label(query_label) if query_label else 1
        metrics = compute_metrics(results, query_label, total_relevant)

        return jsonify({
            'query_url': f"/static/uploads/{fname}",
            'results': results,
            'metrics': metrics
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)