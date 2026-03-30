import os
import random
import torchvision
from PIL import Image
from database import ImageDatabase, compute_metrics
from features.extractors import load_image, extract

def setup_dataset_split(db, dataset_name='cifar', total_images=1000, split_ratio=0.8, save_dir='static/db'):
    """Loads dataset (CIFAR, MNIST, or EuroSAT), indexes 80%, and holds out 20% for queries."""
    os.makedirs(save_dir, exist_ok=True)
    
    if dataset_name.lower() == 'cifar':
        print("Downloading/Loading CIFAR-10 dataset...")
        dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
        classes = dataset.classes
        
    elif dataset_name.lower() in ['mnist', 'eurosat']:
        print(f"Loading local {dataset_name.upper()} dataset from static/db/{dataset_name.lower()}...")
        local_dir = os.path.join('static', 'db', dataset_name.lower())
        if not os.path.exists(local_dir):
            raise FileNotFoundError(f"{dataset_name.upper()} directory not found at {local_dir}. Please check your paths.")
        # ImageFolder automatically uses subfolder names as class labels
        dataset = torchvision.datasets.ImageFolder(root=local_dir)
        classes = dataset.classes
        
    else:
        raise ValueError("dataset_name must be 'cifar', 'mnist', or 'eurosat'")

    # Shuffle indices so we get a good mix of classes (crucial for local folder structure)
    indices = list(range(len(dataset)))
    random.seed(42) # Fixed seed ensures reproducibility across runs
    random.shuffle(indices)

    # Calculate splits
    db_size = int(total_images * split_ratio)
    query_size = total_images - db_size

    print(f"Indexing {db_size} images into the database...")
    for i in range(db_size):
        real_idx = indices[i]
        img_pil, label_idx = dataset[real_idx]
        label = classes[label_idx]
        filename = f"{dataset_name}_db_{i}_{label}.png"
        path = os.path.join(save_dir, filename)
        
        img_pil.save(path)
        db.add_image(path, label=label, filename=filename)
        
    print(f"Preparing {query_size} images for querying...")
    query_images = []
    for i in range(db_size, total_images):
        real_idx = indices[i]
        img_pil, label_idx = dataset[real_idx]
        label = classes[label_idx]
        query_images.append({'img': img_pil, 'label': label, 'idx': i})
        
    return query_images, classes

def main():
    db = ImageDatabase()
    db.clear() 
    
    # ==========================================
    # CONFIGURATION
    # ==========================================
    DATASET_TO_USE = 'cifar'  # Change to 'cifar', 'mnist', or 'eurosat'
    TOTAL_IMAGES = 1000         # Adjust scale as needed
    # ==========================================
    
    query_images, classes = setup_dataset_split(
        db, 
        dataset_name=DATASET_TO_USE, 
        total_images=TOTAL_IMAGES, 
        split_ratio=0.8
    )
    
    print(f"\nDatabase successfully populated with {db.count()} {DATASET_TO_USE.upper()} images.")
    print("Evaluating methods. This will take some time...\n")
    
    display_methods = ['LBP', 'NN', 'DNN', 'CNN', 'Color', 'novel', 'Hybrid']
    top_k = 10
    
    summary_results = []
    
    for method_name in display_methods:
        method_key = method_name.lower() 
        
        avg_precision = 0.0
        avg_recall = 0.0
        avg_map = 0.0
        num_queries = len(query_images)
        successful_queries = 0
        
        for q in query_images:
            query_label = q['label']
            query_filename = f"temp_query_{q['idx']}.png"
            temp_query_path = os.path.join('static', query_filename)
            
            try:
                q['img'].save(temp_query_path)
                img_arr = load_image(temp_query_path)
                
                # Extract and retrieve
                query_feat = extract(img_arr, method=method_key)
                results = db.retrieve(query_feat, method=method_key, top_k=top_k)
                total_relevant_in_db = db.count_by_label(query_label)
                
                # Compute metrics
                metrics = compute_metrics(results, query_label, total_relevant=total_relevant_in_db)
                
                avg_precision += metrics['precision']
                avg_recall += metrics['recall']
                avg_map += metrics['map']
                successful_queries += 1
                
            except Exception as e:
                # Silently skip methods that aren't implemented yet
                pass
            finally:
                if os.path.exists(temp_query_path):
                    os.remove(temp_query_path)
        
        if successful_queries > 0:
            summary_results.append({
                'method': method_name,
                'p_at_10': avg_precision / successful_queries,
                'r_at_10': avg_recall / successful_queries,
                'map': avg_map / successful_queries
            })
        else:
            summary_results.append({
                'method': method_name,
                'p_at_10': 0.0,
                'r_at_10': 0.0,
                'map': 0.0
            })

    print(f"{'Method':<15} {'P@10':<10} {'R@10':<10} {'mAP':<10}")
    print("-" * 46)
    for row in summary_results:
         print(f"{row['method']:<15} {row['p_at_10']:<10.4f} {row['r_at_10']:<10.4f} {row['map']:<10.4f}")

if __name__ == "__main__":
    main()