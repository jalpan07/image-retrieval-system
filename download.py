# import os
# import numpy as np
# from PIL import Image
# import tensorflow as tf

# def save_dataset(name, images, labels, class_names, limit=100):
#     base_path = os.path.join('static', 'db', name)
#     counts = {i: 0 for i in range(len(class_names))}
#     for i in range(len(images)):
#         lbl = int(labels[i])
#         if counts[lbl] >= limit: continue
        
#         folder = os.path.join(base_path, str(class_names[lbl]))
#         os.makedirs(folder, exist_ok=True)
        
#         img = Image.fromarray(images[i])
#         img.save(os.path.join(folder, f"{name}_{i}.jpg"))
#         counts[lbl] += 1
#         if all(c >= limit for c in counts.values()): break
#     print(f"Saved {name} dataset.")

# # Download CIFAR-10
# (c_x, c_y), _ = tf.keras.datasets.cifar10.load_data()
# save_dataset('cifar10', c_x, c_y.flatten(), 
#              ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'])

# # Download MNIST
# (m_x, m_y), _ = tf.keras.datasets.mnist.load_data()
# save_dataset('mnist', m_x, m_y, [str(i) for i in range(10)])
import os
import torchvision
from PIL import Image

def save_eurosat_dataset(total_images=1000):
    name = 'eurosat'
    base_path = os.path.join('static', 'db', name)
    
    print(f"Downloading EuroSAT (Satellite) dataset...")
    # EuroSAT has 10 land-use classes
    dataset = torchvision.datasets.EuroSAT(root='./data', download=True)
    class_names = dataset.classes 
    
    # Automatically calculate the split (1000 total / 10 classes = 100 per class)
    limit_per_class = total_images // len(class_names)
    print(f"Saving exactly {limit_per_class} images for each of the {len(class_names)} classes...")
    
    counts = {i: 0 for i in range(len(class_names))}
    total_saved = 0
    
    for i in range(len(dataset)):
        img_pil, lbl = dataset[i]
        
        # Skip if we already have enough images for this specific class
        if counts[lbl] >= limit_per_class: 
            continue
            
        folder = os.path.join(base_path, str(class_names[lbl]))
        os.makedirs(folder, exist_ok=True)
        
        # Save the image
        img_pil.save(os.path.join(folder, f"{name}_{total_saved}.jpg"))
        counts[lbl] += 1
        total_saved += 1
        
        # Stop completely once we hit the total target
        if total_saved >= total_images: 
            break
            
    print(f"Success! Saved exactly {total_saved} perfectly balanced {name} images.")

# Run the script!
save_eurosat_dataset(total_images=1000)