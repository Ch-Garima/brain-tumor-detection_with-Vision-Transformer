import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
sys.path.append('src')
from patch_extractor import PatchExtractor, PatchEmbedding
import torch

# Path to dataset
yes_path = 'data/raw/brain_tumor_dataset/yes'
no_path = 'data/raw/brain_tumor_dataset/no'

# Get first image from each class
tumor_images = [f for f in os.listdir(yes_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
normal_images = [f for f in os.listdir(no_path) if f.endswith(('.jpg', '.jpeg', '.png'))]

tumor_img_path = os.path.join(yes_path, tumor_images[0])
normal_img_path = os.path.join(no_path, normal_images[0])

print(f"Tumor image: {tumor_img_path}")
print(f"Normal image: {normal_img_path}")

# Load images
tumor_img = cv2.imread(tumor_img_path)
tumor_img = cv2.cvtColor(tumor_img, cv2.COLOR_BGR2RGB)

normal_img = cv2.imread(normal_img_path)
normal_img = cv2.cvtColor(normal_img, cv2.COLOR_BGR2RGB)

print(f"\nOriginal sizes:")
print(f"Tumor: {tumor_img.shape}")
print(f"Normal: {normal_img.shape}")

# Resize to standard size
tumor_img = cv2.resize(tumor_img, (224, 224))
normal_img = cv2.resize(normal_img, (224, 224))

# Display both
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.imshow(tumor_img)
plt.title("Brain MRI WITH Tumor", fontsize=14, fontweight='bold')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(normal_img)
plt.title("Brain MRI WITHOUT Tumor", fontsize=14, fontweight='bold')
plt.axis('off')

plt.tight_layout()
plt.savefig('results/mri_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "="*60)
print("PATCH EXTRACTION DEMO")
print("="*60)

# Extract patches from tumor image
extractor = PatchExtractor(patch_size=16, stride=16)
patches, positions = extractor.extract_patches(tumor_img)

print(f"\n✓ Extracted {len(patches)} patches from tumor MRI")
print(f"✓ Each patch size: {patches[0].shape}")

# Visualize patches
extractor.visualize(tumor_img, max_patches=16)

# Convert to embeddings
print("\n" + "="*60)
print("CONVERTING PATCHES TO VECTORS (EMBEDDINGS)")
print("="*60)

img_tensor = torch.from_numpy(tumor_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0

embedder = PatchEmbedding(img_size=224, patch_size=16, embed_dim=768)
embeddings = embedder(img_tensor)

print(f"\n✓ Input image shape: {img_tensor.shape}")
print(f"✓ Output embeddings: {embeddings.shape}")
print(f"✓ Interpretation: {embeddings.shape[1]} patches, each is a {embeddings.shape[2]}-dim vector")

print("\n" + "="*60)
print("WHAT HAPPENS NEXT:")
print("="*60)
print("1. ✓ Image divided into 196 patches")
print("2. ✓ Each patch converted to 768-dim vector")
print("3. → Transformer will learn which vectors = tumor")
print("4. → Model predicts: Tumor or No Tumor")
print("="*60)

# Dataset statistics
total_tumor = len(tumor_images)
total_normal = len(normal_images)
total = total_tumor + total_normal

print(f"\n📊 DATASET STATISTICS:")
print(f"Images with tumor: {total_tumor}")
print(f"Images without tumor: {total_normal}")
print(f"Total images: {total}")
print(f"Class balance: {total_tumor/total*100:.1f}% tumor, {total_normal/total*100:.1f}% normal")
