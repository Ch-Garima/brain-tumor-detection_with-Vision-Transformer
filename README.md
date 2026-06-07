# 🧠 Brain Tumor Detection with Vision Transformer

Deep learning project using Vision Transformers (ViT) to detect brain tumors from MRI images.

## 📊 Results

- **Test Accuracy**: 74.07%
- **Model**: Vision Transformer (ViT)
- **Dataset**: Brain MRI Images (253 images)
- **Training Time**: ~4.4 minutes on Apple M3 Pro

## 🏗️ Architecture

### Vision Transformer
- **Patch Size**: 16x16 pixels
- **Embedding Dimension**: 512
- **Transformer Layers**: 6
- **Attention Heads**: 8
- **Parameters**: ~19.4M

The model divides each 224x224 MRI image into 196 patches (14×14 grid), converts each patch to a 512-dimensional vector, and processes them through transformer layers to classify:
- **Class 0**: No Tumor
- **Class 1**: Tumor Present

## 📁 Project Structure

brain-tumor-detection/
├── src/
│   ├── models.py           # Vision Transformer implementation
│   ├── data_loader.py      # Dataset loading and preprocessing
│   └── patch_extractor.py  # Patch extraction utilities
├── train.py                # Training script
├── predict.py              # Inference script
├── results/
│   ├── training_history.png
│   ├── confusion_matrix.png
│   └── training_report.txt
├── models/
│   └── best_model.pth      # Trained model weights
└── README.md

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/brain-tumor-detection.git
cd brain-tumor-detection

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt


##Download Dataset

# Install Kaggle API
pip install kaggle

# Configure Kaggle credentials (get from kaggle.com/settings)
# Place kaggle.json in ~/.kaggle/

# Download dataset
kaggle datasets download -d navoneel/brain-mri-images-for-brain-tumor-detection
unzip brain-mri-images-for-brain-tumor-detection.zip -d data/raw/


# Train the model
python train.py

# Training will take ~15-20 minutes on M1/M2/M3 Mac
# Or ~30-60 minutes on CPU

# Interactive prediction mode
python predict.py

# Or test on single image
python test_single.py

How It Works
1. Patch Extraction

Each MRI image is divided into small patches (16×16 pixels):

Original Image (224×224) → 196 patches (14×14 grid)

2. Patch Embeddings
Each patch is converted to a vector representation:

Patch (16×16×3) → Embedding Vector (512 dimensions)

3. Transformer Processing
Patches are processed through 6 transformer layers
Self-attention mechanism identifies important regions
Model learns which patterns indicate tumors
4. Classification
Final output: Probability of tumor presence

🛠️ Technologies Used
PyTorch: Deep learning framework
torchvision: Image transformations
NumPy: Numerical computations
Matplotlib: Visualization
scikit-learn: Data splitting and metrics

📊 Model Performance
Metric	Value
Test Accuracy	74.07%
Training Time	4.4 min
Parameters	19.4M
Model Size	~74 MB
🎯 Future Improvements
 Increase dataset size
 Data augmentation techniques
 Ensemble models
 Attention visualization
 Grad-CAM for interpretability
 Multi-class tumor classification


Requirements:
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
opencv-python>=4.8.0
Pillow>=10.0.0
tqdm>=4.65.0

License
This project is for educational purposes.

Acknowledgments
Dataset: Brain MRI Images for Brain Tumor Detection
Inspired by Vision Transformer (ViT) paper: An Image is Worth 16x16 Words

Author
Garima Chaturvedi - Ch-Garima


