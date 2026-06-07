import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
from sklearn.model_selection import train_test_split

class BrainTumorDataset(Dataset):
    """
    Custom dataset for brain tumor MRI images
    Handles loading, preprocessing, and augmentation
    """
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        
        return image, label


def get_data_loaders(data_dir, batch_size=16, img_size=224, val_split=0.15, test_split=0.15):
    """
    Create train, validation, and test data loaders
    
    Args:
        data_dir: Path to brain_tumor_dataset folder
        batch_size: Number of images per batch
        img_size: Size to resize images to
        val_split: Fraction for validation
        test_split: Fraction for testing
    
    Returns:
        train_loader, val_loader, test_loader, class_names
    """
    
    # Get all image paths and labels
    image_paths = []
    labels = []
    class_names = ['no', 'yes']  # 0: no tumor, 1: tumor
    
    for label_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        
        for img_name in os.listdir(class_dir):
            if img_name.endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(class_dir, img_name)
                image_paths.append(img_path)
                labels.append(label_idx)
    
    # Convert to numpy arrays
    image_paths = np.array(image_paths)
    labels = np.array(labels)
    
    print(f"Total images: {len(image_paths)}")
    print(f"Class distribution: {np.bincount(labels)}")
    
    # Split data: train / temp
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths, labels, 
        test_size=(val_split + test_split),
        stratify=labels,
        random_state=42
    )
    
    # Split temp: validation / test
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size=(test_split / (val_split + test_split)),
        stratify=temp_labels,
        random_state=42
    )
    
    print(f"\nData split:")
    print(f"  Train: {len(train_paths)} images")
    print(f"  Val:   {len(val_paths)} images")
    print(f"  Test:  {len(test_paths)} images")
    
    # Define transforms
    # Training: with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Validation/Test: no augmentation
    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = BrainTumorDataset(train_paths, train_labels, train_transform)
    val_dataset = BrainTumorDataset(val_paths, val_labels, val_test_transform)
    test_dataset = BrainTumorDataset(test_paths, test_labels, val_test_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=2,  # Parallel loading
        pin_memory=True  # Faster data transfer
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, class_names


# Test the data loader
if __name__ == "__main__":
    data_dir = '../data/raw/brain_tumor_dataset'
    
    train_loader, val_loader, test_loader, class_names = get_data_loaders(
        data_dir, 
        batch_size=8,
        img_size=224
    )
    
    print(f"\n{'='*60}")
    print("DATA LOADER TEST")
    print(f"{'='*60}")
    
    # Get one batch
    images, labels = next(iter(train_loader))
    
    print(f"✓ Batch shape: {images.shape}")
    print(f"✓ Labels shape: {labels.shape}")
    print(f"✓ Image range: [{images.min():.2f}, {images.max():.2f}]")
    print(f"✓ Labels in batch: {labels.tolist()}")
    print(f"✓ Class names: {class_names}")
    
    print(f"\n{'='*60}")
    print("✓ Data pipeline ready for training!")
    print(f"{'='*60}")
