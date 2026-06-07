import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt

class PatchExtractor:
    """Extract patches from images - the approach you asked about!"""
    
    def __init__(self, patch_size=16, stride=16):
        self.patch_size = patch_size
        self.stride = stride
    
    def extract_patches(self, image):
        """
        Divide image into small patches (pixels groups)
        
        Args:
            image: numpy array (H, W, C)
        Returns:
            patches: array of small image pieces
        """
        h, w, c = image.shape
        
        patches = []
        positions = []  # Track where each patch came from
        
        # Slide window across image
        y = 0
        while y + self.patch_size <= h:
            x = 0
            while x + self.patch_size <= w:
                # Extract patch
                patch = image[y:y+self.patch_size, x:x+self.patch_size, :]
                patches.append(patch)
                positions.append((y, x))
                
                x += self.stride
            y += self.stride
        
        return np.array(patches), positions
    
    def visualize(self, image, max_patches=16):
        """Show how image is divided into patches"""
        patches, positions = self.extract_patches(image)
        
        print(f"Image shape: {image.shape}")
        print(f"Total patches: {len(patches)}")
        print(f"Each patch shape: {patches[0].shape}")
        
        # Show original image with grid
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(image)
        plt.title("Original Image")
        
        # Draw grid lines
        h, w = image.shape[:2]
        for y in range(0, h, self.stride):
            plt.axhline(y, color='red', linewidth=0.5, alpha=0.5)
        for x in range(0, w, self.stride):
            plt.axvline(x, color='red', linewidth=0.5, alpha=0.5)
        
        # Show sample patches
        plt.subplot(1, 2, 2)
        num_show = min(max_patches, len(patches))
        grid_size = int(np.ceil(np.sqrt(num_show)))
        
        for i in range(num_show):
            plt.subplot(grid_size, grid_size, i+1)
            plt.imshow(patches[i])
            plt.axis('off')
            plt.title(f'P{i}', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('../results/patch_visualization.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        return patches


class PatchEmbedding(nn.Module):
    """Convert patches to vectors (embeddings) - THE KEY PART!"""
    
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # This converts each patch to a vector!
        # patch (16x16x3) -> vector (768 dimensions)
        self.projection = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
    
    def forward(self, x):
        """
        x: (batch, channels, height, width) e.g., (1, 3, 224, 224)
        output: (batch, num_patches, embed_dim) e.g., (1, 196, 768)
        
        Each of 196 patches becomes a 768-dim vector!
        """
        x = self.projection(x)  # (B, embed_dim, H//P, W//P)
        x = x.flatten(2)        # (B, embed_dim, n_patches)
        x = x.transpose(1, 2)   # (B, n_patches, embed_dim)
        return x


# Test the code
if __name__ == "__main__":
    # Create a sample image (or load your own)
    sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Extract patches
    extractor = PatchExtractor(patch_size=16, stride=16)
    patches, positions = extractor.extract_patches(sample_image)
    
    print(f"✓ Extracted {len(patches)} patches")
    print(f"✓ Each patch shape: {patches[0].shape}")
    
    # Show visualization
    extractor.visualize(sample_image)
    
    # Convert to embeddings
    img_tensor = torch.from_numpy(sample_image).permute(2, 0, 1).unsqueeze(0).float()
    
    embedder = PatchEmbedding(img_size=224, patch_size=16, embed_dim=768)
    embeddings = embedder(img_tensor)
    
    print(f"\n✓ Embeddings shape: {embeddings.shape}")
    print(f"✓ Each patch is now a {embeddings.shape[-1]}-dimensional vector!")
