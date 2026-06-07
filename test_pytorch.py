import torch
import torchvision
import numpy as np

print("✓ PyTorch version:", torch.__version__)
print("✓ Torchvision version:", torchvision.__version__)
print("✓ NumPy version:", np.__version__)

# Test tensor creation
x = torch.rand(3, 224, 224)
print(f"✓ Created tensor of shape: {x.shape}")

print("\n🎉 All installations successful!")
