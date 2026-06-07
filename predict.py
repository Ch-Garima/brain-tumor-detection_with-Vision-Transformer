import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

sys.path.append('src')
from models import VisionTransformer

class BrainTumorPredictor:
    """Class to load model and make predictions"""
    
    def __init__(self, model_path='models/best_model.pth', device=None):
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = VisionTransformer(
            img_size=224,
            patch_size=16,
            num_classes=2,
            embed_dim=512,
            depth=6,
            num_heads=8
        )
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✓ Model loaded from {model_path}")
        print(f"✓ Best validation accuracy: {checkpoint['val_acc']:.2f}%")
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.class_names = ['No Tumor', 'Tumor']
    
    def predict_image(self, image_path):
        """Predict single image"""
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        original_image = np.array(image)
        
        # Transform for model
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = self.class_names[predicted.item()]
        confidence_score = confidence.item() * 100
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence_score,
            'probabilities': probabilities.cpu().numpy()[0],
            'original_image': original_image
        }
    
    def visualize_prediction(self, image_path, save_path=None):
        """Visualize prediction with details"""
        result = self.predict_image(image_path)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Display image
        ax1.imshow(result['original_image'])
        ax1.axis('off')
        ax1.set_title(f"MRI Scan\n{os.path.basename(image_path)}", 
                     fontsize=14, fontweight='bold')
        
        # Add prediction text on image
        color = 'red' if result['predicted_class'] == 'Tumor' else 'green'
        ax1.text(10, 30, f"Prediction: {result['predicted_class']}", 
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.8),
                fontsize=12, color='white', fontweight='bold')
        ax1.text(10, 60, f"Confidence: {result['confidence']:.1f}%", 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontsize=11, color='black')
        
        # Probability bar chart
        probs = result['probabilities']
        colors = ['green', 'red']
        bars = ax2.barh(self.class_names, probs * 100, color=colors, alpha=0.7)
        
        # Add percentage labels
        for i, (bar, prob) in enumerate(zip(bars, probs)):
            ax2.text(prob * 100 + 2, i, f'{prob*100:.1f}%', 
                    va='center', fontweight='bold', fontsize=11)
        
        ax2.set_xlabel('Probability (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Class Probabilities', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 105)
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        
        plt.show()
        
        return result
    
    def batch_predict(self, image_folder, save_results=True):
        """Predict on multiple images"""
        results = []
        
        image_files = [f for f in os.listdir(image_folder) 
                      if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"\nPredicting on {len(image_files)} images...")
        
        for img_file in image_files:
            img_path = os.path.join(image_folder, img_file)
            result = self.predict_image(img_path)
            result['filename'] = img_file
            results.append(result)
            
            print(f"  {img_file}: {result['predicted_class']} "
                  f"({result['confidence']:.1f}%)")
        
        if save_results:
            # Create summary visualization
            self._visualize_batch_results(results, image_folder)
        
        return results
    
    def _visualize_batch_results(self, results, folder_path):
        """Visualize batch prediction results"""
        num_images = len(results)
        cols = 4
        rows = (num_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(16, 4*rows))
        axes = axes.flatten() if num_images > 1 else [axes]
        
        for idx, result in enumerate(results):
            img_path = os.path.join(folder_path, result['filename'])
            img = Image.open(img_path)
            
            axes[idx].imshow(img)
            axes[idx].axis('off')
            
            color = 'red' if result['predicted_class'] == 'Tumor' else 'green'
            title = f"{result['predicted_class']}\n{result['confidence']:.1f}%"
            axes[idx].set_title(title, fontsize=10, fontweight='bold', 
                               color=color)
        
        # Hide extra subplots
        for idx in range(num_images, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('results/batch_predictions.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ Batch visualization saved to results/batch_predictions.png")


def main():
    print("="*70)
    print("🧠 BRAIN TUMOR DETECTION - PREDICTION")
    print("="*70)
    
    # Initialize predictor
    predictor = BrainTumorPredictor()
    
    print("\n" + "="*70)
    print("PREDICTION OPTIONS")
    print("="*70)
    print("1. Test on a single image")
    print("2. Test on tumor images (data/raw/brain_tumor_dataset/yes)")
    print("3. Test on normal images (data/raw/brain_tumor_dataset/no)")
    print("4. Custom image path")
    print("="*70)
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == '1':
        # Single image test
        tumor_dir = 'data/raw/brain_tumor_dataset/yes'
        sample_image = os.path.join(tumor_dir, os.listdir(tumor_dir)[0])
        
        print(f"\nTesting on: {sample_image}")
        result = predictor.visualize_prediction(
            sample_image, 
            save_path='results/single_prediction.png'
        )
        
        print("\n" + "="*70)
        print("PREDICTION RESULT")
        print("="*70)
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"Probabilities:")
        for class_name, prob in zip(predictor.class_names, result['probabilities']):
            print(f"  {class_name}: {prob*100:.2f}%")
    
    elif choice == '2':
        # Test on tumor images
        tumor_dir = 'data/raw/brain_tumor_dataset/yes'
        print(f"\nTesting on tumor images from: {tumor_dir}")
        
        # Show first 8 images
        tumor_images = os.listdir(tumor_dir)[:8]
        temp_dir = 'temp_test'
        os.makedirs(temp_dir, exist_ok=True)
        
        for img in tumor_images:
            os.system(f'cp "{os.path.join(tumor_dir, img)}" {temp_dir}/')
        
        predictor.batch_predict(temp_dir)
        
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir)
    
    elif choice == '3':
        # Test on normal images
        normal_dir = 'data/raw/brain_tumor_dataset/no'
        print(f"\nTesting on normal images from: {normal_dir}")
        
        # Show first 8 images
        normal_images = os.listdir(normal_dir)[:8]
        temp_dir = 'temp_test'
        os.makedirs(temp_dir, exist_ok=True)
        
        for img in normal_images:
            os.system(f'cp "{os.path.join(normal_dir, img)}" {temp_dir}/')
        
        predictor.batch_predict(temp_dir)
        
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir)
    
    elif choice == '4':
        # Custom path
        custom_path = input("\nEnter full path to image: ").strip()
        
        if os.path.exists(custom_path):
            result = predictor.visualize_prediction(
                custom_path,
                save_path='results/custom_prediction.png'
            )
            print(f"\n✓ Prediction: {result['predicted_class']} "
                  f"({result['confidence']:.1f}%)")
        else:
            print(f"❌ File not found: {custom_path}")
    
    else:
        print("Invalid choice!")
    
    print("\n✓ Prediction complete!")


if __name__ == "__main__":
    main()
