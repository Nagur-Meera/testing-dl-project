"""
Data Visualization Module for Lane Detection CNN
================================================

This module provides functions to visualize training images and ground truth labels.
It helps understand the dataset composition and quality before training.

Author: Lane Detection Project
Date: November 3, 2025
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec


class DataVisualizer:
    """Visualize lane detection dataset"""
    
    def __init__(self, train_images_path, train_labels_path):
        """
        Initialize the data visualizer
        
        Args:
            train_images_path (str): Path to full_CNN_train.p
            train_labels_path (str): Path to full_CNN_labels.p
        """
        print("Loading data files...")
        train_images_raw = pickle.load(open(train_images_path, 'rb'))
        train_labels_raw = pickle.load(open(train_labels_path, 'rb'))
        
        # Convert to numpy arrays if loaded as lists
        self.train_images = np.array(train_images_raw) if isinstance(train_images_raw, list) else train_images_raw
        self.train_labels = np.array(train_labels_raw) if isinstance(train_labels_raw, list) else train_labels_raw
        
        print(f"✓ Images loaded: {self.train_images.shape}")
        print(f"✓ Labels loaded: {self.train_labels.shape}")
    
    def print_dataset_info(self):
        """Print detailed dataset information"""
        print("\n" + "="*70)
        print("DATASET INFORMATION")
        print("="*70)
        
        print("\n=== TRAINING IMAGES ===")
        print(f"Shape:           {self.train_images.shape}")
        print(f"Data Type:       {self.train_images.dtype}")
        print(f"Min Value:       {self.train_images.min():.2f}")
        print(f"Max Value:       {self.train_images.max():.2f}")
        print(f"Mean Value:      {self.train_images.mean():.2f}")
        print(f"Std Dev:         {self.train_images.std():.2f}")
        print(f"Memory:          {self.train_images.nbytes / (1024**3):.2f} GB")
        
        print("\n=== TRAINING LABELS ===")
        print(f"Shape:           {self.train_labels.shape}")
        print(f"Data Type:       {self.train_labels.dtype}")
        print(f"Min Value:       {self.train_labels.min():.2f}")
        print(f"Max Value:       {self.train_labels.max():.2f}")
        print(f"Mean Value:      {self.train_labels.mean():.2f}")
        print(f"Std Dev:         {self.train_labels.std():.2f}")
        print(f"Memory:          {self.train_labels.nbytes / (1024**2):.2f} MB")
        
        print("\n=== DATASET SUMMARY ===")
        print(f"Total Samples:   {len(self.train_images)}")
        print(f"Image Shape:     {self.train_images[0].shape} (H×W×C)")
        print(f"Label Shape:     {self.train_labels[0].shape} (H×W×C)")
        
        # Calculate lane percentage
        lane_pixels = np.sum(self.train_labels > 0.5) / self.train_labels.size * 100
        print(f"Lane Pixels:     {lane_pixels:.2f}%")
        print(f"Background:      {100-lane_pixels:.2f}%")
        
        print("="*70)
    
    def visualize_samples(self, num_samples=6, figsize=(14, 10)):
        """
        Visualize random samples with their labels
        
        Args:
            num_samples (int): Number of samples to display
            figsize (tuple): Figure size
        """
        print(f"\nVisualizing {num_samples} random samples...")
        
        # Select random indices
        indices = np.random.choice(len(self.train_images), num_samples, replace=False)
        
        fig, axes = plt.subplots(num_samples, 2, figsize=figsize)
        fig.suptitle('Lane Detection Dataset: Images and Labels', fontsize=16, fontweight='bold')
        
        for idx, sample_num in enumerate(indices):
            # Get image and label
            img = self.train_images[sample_num]
            label = self.train_labels[sample_num]
            
            # Convert for display
            if img.dtype == np.float32:
                img_display = np.clip(img, 0, 255).astype(np.uint8)
            else:
                img_display = img
            
            if label.dtype == np.float32:
                label_display = (label * 255).astype(np.uint8)
            else:
                label_display = label
            
            # Display image
            axes[idx, 0].imshow(img_display)
            axes[idx, 0].set_title(f'Sample {sample_num}: Input Image\nShape: {img.shape}')
            axes[idx, 0].axis('off')
            
            # Display label
            if label_display.shape[2] == 1:
                axes[idx, 1].imshow(label_display[:, :, 0], cmap='gray')
            else:
                axes[idx, 1].imshow(label_display)
            axes[idx, 1].set_title(f'Sample {sample_num}: Lane Mask\nShape: {label.shape}')
            axes[idx, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('dataset_visualization.png', dpi=100, bbox_inches='tight')
        print("✓ Saved: dataset_visualization.png")
        plt.close()
    
    def plot_pixel_distributions(self, figsize=(14, 5)):
        """
        Plot pixel value distributions for images and labels
        
        Args:
            figsize (tuple): Figure size
        """
        print("\nGenerating pixel distribution plots...")
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Image distribution
        axes[0].hist(self.train_images.flatten(), bins=100, alpha=0.7, color='blue', edgecolor='black')
        axes[0].set_xlabel('Pixel Value')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Training Images - Pixel Value Distribution')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_yscale('log')
        
        # Label distribution
        axes[1].hist(self.train_labels.flatten(), bins=100, alpha=0.7, color='red', edgecolor='black')
        axes[1].set_xlabel('Pixel Value')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Labels - Pixel Value Distribution')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_yscale('log')
        
        plt.tight_layout()
        plt.savefig('pixel_distributions.png', dpi=100, bbox_inches='tight')
        print("✓ Saved: pixel_distributions.png")
        plt.close()
    
    def plot_channel_analysis(self, figsize=(14, 5)):
        """
        Plot per-channel statistics for RGB images
        
        Args:
            figsize (tuple): Figure size
        """
        print("\nAnalyzing image channels...")
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        channel_names = ['Red', 'Green', 'Blue']
        colors = ['red', 'green', 'blue']
        
        for ch in range(3):
            channel_data = self.train_images[:, :, :, ch]
            axes[ch].hist(channel_data.flatten(), bins=100, alpha=0.7, 
                         color=colors[ch], edgecolor='black')
            axes[ch].set_xlabel('Pixel Value')
            axes[ch].set_ylabel('Frequency')
            axes[ch].set_title(f'Channel {ch}: {channel_names[ch]}\n'
                             f'Mean: {channel_data.mean():.2f}, '
                             f'Std: {channel_data.std():.2f}')
            axes[ch].grid(True, alpha=0.3)
            axes[ch].set_yscale('log')
        
        plt.tight_layout()
        plt.savefig('channel_analysis.png', dpi=100, bbox_inches='tight')
        print("✓ Saved: channel_analysis.png")
        plt.close()
    
    def compare_lane_and_background(self, figsize=(12, 6)):
        """
        Compare lane pixels vs background pixels
        
        Args:
            figsize (tuple): Figure size
        """
        print("\nComparing lane vs background pixels...")
        
        # Get lane and background masks
        lane_mask = self.train_labels[:, :, :, 0] > 128
        bg_mask = self.train_labels[:, :, :, 0] <= 128
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        channel_names = ['Red', 'Green', 'Blue']
        
        for ch in range(3):
            # Extract pixels from images for lane and background
            lane_pixels = self.train_images[lane_mask, ch]
            bg_pixels = self.train_images[bg_mask, ch]
            
            axes[ch].hist(lane_pixels.flatten(), bins=50, 
                         alpha=0.6, label='Lane', color='green', edgecolor='black')
            axes[ch].hist(bg_pixels.flatten(), bins=50, 
                         alpha=0.6, label='Background', color='orange', edgecolor='black')
            axes[ch].set_xlabel('Pixel Value')
            axes[ch].set_ylabel('Frequency')
            axes[ch].set_title(f'{channel_names[ch]} Channel Distribution')
            axes[ch].legend()
            axes[ch].grid(True, alpha=0.3)
            axes[ch].set_yscale('log')
        
        plt.tight_layout()
        plt.savefig('lane_vs_background.png', dpi=100, bbox_inches='tight')
        print("✓ Saved: lane_vs_background.png")
        plt.close()


def main():
    """Main function to run data visualization"""
    print("\n" + "="*70)
    print("LANE DETECTION DATASET VISUALIZATION")
    print("="*70)
    
    try:
        # Initialize visualizer
        viz = DataVisualizer('full_CNN_train.p', 'full_CNN_labels.p')
        
        # Print dataset info
        viz.print_dataset_info()
        
        # Create visualizations
        print("\nGenerating visualizations...")
        viz.visualize_samples(num_samples=6)
        viz.plot_pixel_distributions()
        viz.plot_channel_analysis()
        viz.compare_lane_and_background()
        
        print("\n" + "="*70)
        print("✓ ALL VISUALIZATIONS COMPLETE")
        print("="*70)
        print("\nGenerated files:")
        print("  • dataset_visualization.png")
        print("  • pixel_distributions.png")
        print("  • channel_analysis.png")
        print("  • lane_vs_background.png")
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
