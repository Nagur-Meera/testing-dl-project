import pickle
import numpy as np
import torch
from models import LaneNet

class LaneDetectionInference:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print("\n" + "="*70)
        print("LANE DETECTION INFERENCE")
        print("="*70)
        print(f"Device: {self.device}")
        self.model = LaneNet(3, 1).to(self.device)
        self.model.load_state_dict(torch.load('model.pth', map_location=self.device))
        self.model.eval()
        print("Model loaded: model.pth")
    
    def predict_batch(self, images):
        predictions = []
        with torch.no_grad():
            for img in images:
                img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                img_tensor = img_tensor.unsqueeze(0).to(self.device)
                pred = self.model(img_tensor).squeeze().cpu().numpy()
                predictions.append(pred)
        return np.array(predictions)
    
    def test_on_dataset(self):
        print("\nLoading test data...")
        test_images_raw = pickle.load(open('full_CNN_train.p', 'rb'))
        test_labels_raw = pickle.load(open('full_CNN_labels.p', 'rb'))
        test_images = np.array(test_images_raw) if isinstance(test_images_raw, list) else test_images_raw
        test_labels = np.array(test_labels_raw) if isinstance(test_labels_raw, list) else test_labels_raw
        print(f"Test images: {test_images.shape}")
        print(f"Test labels: {test_labels.shape}")
        
        print("\nRunning inference on 1000 samples...")
        predictions = self.predict_batch(test_images[:1000])
        
        print(f"Predictions shape: {predictions.shape}")
        print(f"Prediction range: [{predictions.min():.4f}, {predictions.max():.4f}]")
        
        test_binary = (test_labels[:1000, :, :, 0] > 128).astype(np.uint8)
        pred_binary = (predictions > 0.5).astype(np.uint8)
        
        intersection = (test_binary * pred_binary).sum()
        union = ((test_binary + pred_binary) > 0).sum()
        iou = intersection / union if union > 0 else 0
        
        accuracy = (test_binary == pred_binary).mean()
        
        print(f"\nMetrics on 1000 samples:")
        print(f"  IoU Score: {iou:.4f}")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Intersection: {intersection}")
        print(f"  Union: {union}")
        
        print("\n" + "="*70)
        print("Inference complete!")

inference = LaneDetectionInference()
inference.test_on_dataset()
