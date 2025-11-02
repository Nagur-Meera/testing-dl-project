import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from models import LaneNet

class LaneDetectionTrainer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.history = {'train_loss': [], 'val_loss': []}
        print("\n" + "="*70)
        print("LANE DETECTION CNN - TRAINING")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Epochs: 50 | Batch: 128 | LR: 0.001")
        print("="*70)
    
    def load_data(self):
        print("\nLoading data...")
        train_images_raw = pickle.load(open('full_CNN_train.p', 'rb'))
        train_labels_raw = pickle.load(open('full_CNN_labels.p', 'rb'))
        train_images = np.array(train_images_raw) if isinstance(train_images_raw, list) else train_images_raw
        train_labels = np.array(train_labels_raw) if isinstance(train_labels_raw, list) else train_labels_raw
        print(f"Images: {train_images.shape}, Labels: {train_labels.shape}")
        
        X_train, X_val, y_train, y_val = train_test_split(train_images, train_labels, test_size=0.2, random_state=42)
        print(f"Train: {len(X_train)}, Val: {len(X_val)}")
        
        X_train = torch.from_numpy(X_train).permute(0, 3, 1, 2).float() / 255.0
        X_val = torch.from_numpy(X_val).permute(0, 3, 1, 2).float() / 255.0
        y_train = torch.from_numpy(y_train).permute(0, 3, 1, 2).float()
        y_val = torch.from_numpy(y_val).permute(0, 3, 1, 2).float()
        
        self.train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True, num_workers=0)
        self.val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=128, shuffle=False, num_workers=0)
        print(f"Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}")
    
    def build_model(self):
        print("\nBuilding model...")
        self.model = LaneNet(3, 1).to(self.device)
        params = self.model.count_parameters()
        print(f"Model parameters: {params:,}")
        self.optimizer = Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            loss = self.criterion(self.model(images), labels)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            if (batch_idx + 1) % 20 == 0:
                print(f"  Batch [{batch_idx+1}/{len(self.train_loader)}] Loss: {loss.item():.6f}")
        return total_loss / len(self.train_loader)
    
    def validate(self):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for images, labels in self.val_loader:
                total_loss += self.criterion(self.model(images.to(self.device)), labels.to(self.device)).item()
        return total_loss / len(self.val_loader)
    
    def train(self):
        print("\n" + "="*70)
        print("STARTING TRAINING")
        print("="*70)
        best_val_loss = float('inf')
        for epoch in range(50):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            print(f"Epoch [{epoch+1}/50] Train: {train_loss:.6f} | Val: {val_loss:.6f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'model.pth')
                print("  > Model saved!")
        print("="*70)
        print("Training complete!")

trainer = LaneDetectionTrainer()
trainer.load_data()
trainer.build_model()
trainer.train()
