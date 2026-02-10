import torch
import os
# Remove 'src.' because model.py is right next to this script!
from model import get_model 
from dataset import EuroSATMS
from torch.utils.data import DataLoader

# 1. Setup Data (You need this to run the confusion matrix!)
DATA_PATH = r"data/EuroSATallBands"
dataset = EuroSATMS(DATA_PATH)
# Use a small part of the data for the test_loader
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
_, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 2. Load Model
lulc_model = get_model(num_classes=10)
# Use the filename seen in your explorer: 'isro_model.pth'
lulc_model.load_state_dict(torch.load('isro_model.pth', map_location='cpu'))
lulc_model.eval()

print("✅ Model and Data loaded! Ready for Confusion Matrix.")