import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
from torch.utils.data import DataLoader

# Import your own classes
from dataset import EuroSATMS
from model import get_model

def plot_confusion_matrix(model, dataloader, class_names):
    model.eval()
    all_preds = []
    all_labels = []
    
    print("Generating predictions for the confusion matrix...")
    with torch.no_grad():
        for inputs, labels in dataloader:
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('LULC Classification Confusion Matrix')
    
    # Ensure the 'assets' folder exists or it will error
    import os
    if not os.path.exists('assets'):
        os.makedirs('assets')
        
    plt.savefig('assets/confusion_matrix.png')
    print("Success! Confusion matrix saved to assets/confusion_matrix.png")
    plt.show()

if __name__ == "__main__":
    # 1. Setup Data
    DATA_PATH = "data/EuroSATallBands"
    full_dataset = EuroSATMS(DATA_PATH)
    
    # Use a small test split (20%) to evaluate
    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    _, test_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size])
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 2. Setup Model
    model = get_model(num_classes=10)
    
    # 3. Load Weights (Make sure the filename matches your saved .pth file)
    model.load_state_dict(torch.load('isro_model.pth', map_location='cpu'))
    
    # 4. Run the function
    plot_confusion_matrix(model, test_loader, full_dataset.class_names)