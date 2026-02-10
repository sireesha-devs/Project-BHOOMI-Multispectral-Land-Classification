import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import EuroSATMS
from model import get_model

# 1. Wrap EVERYTHING in this block
if __name__ == '__main__':
    # Config
    device = torch.device("cuda")
    DATA_PATH = r"data/EuroSATallBands"

    # Loaders
    dataset = EuroSATMS(DATA_PATH)
    # Keeping num_workers=2 is fine now that we have the main block
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)

    print(f"Success! Found {len(dataset)} images for training.")
    print(f"Starting training on {torch.cuda.get_device_name(0)}...")

    # Model, Loss, Optimizer
    model = get_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 2. Training Loop
    for epoch in range(5):
        epoch_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/5], Step [{i}], Loss: {loss.item():.4f}")

        print(f"Epoch {epoch+1} Complete. Average Loss: {epoch_loss/len(train_loader):.4f}")

    # 3. Save the model
    torch.save(model.state_dict(), "isro_model.pth")
    print("Training complete. Model saved as isro_model.pth")