import torch
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from model import get_model

# Config
device = torch.device("cuda")
MODEL_PATH = "isro_model.pth"
# Use a random image from your dataset to test
TEST_IMAGE = r"C:\Users\LENOVO\OneDrive\Desktop\space\ISRO_LULC_Project\data\EuroSATallBands\Forest\Forest_1.tif" 

# Class names in EuroSAT
classes = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

def run_demo():
    # 1. Load Model
    model = get_model(num_classes=10)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.to(device).eval()

    # 2. Load and Preprocess Image
    with rasterio.open(TEST_IMAGE) as src:
        img = src.read().astype(np.float32)
        # We'll use RGB bands (4, 3, 2) just for the display plot
        rgb_display = np.transpose(img[[3, 2, 1], :, :], (1, 2, 0)) 
        rgb_display = np.clip(rgb_display / 3000.0, 0, 1)

    # Prepare for model (all 13 bands)
    img_tensor = torch.from_numpy(np.clip(img / 3000.0, 0, 1)).unsqueeze(0).to(device)

    # 3. Predict
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        conf, pred = torch.max(probabilities, 1)

    # 4. Visual Output
    plt.imshow(rgb_display)
    plt.title(f"Prediction: {classes[pred.item()]} ({conf.item()*100:.2f}%)")
    plt.axis('off')
    plt.show()

if __name__ == '__main__':
    run_demo()