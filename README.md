# Multispectral-LULC-Sentinel2 🛰️🌿

## 📌 Project Overview
An advanced Land Use and Land Cover (LULC) classification system using **Sentinel-2 Multispectral (13-band)** satellite imagery. While most AI models use only 3 RGB channels, this project utilizes the full spectral range (NIR, SWIR) to distinguish between complex terrain types.

## 📊 Performance
The model achieves high accuracy as shown in the confusion matrix below:
![Confusion Matrix](assets/confusion_matrix.png)

## 🛠️ Technical Stack
* **Architecture**: Modified ResNet50 (13-channel input)
* **Data**: EuroSAT Multispectral (.tif)
* **Library**: PyTorch, Rasterio, Scikit-learn

## 🚀 How to Run
1. Install requirements: `pip install -r requirement.txt`
2. Train the model: `python train.py`
3. Evaluate: `python evaluate.py`