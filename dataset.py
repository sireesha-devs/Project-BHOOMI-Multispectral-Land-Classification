import torch
from torch.utils.data import Dataset
import rasterio
import numpy as np
import os
from glob import glob

class EuroSATMS(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        # Use '**' with recursive=True to find all .tif files no matter how deep they are
        self.file_list = glob(os.path.join(root_dir, "**", "*.tif*"), recursive=True)
        
        # Filter out any accidental directories caught by the glob
        self.file_list = [f for f in self.file_list if os.path.isfile(f)]

        print(f"DEBUG: Root Directory: {root_dir}")
        print(f"DEBUG: Found {len(self.file_list)} images.")

        if len(self.file_list) == 0:
            # Check if the path exists at all
            if not os.path.exists(root_dir):
                print(f"❌ CRITICAL: The path '{root_dir}' does not exist!")
            else:
                print(f"📂 Folders found in root: {os.listdir(root_dir)}")
            raise FileNotFoundError("Check your DATA_PATH in train.py!")

        # Logic to get class names from subfolders
        # This assumes images are in folders like 'Forest', 'Industrial', etc.
        self.class_names = sorted(list(set([os.path.basename(os.path.dirname(f)) for f in self.file_list])))
        self.label_map = {name: i for i, name in enumerate(self.class_names)}

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path = self.file_list[idx]
        label = self.label_map[os.path.basename(os.path.dirname(img_path))]
        
        with rasterio.open(img_path) as src:
            img = src.read().astype(np.float32)
        
        img = np.clip(img / 3000.0, 0, 1) 
        return torch.from_numpy(img), label