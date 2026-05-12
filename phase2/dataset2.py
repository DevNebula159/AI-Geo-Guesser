import os
import torch
import pandas as pd
from PIL import Image
import s2sphere
from torch.utils.data import Dataset
from torchvision import transforms

def lat_lon_to_s2(lat, lon, level=5):
    lat_lng = s2sphere.LatLng.from_degrees(lat, lon)
    cell = s2sphere.CellId.from_lat_lng(lat_lng)
    return cell.parent(level).to_token()

class S2GeoDataset(Dataset):
    def __init__(self, metadata_path, images_dir, transform=None, master_class_csv=None, precomputed_classes=None):
        self.images_dir = images_dir
        
        self.transform = transform or transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        if precomputed_classes is not None:
            self.unique_s2_cells = precomputed_classes
            self.s2_to_class_id = {token: idx for idx, token in enumerate(self.unique_s2_cells)}
        else:
            map_csv = master_class_csv if master_class_csv else metadata_path
            print(f"Building class map from: {map_csv}")
            map_df = pd.read_csv(map_csv, usecols=['latitude', 'longitude'])
            map_df['s2_token'] = map_df.apply(lambda row: lat_lon_to_s2(row['latitude'], row['longitude']), axis=1)

            self.unique_s2_cells = sorted(map_df['s2_token'].unique().tolist())
            self.s2_to_class_id = {token: idx for idx, token in enumerate(self.unique_s2_cells)}
        
        self.df = pd.read_csv(metadata_path, usecols=['id', 'latitude', 'longitude'])
        self.df['filename'] = self.df['id'].astype(str) + '.jpg'
        self.df['s2_token'] = self.df.apply(lambda row: lat_lon_to_s2(row['latitude'], row['longitude']), axis=1)

        self.df = self.df[self.df['s2_token'].isin(self.unique_s2_cells)]
        self.df['class_id'] = self.df['s2_token'].map(self.s2_to_class_id)
        
        print("Scanning all subfolders for images...")
        self.image_paths = {}
        for root, dirs, files in os.walk(self.images_dir):
            for file in files:
                if file.endswith('.jpg'):
                    self.image_paths[file] = os.path.join(root, file)
                    
        self.df = self.df[self.df['filename'].isin(self.image_paths.keys())]
        print(f"Found {len(self.df)} matching images across subfolders.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        img_path = self.image_paths[row['filename']]
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        class_id = row['class_id']
        
        lat = float(row['latitude'])
        lon = float(row['longitude'])
        coords = torch.tensor([lat, lon], dtype=torch.float32)
        
        return image, torch.tensor(class_id, dtype=torch.long), coords
        
    def get_num_classes(self):
        return len(self.unique_s2_cells)