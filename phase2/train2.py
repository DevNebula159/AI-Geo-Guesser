import os
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset2 import S2GeoDataset
from model2 import GeoGuesserDualHeadViT

TRAIN_CSV = "../data/osv5m/train.csv"   
MASTER_CSV = "../data/osv5m/train.csv"  
IMAGES_DIR = "../data/osv5m/images/train/"          
PHASE1_CHECKPOINT = "../checkpoints/best_geoguesser_vit.pth"

class HaversineLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.R = 6371.0

    def forward(self, pred, target):
        pred_rad = pred * (math.pi / 180.0)
        target_rad = target * (math.pi / 180.0)

        lat1, lon1 = pred_rad[:, 0], pred_rad[:, 1]
        lat2, lon2 = target_rad[:, 0], target_rad[:, 1]

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = torch.sin(dlat / 2.0)**2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2.0)**2
        
        a = torch.clamp(a, 1e-7, 1.0 - 1e-7) 
        
        c = 2 * torch.asin(torch.sqrt(a))
        distance_km = self.R * c
        
        return torch.mean(distance_km)

def main():
    print("Setting up TRUE Spherical Phase 2 Training...")

    train_dataset = S2GeoDataset(
        metadata_path=TRAIN_CSV, 
        images_dir=IMAGES_DIR,
        master_class_csv=MASTER_CSV
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=16, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True
    )

    model = GeoGuesserDualHeadViT(num_classes=train_dataset.get_num_classes()).cuda()

    print(f"Force-loading Phase 1 weights from {PHASE1_CHECKPOINT}...")
    p1_checkpoint = torch.load(PHASE1_CHECKPOINT, map_location='cuda')
    p1_state = p1_checkpoint['state_dict'] if 'state_dict' in p1_checkpoint else p1_checkpoint
    
    model_state = model.state_dict()
    loaded_count = 0
    
    for my_key, my_tensor in model_state.items():
        if 'regressor' in my_key:
            continue 
            
        suffix = my_key.split('backbone.')[-1] if 'backbone.' in my_key else my_key.split('classifier.')[-1]
        
        for p1_key, p1_tensor in p1_state.items():
            if p1_key.endswith(suffix) and p1_tensor.shape == my_tensor.shape:
                model_state[my_key].copy_(p1_tensor)
                loaded_count += 1
                break
                
    model.load_state_dict(model_state, strict=False)
    print(f"SUCCESS: Forcibly injected {loaded_count} weight tensors.")

    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.backbone.encoder.layers[-1].parameters():
        param.requires_grad = True

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=0.05)

    criterion_class = nn.CrossEntropyLoss()
    criterion_regress = HaversineLoss() 

    scaler = torch.cuda.amp.GradScaler()

    epochs = 2 
    MAX_BATCHES = 50000 
    
    for epoch in range(epochs):
        model.train()
        
        for i, (images, class_labels, true_coords) in enumerate(train_loader):
            if i >= MAX_BATCHES:
                print(f"Reached {MAX_BATCHES} batches. Ending Epoch {epoch+1} early.")
                break
                
            images = images.cuda()
            class_labels = class_labels.cuda()
            true_coords = true_coords.to(device='cuda', dtype=torch.float32)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                pred_classes, pred_coords = model(images)
                loss_cls = criterion_class(pred_classes, class_labels)
                loss_reg = criterion_regress(pred_coords, true_coords)
                
                total_loss = loss_cls + (0.001 * loss_reg) 
            
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            if i % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Batch [{i}/{MAX_BATCHES}] "
                      f"Class Loss: {loss_cls.item():.4f} | Reg Loss (KM): {loss_reg.item():.2f}")
        
        torch.save(model.state_dict(), f"../checkpoints/phase2_epoch_{epoch+1}.pth")
        print(f"Epoch {epoch+1} saved.")

if __name__ == "__main__":
    main()