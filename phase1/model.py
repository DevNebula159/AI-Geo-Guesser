import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class GeoGuesserViT(nn.Module):
    def __init__(self, num_classes):
        super(GeoGuesserViT, self).__init__()
        
        print("Downloading standard 224x224 ViT weights...")
        base_model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        
        print("Initializing custom 512x512 ViT architecture...")
        self.vit = models.vit_b_16(image_size=512, num_classes=num_classes)
        
        print("Stretching pre-trained positional embeddings for 512x512...")
        state_dict = base_model.state_dict()
        
        pos_embed = state_dict['encoder.pos_embedding'] 
        class_token_pos = pos_embed[:, 0:1, :] 
        patch_pos = pos_embed[:, 1:, :]        
        
        patch_pos_2d = patch_pos.reshape(1, 14, 14, 768).permute(0, 3, 1, 2)
        
        patch_pos_512 = F.interpolate(patch_pos_2d, size=(32, 32), mode='bicubic', align_corners=False)
        
        patch_pos_512 = patch_pos_512.permute(0, 2, 3, 1).reshape(1, 1024, 768)
        
        new_pos_embed = torch.cat((class_token_pos, patch_pos_512), dim=1)
        
        state_dict['encoder.pos_embedding'] = new_pos_embed
        
        del state_dict['heads.head.weight']
        del state_dict['heads.head.bias']
        
        self.vit.load_state_dict(state_dict, strict=False)

    def forward(self, x):
        return self.vit(x)

def save_checkpoint(state, filename="checkpoint.pth.tar"):
    print(f"=> Saving checkpoint to {filename}")
    torch.save(state, filename)

def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    print(f"=> Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cuda'))
    model.load_state_dict(checkpoint['state_dict'])
    
    if optimizer and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        
    print(f"Checkpoint loaded. Resuming from epoch {checkpoint.get('epoch', 'Unknown')}")
    return checkpoint.get('epoch', 0)