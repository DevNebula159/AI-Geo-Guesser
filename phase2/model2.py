import torch
import torch.nn as nn
from torchvision.models import vit_b_16

class GeoGuesserDualHeadViT(nn.Module):
    def __init__(self, num_classes=1346, phase1_weights_path="../checkpoints/best_geoguesser_vit.pth"):
        super().__init__()
        
        self.backbone = vit_b_16(image_size=512)
        
        print(f"Loading Phase 1 weights from {phase1_weights_path}...")
        checkpoint = torch.load(phase1_weights_path, map_location='cuda')
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        
        self.backbone.load_state_dict(state_dict, strict=False)
        print("Phase 1 weights loaded successfully!")

        for param in self.backbone.parameters():
            param.requires_grad = False
            
        for param in self.backbone.encoder.layers[-1].parameters():
            param.requires_grad = True

        in_features = self.backbone.heads.head.in_features
        self.backbone.heads = nn.Identity()
        
        self.classifier = nn.Linear(in_features, num_classes)
        
        self.regressor = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        features = self.backbone(x)
        
        class_out = self.classifier(features)
        coord_out = self.regressor(features)
        
        return class_out, coord_out