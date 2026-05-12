import torch
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast
import time
import os
import sys

from dataset import S2GeoDataset
from model import GeoGuesserViT, load_checkpoint

def main():
    if len(sys.argv) > 1:
        current_folder = sys.argv[1]
    else:
        current_folder = "00" 

    BASE_DIR = "../data/osv5m"
    METADATA_FILE = os.path.join(BASE_DIR, 'train.csv')
    
    IMAGES_DIR = os.path.join(BASE_DIR, 'images', 'train', current_folder) 
    
    CHECKPOINT_DIR = "../checkpoints"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    full_dataset = S2GeoDataset(metadata_path=METADATA_FILE, images_dir=IMAGES_DIR)

    train_size = int(0.99 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    print(f"Training Images: {len(train_dataset):,}")
    print(f"Validation Images: {len(val_dataset):,}\n")

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    num_classes = full_dataset.get_num_classes()
    model = GeoGuesserViT(num_classes=num_classes).cuda()

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scaler = GradScaler()

    checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_geoguesser_vit.pth")
    best_val_accuracy = 0.0 
    
    if os.path.exists(checkpoint_path):
        print("\nFound existing checkpoint! Resuming training...")
        load_checkpoint(checkpoint_path, model, optimizer)
        
        checkpoint_data = torch.load(checkpoint_path, map_location=torch.device('cpu'))
        best_val_accuracy = checkpoint_data.get('val_accuracy', 0.0)
        print(f"Restored previous best accuracy: {best_val_accuracy:.2f}%")
    else:
        print("No checkpoint found. Starting from a fresh brain.")

    EPOCHS = 1

    print("\nStarting Training Loop...")

    for epoch in range(EPOCHS):
        start_time = time.time()
        
        model.train()
        train_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.cuda(), labels.cuda()
            
            optimizer.zero_grad() 
            
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            
            if batch_idx % 100 == 0 and batch_idx != 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] | Batch {batch_idx}/{len(train_loader)} | Current Loss: {loss.item():.4f}")
                
        avg_train_loss = train_loss / len(train_loader)
        
        model.eval() 
        running_val_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.cuda(), labels.cuda()
                
                with autocast():
                    outputs = model(images)
                    v_loss = criterion(outputs, labels)
                    
                running_val_loss += v_loss.item()
                
                _, predicted = torch.max(outputs, 1)
                total_predictions += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
                
        val_loss = running_val_loss / len(val_loader)
        val_accuracy = (correct_predictions / total_predictions) * 100
        
        epoch_time = time.time() - start_time
        print(f"\n=== EPOCH {epoch+1} SUMMARY ({epoch_time:.0f} seconds) ===")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.2f}%")
        
        if (val_accuracy >= best_val_accuracy):
            print(f"Validation accuracy improved from {best_val_accuracy:.2f}% to {val_accuracy:.2f}%. Saving model...")
            best_val_accuracy = val_accuracy
        else:
            print(f"Validation accuracy decreased from {best_val_accuracy:.2f}% to {val_accuracy:.2f}%. Saving model...")
        
        checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_geoguesser_vit.pth")
        torch.save({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'val_accuracy': val_accuracy
        }, checkpoint_path)
        print("-" * 50)

if __name__ == '__main__':
    main()