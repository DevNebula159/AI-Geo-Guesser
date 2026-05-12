import torch
from torch.utils.data import DataLoader
import reverse_geocoder as rg
import numpy as np
from tqdm import tqdm

from dataset2 import S2GeoDataset
from model2 import GeoGuesserDualHeadViT

TRAIN_CSV = "../data/osv5m/train.csv"
TEST_CSV = "../data/osv5m/test.csv"
IMAGES_DIR = "../data/osv5m/images/test/00/"
PHASE2_CHECKPOINT = "../checkpoints/phase2_epoch_2.pth"
BATCH_SIZE = 32

def haversine_distance_vectorized(preds, targets):
    R = 6371.0

    lat1, lon1 = np.radians(preds[:, 0]), np.radians(preds[:, 1])
    lat2, lon2 = np.radians(targets[:, 0]), np.radians(targets[:, 1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    return R * c

def main():
    print("Initializing Test Pipeline...")

    test_dataset = S2GeoDataset(
        metadata_path=TEST_CSV, 
        images_dir=IMAGES_DIR,
        master_class_csv=TRAIN_CSV
    )
    
    if len(test_dataset) == 0:
        print(f"\nCRITICAL ERROR: Found 0 images in {IMAGES_DIR}.")
        print("Please check images path. The script is aborting to prevent a crash.")
        return

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = GeoGuesserDualHeadViT(num_classes=1346).cuda()
    
    print(f"Loading fully integrated Phase 2 weights from {PHASE2_CHECKPOINT}...")
    checkpoint = torch.load(PHASE2_CHECKPOINT, map_location='cuda')
    clean_state = {k.replace('module.', ''): v for k, v in checkpoint.items()}
    model.load_state_dict(clean_state, strict=False)
            
    model.eval()

    all_pred_s2 = []
    all_true_s2 = []
    all_pred_coords = []
    all_true_coords = []

    print(f"Testing on {len(test_dataset)} images...")

    with torch.no_grad():
        for images, class_labels, true_coords in tqdm(test_loader, desc="GPU Inference"):
            images = images.cuda()
            class_labels = class_labels.cuda()

            with torch.cuda.amp.autocast():
                pred_classes, pred_coords = model(images)

            _, predicted_s2 = torch.max(pred_classes, 1)
            
            all_pred_s2.extend(predicted_s2.cpu().numpy())
            all_true_s2.extend(class_labels.cpu().numpy())
            
            all_pred_coords.append(pred_coords.cpu().numpy())
            all_true_coords.append(true_coords.numpy())

    all_pred_s2 = np.array(all_pred_s2)
    all_true_s2 = np.array(all_true_s2)
    all_pred_coords = np.vstack(all_pred_coords)
    all_true_coords = np.vstack(all_true_coords)

    print("\nCalculating final metrics...")
    
    s2_acc = (all_pred_s2 == all_true_s2).mean() * 100.0

    p_list = [tuple(x) for x in all_pred_coords]
    t_list = [tuple(x) for x in all_true_coords]

    p_results = rg.search(p_list)
    t_results = rg.search(t_list)

    correct_country = sum(1 for p, t in zip(p_results, t_results) if p['cc'] == t['cc'])
    country_acc = (correct_country / len(p_list)) * 100.0

    distance_errors = haversine_distance_vectorized(all_pred_coords, all_true_coords)
    median_dist = np.median(distance_errors)

    print("\n" + "="*30)
    print(f"TEST RESULTS ({len(p_list)} images)")
    print("="*30)
    print(f"S2 Cell Accuracy:      {s2_acc:.2f}%")
    print(f"Country-Level Accuracy: {country_acc:.2f}%")
    print(f"Median Distance Error:  {median_dist:.2f} km")
    print("="*30)

if __name__ == "__main__":
    main()