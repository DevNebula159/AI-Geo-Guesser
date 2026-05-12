import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from dataset import S2GeoDataset
from model import GeoGuesserViT
from tqdm import tqdm

metadata_path = "../data/osv5m/test.csv"
train_csv_path = "../data/osv5m/train.csv"
base_test_dir = "../data/osv5m/images/test"
test_folders = ['00', '01', '02', '03', '04']

if __name__ == '__main__':
    
    print("setting up dataset and grabbing class map...")
    init_dataset = S2GeoDataset(metadata_path, f"{base_test_dir}/00", master_class_csv=train_csv_path)
    num_classes = init_dataset.get_num_classes()
    master_classes_list = init_dataset.unique_s2_cells

    print("waking up the brain...")
    model = GeoGuesserViT(num_classes=num_classes).cuda()
    checkpoint = torch.load("../checkpoints/best_geoguesser_vit.pth", map_location='cuda')
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    all_trues = []
    all_preds = []

    with torch.no_grad():
        for folder in test_folders:
            print(f"\nProcessing test folder {folder}...")

            test_dataset = S2GeoDataset(
                metadata_path, 
                f"{base_test_dir}/{folder}", 
                precomputed_classes=master_classes_list
            )
            
            test_loader = DataLoader(
                test_dataset, 
                batch_size=32, 
                shuffle=False,
                num_workers=4,
                pin_memory=True
            )

            for images, labels in tqdm(test_loader, desc=f"Testing {folder}"):
                images = images.cuda()
                outputs = model(images)
                _, preds = torch.max(outputs, 1)

                all_preds.extend(preds.cpu().tolist())
                all_trues.extend(labels.tolist())

    print("\n--- METRICS REPORT ---")
    report = classification_report(all_trues, all_preds, zero_division=0)
    print(report)