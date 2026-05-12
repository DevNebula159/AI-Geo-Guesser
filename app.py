import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import reverse_geocoder as rg
import s2sphere
import folium
import numpy as np
import json

from model2 import GeoGuesserDualHeadViT

CHECKPOINT_PATH = "./checkpoints/phase2_epoch_2.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"CRITICAL: Running inference on: {DEVICE.upper()}")
    
print("Booting up GeoGuessr AI...")
_ = rg.search([(31.5204, 74.3587)], mode = 1)

print("Loading S2 mapping...")
with open("s2_classes.json", "r") as f:
    unique_s2_cells = json.load(f)
idx_to_s2 = {idx: token for idx, token in enumerate(unique_s2_cells)}

def get_s2_center(token):
    cell_id = s2sphere.CellId.from_token(token)
    lat_lng = s2sphere.LatLng.from_point(cell_id.to_point())
    return lat_lng.lat().degrees, lat_lng.lng().degrees

print("Loading AI Model...")
model = GeoGuesserDualHeadViT(num_classes=len(unique_s2_cells), phase1_weights_path=None).to(DEVICE)
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
clean_state = {k.replace('module.', ''): v for k, v in checkpoint.items()}
model.load_state_dict(clean_state, strict=False)
model.eval()

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_location(img_n, img_e, img_s, img_w):
    images = [img for img in [img_n, img_e, img_s, img_w] if img is not None]
    
    if len(images) == 0:
        return "Please upload at least one image.", ""

    all_probs = []
    max_confidence_overall = -1.0
    best_coords = None
    
    with torch.no_grad():
        for pil_img in images:
            img_tensor = transform(pil_img.convert('RGB')).unsqueeze(0).to(DEVICE)
            
            with torch.cuda.amp.autocast():
                class_logits, pred_coords = model(img_tensor)
                
                probs = F.softmax(class_logits, dim=1)[0]
                all_probs.append(probs)
                
                img_max_conf = torch.max(probs).item()
                if img_max_conf > max_confidence_overall:
                    max_confidence_overall = img_max_conf
                    best_coords = pred_coords[0].cpu().numpy()
                    
    stacked_probs = torch.stack(all_probs)
    max_probs, _ = torch.max(stacked_probs, dim=0)
    normalized_probs = max_probs / torch.sum(max_probs)
    
    top5_probs, top5_class_ids = torch.topk(normalized_probs, 5)
    
    results_markdown = "### 🌍 Top 5 Predicted Regions\n\n"
    s2_centers = []
    
    for i in range(5):
        prob = top5_probs[i].item() * 100
        class_idx = top5_class_ids[i].item()
        s2_token = idx_to_s2[class_idx]
        
        cell_lat, cell_lon = get_s2_center(s2_token)
        s2_centers.append((cell_lat, cell_lon, prob))
        
        location_data = rg.search([(cell_lat, cell_lon)])[0]
        country = location_data['cc']
        region = location_data.get('admin1', 'Unknown Region')
        
        results_markdown += f"**{i+1}. {country} ({region})** - {prob:.1f}% Confidence\n\n"

    final_lat, final_lon = best_coords[0], best_coords[1]
    
    m = folium.Map(location=[final_lat, final_lon], zoom_start=3, tiles="CartoDB positron")
    
    for lat, lon, prob in s2_centers:
        folium.CircleMarker(
            location=[lat, lon],
            radius=15 + (prob / 5), 
            color="blue",
            fill=True,
            fill_opacity=0.3,
            tooltip=f"{prob:.1f}% Match"
        ).add_to(m)

    folium.Marker(
        location=[final_lat, final_lon],
        popup="Absolute Highest Confidence Coordinate",
        icon=folium.Icon(color="red", icon="crosshairs", prefix='fa')
    ).add_to(m)

    return results_markdown, m._repr_html_()

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌐GuessWhat: AI GeoGuessr")
    gr.Markdown("*Note: Uploading pictures of all 4 directions is highly recommended to get best results.*")
    
    with gr.Row():
        img_n = gr.Image(type="pil", label="North (Optional)")
        img_e = gr.Image(type="pil", label="East (Optional)")
        img_s = gr.Image(type="pil", label="South (Optional)")
        img_w = gr.Image(type="pil", label="West (Optional)")
        
    submit_btn = gr.Button("🔍 Predict Location", variant="primary")
    
    with gr.Row():
        with gr.Column(scale=1):
            text_output = gr.Markdown("")
        with gr.Column(scale=2):
            map_output = gr.HTML()

    submit_btn.click(
        fn=predict_location,
        inputs=[img_n, img_e, img_s, img_w],
        outputs=[text_output, map_output],
        show_progress="minimal"
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)