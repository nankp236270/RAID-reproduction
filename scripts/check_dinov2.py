"""对比 torch.hub 与 HF 两种 DINOv2-small 加载方式的 patch 特征（阶段0 任务 0.3）。"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

img_path = sys.argv[1] if len(sys.argv) > 1 else "data/mvtec_ad/bottle/train/good/000.png"
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
x = tf(Image.open(img_path).convert("RGB")).unsqueeze(0)
x = F.interpolate(x, size=448, mode="bilinear", align_corners=True)

hf = AutoModel.from_pretrained("facebook/dinov2-small").eval()
with torch.no_grad():
    h = hf(pixel_values=x).last_hidden_state
hf_cls, hf_patch = h[:, 0], h[:, 1:]
print("HF patch", tuple(hf_patch.shape))
try:
    hub = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    print("hub params(M)", sum(p.numel() for p in hub.parameters()) / 1e6)
    with torch.no_grad():
        patch, cls = hub.get_intermediate_layers(x, return_class_token=True)[0]
    cos = F.cosine_similarity(patch, hf_patch, dim=-1)
    print(f"patch cos min={cos.min():.6f} mean={cos.mean():.6f}")
    print(f"cls cos={F.cosine_similarity(cls, hf_cls).item():.6f}")
    print("hub 与 HF 等价" if cos.min() > 0.999 else "hub 与 HF 不等价")
except Exception as e:  # noqa: BLE001
    print("torch.hub 不可用:", repr(e)[:300])
