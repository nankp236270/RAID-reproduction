"""DINOv2-small 特征提取。对应论文 §3.2 / 官方 `src/backbones.py: DINOv2Wrapper` 与 run_train_mvtec.py 的预处理。

两条预处理路径严格复刻官方（docs/01 Q16）：
- eval（模板与测试图，输入为原始分辨率图像）：bicubic+antialias 缩到 224 → ToTensor → Normalize → 双线性(align_corners=True)到 448；
- train（训练查询，输入为 256×256 的合成图）：ToTensor → Normalize → 双线性(align_corners=True)到 448（不经过 224）。

注意（阶段 0 任务 0.3 结论）：torch.hub 版 DINOv2 的位置编码插值带 interpolate_offset=0.1，HF 版为 0，
两者默认不等价（448 输入下 patch 余弦最小值 0.667）。官方代码用 hub，所以默认 source="hub"；
source="hf" 仅供无 GitHub 时备用，特征与官方有该系统性差异。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

_NORM = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
_RESIZE224 = transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)


class DinoV2Extractor:
    grid: int = 32
    dim: int = 384

    def __init__(self, model_name: str = "dinov2_vits14", source: str = "hub", device: str = "cpu",
                 threads: int | None = None):
        assert source in ("hub", "hf")
        self.model_name, self.source, self.device = model_name, source, device
        if threads is not None:  # 默认不改全局线程数，避免覆盖调用方（如测试、后台训练）的设置
            torch.set_num_threads(threads)
        if source == "hub":
            self.model = torch.hub.load("facebookresearch/dinov2", model_name).eval().to(device)
        else:
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained("facebook/dinov2-small").eval().to(device)

    def preprocess(self, img_uint8: np.ndarray, path: str = "eval") -> torch.Tensor:
        """uint8 [H,W,3] → [3,448,448]。"""
        assert path in ("eval", "train")
        if path == "eval":
            x = transforms.ToTensor()(_RESIZE224(Image.fromarray(img_uint8)))
        else:
            x = transforms.ToTensor()(Image.fromarray(img_uint8))
        x = _NORM(x).unsqueeze(0)
        x = F.interpolate(x, size=448, mode="bilinear", align_corners=True)
        return x.squeeze(0)

    @torch.inference_mode()
    def extract(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B,3,448,448] → (patch [B,1024,384], cls [B,384])；最后一层、LayerNorm 之后。"""
        x = x.to(self.device)
        if self.source == "hub":
            patch, cls = self.model.get_intermediate_layers(x, return_class_token=True)[0]
        else:
            h = self.model(pixel_values=x).last_hidden_state
            patch, cls = h[:, 1:], h[:, 0]
        return patch.float().cpu(), cls.float().cpu()

    def extract_images(self, imgs: list[np.ndarray], batch_size: int = 8, path: str = "eval"):
        ps, cs = [], []
        for i in range(0, len(imgs), batch_size):
            x = torch.stack([self.preprocess(im, path) for im in imgs[i:i + batch_size]])
            p, c = self.extract(x)
            ps.append(p)
            cs.append(c)
        return torch.cat(ps), torch.cat(cs)
