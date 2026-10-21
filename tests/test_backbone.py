import numpy as np
import pytest
import torch
from PIL import Image

from raid_repro.data.mvtec import list_train
from raid_repro.features.backbone import DinoV2Extractor

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def ext():
    return DinoV2Extractor()


@pytest.fixture(scope="module")
def sample_img(data_root):
    return np.asarray(Image.open(list_train(data_root, "bottle")[0]).convert("RGB"))


def test_output_shapes(ext, sample_img):
    x = torch.stack([ext.preprocess(sample_img, "eval")] * 2)
    assert x.shape == (2, 3, 448, 448)
    p, c = ext.extract(x)
    assert p.shape == (2, 1024, 384) and c.shape == (2, 384)
    p2, c2 = ext.extract_images([sample_img] * 3, batch_size=2)
    assert p2.shape == (3, 1024, 384) and c2.shape == (3, 384)


def test_batch_matches_single(ext, sample_img):
    p, _ = ext.extract_images([sample_img] * 2, batch_size=2)
    p1, _ = ext.extract_images([sample_img], batch_size=1)
    assert (p[0] - p1[0]).abs().max() < 1e-4


def test_preprocess_eval_matches_official(ext, sample_img, official_root):
    from src.backbones import get_model
    off = get_model("dinov2_vits14", "cpu", smaller_edge_size=256)
    t, _ = off.prepare_image(sample_img)
    ref = torch.nn.functional.interpolate(t.unsqueeze(0), size=448, mode="bilinear", align_corners=True).squeeze(0)
    assert (ext.preprocess(sample_img, "eval") - ref).abs().max() < 1e-6


def test_preprocess_train_matches_official(ext, sample_img, official_root, data_root):
    from dataset.dataset_multiclass import MVTecDataset
    ds = MVTecDataset(instance_data_root=str(data_root), class_name="", resize=256, img_size=256, train=True,
                      classes=["bottle"])
    img256 = np.asarray(Image.fromarray(sample_img).resize((256, 256), Image.BICUBIC))
    t, _ = ds.transformer_compose(Image.fromarray(img256), None)
    ref = torch.nn.functional.interpolate(t.unsqueeze(0), size=448, mode="bilinear", align_corners=True).squeeze(0)
    assert (ext.preprocess(img256, "train") - ref).abs().max() < 1e-6


@pytest.mark.parity
def test_features_match_official(ext, sample_img, official_root):
    from src.backbones import get_model
    off = get_model("dinov2_vits14", "cpu", smaller_edge_size=256)
    t, _ = off.prepare_image(sample_img)
    x448 = torch.nn.functional.interpolate(t.unsqueeze(0), size=448, mode="bilinear", align_corners=True).squeeze(0)
    ref_patch, ref_cls = off.extract_features(x448)
    p, c = ext.extract(ext.preprocess(sample_img, "eval").unsqueeze(0))
    assert np.abs(p[0].numpy() - ref_patch).max() < 1e-4
    assert np.abs(c[0].numpy() - ref_cls[0]).max() < 1e-4
