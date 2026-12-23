"""Model loading and inference for the CIFAR-100 Streamlit apps.

The architectures and feature extraction here must match the training notebooks
(CIFAR100_ML_vs_DL_Classification.ipynb / CIFAR100_Superclass_ML_vs_DL.ipynb).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps
from skimage.color import rgb2gray
from skimage.feature import hog

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Standard CIFAR-100 superclass -> member classes
COARSE_TO_FINE = {
    "aquatic_mammals": ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food_containers": ["bottle", "bowl", "can", "cup", "plate"],
    "fruit_and_vegetables": ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household_electrical_devices": ["clock", "keyboard", "lamp", "telephone", "television"],
    "household_furniture": ["bed", "chair", "couch", "table", "wardrobe"],
    "insects": ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large_carnivores": ["bear", "leopard", "lion", "tiger", "wolf"],
    "large_man-made_outdoor_things": ["bridge", "castle", "house", "road", "skyscraper"],
    "large_natural_outdoor_scenes": ["cloud", "forest", "mountain", "plain", "sea"],
    "large_omnivores_and_herbivores": ["camel", "cattle", "chimpanzee", "elephant", "kangaroo"],
    "medium_mammals": ["fox", "porcupine", "possum", "raccoon", "skunk"],
    "non-insect_invertebrates": ["crab", "lobster", "snail", "spider", "worm"],
    "people": ["baby", "boy", "girl", "man", "woman"],
    "reptiles": ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
    "small_mammals": ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
    "trees": ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "vehicles_1": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "vehicles_2": ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
}
FINE_TO_COARSE = {f: c for c, fs in COARSE_TO_FINE.items() for f in fs}


# ----------------------------------------------------------------------------
# Architectures (identical to the notebooks)
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_classes, hidden=(2048, 1024, 512), p=0.3):
        super().__init__()
        layers, d = [nn.Flatten()], 3 * 32 * 32
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def conv_bn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SimpleCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 64), conv_bn(64, 64), nn.MaxPool2d(2), nn.Dropout(0.1),
            conv_bn(64, 128), conv_bn(128, 128), nn.MaxPool2d(2), nn.Dropout(0.2),
            conv_bn(128, 256), conv_bn(256, 256), nn.MaxPool2d(2), nn.Dropout(0.3),
            conv_bn(256, 512),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(512, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def resnet18_cifar(n_classes):
    m = torchvision.models.resnet18(weights=None, num_classes=n_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


class Upsample224(nn.Module):
    """Undo CIFAR normalisation, apply ImageNet normalisation, upsample, run backbone.
    The cm/cs buffers are overwritten by the checkpoint's saved values when loading."""

    def __init__(self, backbone, size=224):
        super().__init__()
        self.backbone, self.size = backbone, size
        self.register_buffer("cm", torch.zeros(1, 3, 1, 1))
        self.register_buffer("cs", torch.ones(1, 3, 1, 1))
        self.register_buffer("im", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("is_", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x * self.cs + self.cm - self.im) / self.is_
        x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        return self.backbone(x)


def efficientnet_b0_cifar(n_classes):
    m = torchvision.models.efficientnet_b0(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, n_classes))
    return Upsample224(m)


ARCHS = {"mlp": MLP, "simple_cnn": SimpleCNN, "resnet18_cifar": resnet18_cifar,
         "efficientnet_b0_cifar": efficientnet_b0_cifar}


# ----------------------------------------------------------------------------
# Image preparation
# ----------------------------------------------------------------------------
def prepare_image(img: Image.Image, square_crop: bool = True) -> np.ndarray:
    """Any uploaded image -> 32x32x3 uint8, the size the models were trained on."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    if square_crop:
        w, h = img.size
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.array(img.resize((32, 32), Image.BICUBIC))


def hand_features(img, hog_params, color_bins=16):
    h = hog(rgb2gray(img), feature_vector=True, **hog_params)
    c = np.concatenate([np.histogram(img[..., ch], bins=color_bins, range=(0, 256), density=True)[0]
                        for ch in range(3)])
    return np.concatenate([h, c * 255]).astype(np.float32)


# ----------------------------------------------------------------------------
# Predictors: one common interface for torch and sklearn models
# ----------------------------------------------------------------------------
class TorchPredictor:
    has_proba = True

    def __init__(self, path):
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)  # only load files you trust
        self.model = ARCHS[ckpt["arch"]](ckpt["num_classes"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(DEVICE).eval()
        self.ckpt = ckpt
        self.name, self.class_names, self.label_level = ckpt["name"], list(ckpt["class_names"]), ckpt["label_level"]
        self.mean = torch.tensor(ckpt["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(ckpt["std"], dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def scores(self, imgs32):
        x = torch.from_numpy(np.stack(imgs32)).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        out = []
        for i in range(0, len(x), 64):
            out.append(self.model(x[i:i + 64].to(DEVICE)).float().softmax(1).cpu())
        return torch.cat(out).numpy()


_EMBEDDER = None


def get_embedder():
    """Frozen ImageNet EfficientNet-B0 (downloads weights once) for the hybrid model."""
    global _EMBEDDER
    if _EMBEDDER is None:
        m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier = nn.Identity()
        _EMBEDDER = Upsample224(m).to(DEVICE).eval()   # cm=0, cs=1 -> expects raw [0,1] input
    return _EMBEDDER


class SklearnPredictor:
    def __init__(self, path, feature_extractors):
        obj = joblib.load(path)
        self.model, self.feature_set = obj["model"], obj["feature_set"]
        self.name, self.class_names, self.label_level = obj["name"], list(obj["class_names"]), obj["label_level"]
        self.fx = feature_extractors
        self.has_proba = hasattr(self.model, "predict_proba")

    def features(self, imgs32):
        X = np.stack(imgs32)
        if self.feature_set == "pca":
            return self.fx["pca_pipe"].transform(X.reshape(len(X), -1).astype(np.float32) / 255.0)
        if self.feature_set == "hog":
            F_ = np.stack([hand_features(im, self.fx["hog_params"], self.fx.get("color_bins", 16)) for im in X])
            return self.fx["hog_scaler"].transform(F_)
        if self.feature_set == "efficientnet_b0_imagenet_embeddings":
            x = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
            with torch.no_grad():
                return get_embedder()(x.to(DEVICE)).float().cpu().numpy()
        raise ValueError(f"unknown feature set {self.feature_set}")

    def scores(self, imgs32):
        feats = self.features(imgs32)
        if self.has_proba:
            return self.model.predict_proba(feats)
        s = self.model.decision_function(feats)
        # turn decision scores into a ranking-friendly 0..1 scale (NOT calibrated probabilities)
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


# ----------------------------------------------------------------------------
# Model folder discovery
# ----------------------------------------------------------------------------
SKIP = {"feature_extractors.joblib", "best_deep_model.pt"}


def list_models(model_dir):
    """Return a DataFrame of available models: name, kind, path, test_top1, family."""
    model_dir = Path(model_dir)
    manifest = model_dir / "manifest.csv"
    if manifest.exists():
        df = pd.read_csv(manifest)
        df["path"] = [str(model_dir / Path(p).name) for p in df["path"]]
        df = df[[Path(p).exists() for p in df["path"]]]
    else:
        files = [p for p in sorted(model_dir.glob("*")) if p.suffix in (".pt", ".joblib") and p.name not in SKIP]
        df = pd.DataFrame(dict(model=[p.stem.replace("_", " ") for p in files],
                               kind=["torch" if p.suffix == ".pt" else "sklearn" for p in files],
                               path=[str(p) for p in files], test_top1=np.nan))
    if df.empty:
        return df
    df["family"] = np.where(df["kind"] == "torch", "Deep learning",
                            np.where(df["model"].str.contains("features \\+", regex=True), "Hybrid", "Classical ML"))
    return df.sort_values("test_top1", ascending=False, na_position="last").reset_index(drop=True)


def load_predictor(kind, path, model_dir):
    if kind == "torch":
        return TorchPredictor(path)
    fx = joblib.load(Path(model_dir) / "feature_extractors.joblib")
    return SklearnPredictor(path, fx)
