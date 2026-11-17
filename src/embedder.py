# src/embedder.py
# Turns images and text into L2-normalised embeddings with an open_clip model.
# Which model is used comes from the dataset config:
#   mri    -> BiomedCLIP (Microsoft), trained on biomedical image-text pairs
#   celeba -> OpenAI CLIP ViT-B/32, a general-purpose model
# Both produce 512-dimensional vectors, so the same vector(512) column fits either.
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image
import open_clip

from src.config import DatasetConfig, get_config


class ClipEmbedder:
    def __init__(self, cfg: DatasetConfig | None = None, device: str | None = None, num_workers: int = 4):
        self.cfg = cfg or get_config()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_workers = num_workers      # threads that open and preprocess images while the model runs
        # Load the model, its tokenizer and the image preprocessing transforms
        kwargs = {"pretrained": self.cfg.pretrained} if self.cfg.pretrained else {}
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(self.cfg.model_name, **kwargs)
        self.tokenizer = open_clip.get_tokenizer(self.cfg.model_name)
        self.model.to(self.device)
        self.model.eval()

    # ---- internals
    def _normalise(self, features):
        if features.shape[-1] != self.cfg.embed_dim:
            raise ValueError(
                f"{self.cfg.model_name} returned {features.shape[-1]}-d vectors, "
                f"but dataset '{self.cfg.name}' expects {self.cfg.embed_dim}."
            )
        return features / features.norm(dim=-1, keepdim=True)   # L2 normalisation -> cosine similarity

    def _load(self, path):
        with Image.open(path) as img:
            return self.preprocess(img.convert("RGB"))

    # ---- images
    def embed_batch(self, image_paths: list[str]) -> list[list[float]]:
        """Batch image embedding from file paths."""
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            tensors = list(pool.map(self._load, image_paths))
        return self._encode_images(tensors)

    def embed_pil_batch(self, images: list[Image.Image]) -> list[list[float]]:
        """Batch image embedding from PIL images (no temporary files needed)."""
        return self._encode_images([self.preprocess(im.convert("RGB")) for im in images])

    def embed_image(self, image_path: str) -> list[float]:
        """One image file -> embedding."""
        return self.embed_batch([image_path])[0]

    def embed_pil(self, image: Image.Image) -> list[float]:
        """One PIL image -> embedding."""
        return self.embed_pil_batch([image])[0]

    def _encode_images(self, tensors) -> list[list[float]]:
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            features = self._normalise(self.model.encode_image(batch))
        return features.cpu().numpy().tolist()

    # ---- text
    def embed_text(self, text: str) -> list[float]:
        """Text -> embedding in the same space as the images."""
        tokens = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            features = self._normalise(self.model.encode_text(tokens))
        return features.squeeze(0).cpu().numpy().tolist()


class BiomedClipEmbedder(ClipEmbedder):
    """Backwards-compatible name: the embedder of the MRI configuration."""
    def __init__(self, device: str | None = None):
        super().__init__(get_config("mri"), device)