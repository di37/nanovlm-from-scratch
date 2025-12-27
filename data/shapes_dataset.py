import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

# Load configurations
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"

with open(CONFIG_DIR / "model_config.json", "r") as f:
    MODEL_CONFIG = json.load(f)
    IMG_SIZE = MODEL_CONFIG["img_size"]

with open(CONFIG_DIR / "data_config.json", "r") as f:
    DATA_CONFIG = json.load(f)
    COLORS = DATA_CONFIG["colors"]
    SHAPES = DATA_CONFIG["shapes"]
    POSITIONS = DATA_CONFIG["positions"]


class ShapesDataset(Dataset):
    def __init__(self, colors, shapes, positions):
        self.images = []
        self.captions = []

        for c in colors:
            for s in shapes:
                for p in positions:
                    img = self.generate_image(c, s, p)
                    cap = f"{c} {s} {p}"

                    self.images.append(
                        torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
                        / 255.0
                    )
                    self.captions.append(cap)

        self.vocab, self.word2idx = self.build_vocab(self.captions)

    @staticmethod
    def generate_image(color: str, shape: str, position: str, img_size: int = IMG_SIZE) -> Image.Image:
        img = Image.new("RGB", (img_size, img_size), "white")
        draw = ImageDraw.Draw(img)

        margin = 6
        draw_size = img_size - 2 * margin
        
        # Calculate coordinates independently
        x_start = margin
        y_start = margin

        if "right" in position:
            x_start += draw_size // 2
        elif "left" not in position and "center" not in position:
             # Default horizontal center if not specified (though POSITIONS covers this)
             pass 
        
        if "center" in position:
             x_start = margin + draw_size // 4
             y_start = margin + draw_size // 4
        
        if "bottom" in position:
            y_start += draw_size // 2

        # Define bounding box
        x0, y0 = x_start, y_start
        
        # Determine width/height based on position type
        # Simplification: assuming quadrant based mostly for 32x32
        w = draw_size // 2
        h = draw_size // 2
        
        # Adjust for center
        if position == "center":
             w = draw_size // 2
             h = draw_size // 2

        x1 = x0 + w
        y1 = y0 + h

        if shape == "square":
            draw.rectangle([x0, y0, x1, y1], fill=color, outline="black")
        elif shape == "circle":
            draw.ellipse([x0, y0, x1, y1], fill=color, outline="black")
        elif shape == "triangle":
            draw.polygon(
                [((x0 + x1) // 2, y0), (x0, y1), (x1, y1)], fill=color, outline="black"
            )
        return img

    def build_vocab(self, texts: list[str]) -> tuple[list[str], dict[str, int]]:
        words = sorted({w for t in texts for w in t.split()})
        vocab = ["[CLS]"] + words
        w2i = {w: i for i, w in enumerate(vocab)}
        return vocab, w2i

    def __len__(self) -> int:
        return len(self.images)

    def encode_text(self, text: str) -> torch.Tensor:
        toks = [self.word2idx["[CLS]"]] + [self.word2idx[w] for w in text.split()]
        return torch.tensor(toks, dtype=torch.long)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.encode_text(self.captions[idx])


if __name__ == "__main__":
    ds = ShapesDataset(colors=COLORS, shapes=SHAPES, positions=POSITIONS)
    print(f"Dataset size: {len(ds)}")
    img, cap = ds[0]
    print(f"Image shape: {img.shape}")
    print(f"Caption: {cap}")
