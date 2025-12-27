import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

def show_image(t, title=None):
    img = (t.permute(1,2,0).numpy()*255).astype(np.uint8)
    plt.figure(figsize=(2.2,2.2))
    plt.axis('off')
    if title: plt.title(title, fontsize=8)
    plt.imshow(img); plt.show()

def clip_loss(img_emb, txt_emb, temperature):
    logits = img_emb @ txt_emb.T / temperature
    targets = torch.arange(img_emb.size(0), device=img_emb.device)
    loss_i = F.cross_entropy(logits, targets)
    loss_t = F.cross_entropy(logits.T, targets)
    return (loss_i + loss_t) / 2.0

def topk_text_for_images(img_emb, txt_emb, val_caps, val_imgs, k=3, idxs=None):
    if idxs is None: idxs = np.random.choice(len(val_caps), size=1, replace=False)
    sims = (img_emb @ txt_emb.t()).softmax(dim=1)  # similarity as softmax
    for i in idxs:
        best = sims[i].topk(k).indices.tolist()
        print(f"\nImage {i} best captions:")
        for j in best:
            print("  -", val_caps[j])
        show_image(val_imgs[i].cpu())

def topk_images_for_text(img_emb, txt_emb, val_caps, val_imgs, k=3, idxs=None):
    if idxs is None: idxs = np.random.choice(len(val_caps), size=1, replace=False)
    sims = (txt_emb @ img_emb.t()).softmax(dim=1)
    for i in idxs:
        best = sims[i].topk(k).indices.tolist()
        print(f"\nText '{val_caps[i]}' best images:")
        for j in best:
            show_image(val_imgs[j].cpu(), title=f"match {val_caps[j]}")

def show_image(t, title=None):
    img = (t.permute(1,2,0).numpy()*255).astype(np.uint8)
    plt.figure(figsize=(2.2,2.2))
    plt.axis('off')
    if title: plt.title(title, fontsize=8)
    plt.imshow(img); plt.show()

# Function to visualize embeddings (simplified)
def plot_embedding(embedding, title):
    plt.figure(figsize=(8, 1))
    plt.imshow(embedding.reshape(1, -1), aspect='auto', cmap='viridis')
    plt.title(title)
    plt.axis('off')
    plt.show()