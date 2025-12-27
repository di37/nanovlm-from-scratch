import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

import torch, torch.nn as nn, torch.nn.functional as F

## TextEncoder with Attention
class TextEncoder(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        vocab_size,
        context_window,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context_window, embed_dim)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, toks):
        N, L = toks.shape
        position_emb_ids = torch.arange(L, device=toks.device).unsqueeze(0).expand(N, L)
        position_embedding_vectors = self.position_embedding(position_emb_ids)
        token_embedding_vectors = self.token_embedding(toks)
        x = token_embedding_vectors + position_embedding_vectors
        x = self.mha(x, x, x)[0]
        x = x[:, 0]
        x = self.projection(x)
        x = F.normalize(self.norm(x), dim=-1)
        return x

## TextEncoder without Attention
# class TextEncoder(nn.Module):
#   def __init__(self,embed_dim = EMBED_DIM, vocab_size = VOCAB_SIZE, context_window = 4):
#     super().__init__()
#     self.token_embedding =  nn.Embedding(vocab_size, embed_dim)
#     self.position_embedding = nn.Embedding(context_window,embed_dim)
#     self.projection = nn.Linear(embed_dim, embed_dim)
#     self.norm = nn.LayerNorm(embed_dim)

#   def forward(self, toks):
#     N, L = toks.shape
#     position_emb_ids = torch.arange(L, device = toks.device).unsqueeze(0).expand(N,L)
#     position_embedding_vectors = self.position_embedding(position_emb_ids)
#     token_embedding_vectors = self.token_embedding(toks)
#     x = x.mean(dim=1)
#     x = self.projection(x)
#     x = F.normalize(self.norm(x),dim=-1)
#     return x
