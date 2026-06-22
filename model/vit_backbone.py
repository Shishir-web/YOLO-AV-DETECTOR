import torch
import torch.nn as nn
from einops import rearrange


class PatchEmbedding(nn.Module):
    """
    Split image into patches and embed them.
    Input:  (B, 3, H, W)
    Output: (B, num_patches, embed_dim)
    """
    def __init__(self, img_size: int = 448, patch_size: int = 16,
                 in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.patch_size  = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.projection = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)                      # (B, D, H/P, W/P)
        x = rearrange(x, "b d h w -> b (h w) d")   # (B, N, D)
        return x


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int = 768, num_heads: int = 12,
                 dropout: float = 0.1):
        super().__init__()
        self.num_heads  = num_heads
        self.head_dim   = embed_dim // num_heads
        self.scale      = self.head_dim ** -0.5

        self.qkv        = nn.Linear(embed_dim, embed_dim * 3)
        self.proj       = nn.Linear(embed_dim, embed_dim)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H       = self.num_heads

        qkv = self.qkv(x).reshape(B, N, 3, H, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int = 768, num_heads: int = 12,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_dim    = int(embed_dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTBackbone(nn.Module):
    """
    Vision Transformer backbone for object detection.
    Outputs spatial feature tokens reshaped into a feature map.

    Input:  (B, 3, 448, 448)
    Output: (B, embed_dim, 28, 28)  — 28x28 feature map
    """
    def __init__(self,
                 img_size:   int   = 448,
                 patch_size: int   = 16,
                 embed_dim:  int   = 512,
                 num_heads:  int   = 8,
                 num_layers: int   = 6,
                 dropout:    float = 0.1):
        super().__init__()
        self.patch_size  = patch_size
        self.embed_dim   = embed_dim
        self.grid_size   = img_size // patch_size   # 28

        self.patch_embed = PatchEmbedding(
            img_size, patch_size, 3, embed_dim
        )
        num_patches      = self.grid_size ** 2

        # Learnable positional embeddings
        self.pos_embed   = nn.Parameter(
            torch.randn(1, num_patches, embed_dim) * 0.02
        )
        self.dropout     = nn.Dropout(dropout)

        self.blocks      = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm        = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B  = x.shape[0]
        x  = self.patch_embed(x)          # (B, N, D)
        x  = x + self.pos_embed
        x  = self.dropout(x)

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)                  # (B, N, D)

        # Reshape tokens → spatial feature map
        G  = self.grid_size
        x  = x.transpose(1, 2)           # (B, D, N)
        x  = x.reshape(B, self.embed_dim, G, G)   # (B, D, 28, 28)
        return x