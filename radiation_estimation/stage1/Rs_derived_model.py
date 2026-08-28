"""Transformer models used by the two sequential Stage-1 estimators."""

from functools import partial

import torch
import torch.nn as nn


class DropPath(nn.Module):
    """Per-sample stochastic depth for residual branches."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, drop=0.0):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        batch_size, token_count, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch_size,
            token_count,
            3,
            self.num_heads,
            channels // self.num_heads,
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        attention = (query @ key.transpose(-2, -1)) * self.scale
        if mask is not None:
            attention = attention.masked_fill(mask[:, None, None, :] == 0, float("-inf"))
        attention = self.attn_drop(attention.softmax(dim=-1))
        x = (attention @ value).transpose(1, 2).reshape(
            batch_size, token_count, channels
        )
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x, mask=None):
        x = x + self.drop_path(self.attn(self.norm1(x), mask))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class _StationTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_activation,
        init_method,
        embed_dim=1024,
        num_heads=4,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.1,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        depth=2,
        norm_layer=partial(nn.LayerNorm, eps=1.0e-6),
    ):
        super().__init__()
        path_rates = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=path_rates[index],
                    norm_layer=norm_layer,
                )
                for index in range(depth)
            ]
        )
        self.input_embedding = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        output_layers = [
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1),
        ]
        if output_activation is not None:
            output_layers.append(output_activation)
        self.out_MLP = nn.Sequential(*output_layers)
        self._init_method = init_method
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if self._init_method == "xavier":
                nn.init.xavier_uniform_(module.weight)
            else:
                nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x_padded, mask):
        embedded = self.input_embedding(x_padded)
        for block in self.blocks:
            embedded = block(embedded, mask)
        return self.out_MLP(embedded[:, 0, :])


class self_attention_model(_StationTransformer):
    """Estimate hourly total radiation Rs from 17-dimensional station tokens."""

    def __init__(self, split_in=False, device=None, **kwargs):
        if split_in:
            raise ValueError("The reviewer package supports the all-feature input only.")
        super().__init__(
            input_dim=17,
            output_activation=None,
            init_method="xavier",
            **kwargs,
        )


class self_attention_model_Rdif(_StationTransformer):
    """Estimate diffuse fraction Kd from 18-dimensional station tokens."""

    def __init__(self, split_in=False, device=None, **kwargs):
        if split_in:
            raise ValueError("The reviewer package supports the all-feature input only.")
        super().__init__(
            input_dim=18,
            output_activation=nn.Sigmoid(),
            init_method="truncated_normal",
            **kwargs,
        )


__all__ = ["self_attention_model", "self_attention_model_Rdif"]
