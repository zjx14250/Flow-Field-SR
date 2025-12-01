import torch
from torch import nn
from einops import rearrange


class PhysicsAttentionIrregularMesh(nn.Module):
    """Slice-attend-deslice attention for irregular (AMR) token sequences.

    This module reduces the quadratic cost of self-attention by softly assigning
    ``N`` input tokens to ``G`` slices (``G << N``), attending among the slices,
    and mapping the result back to the original tokens.

    Args:
        dim (int): Input feature dimension for each token.
        heads (int): Number of attention heads. Default: 4.
        dim_head (int): Dimension of each attention head. Default: 64.
        dropout (float): Dropout probability applied to attention weights and the
            output projection. Default: 0.0.
        slice_num (int): Number of slices ``G`` controlling complexity ``O(N*G)``.
            Default: 32.

    Input:
        x (Tensor): Shape ``(B, N, dim)`` where ``B`` is batch size and ``N`` is
            the number of tokens in the irregular mesh.

    Output:
        Tensor: Shape ``(B, N, dim)`` after slice-level attention is mapped back
        to the token domain.
    """

    def __init__(self, dim, heads=4, dim_head=64, dropout=0.0, slice_num=32):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)

        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        nn.init.orthogonal_(self.in_project_slice.weight)

        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        b, _, _ = x.shape

        # (1) Slice: soft-assign tokens to G slices
        fx_mid = rearrange(self.in_project_fx(x), 'b n (h d) -> b h n d', h=self.heads)
        x_mid = rearrange(self.in_project_x(x), 'b n (h d) -> b h n d', h=self.heads)

        slice_weights = self.softmax(self.in_project_slice(x_mid) / self.temperature)  # (b, h, n, g)
        slice_norm = slice_weights.sum(dim=2).clamp(min=1e-5).unsqueeze(-1)  # (b, h, g, 1)
        slice_token = torch.einsum('b h n d, b h n g -> b h g d', fx_mid, slice_weights)
        slice_token = slice_token / slice_norm

        # (2) Attend: standard MHA over slice tokens
        q = self.to_q(slice_token)
        k = self.to_k(slice_token)
        v = self.to_v(slice_token)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.softmax(dots))
        out_slice_token = torch.matmul(attn, v)

        # (3) Deslice: map slice representations back to tokens
        out_x = torch.einsum('b h g d, b h n g -> b h n d', out_slice_token, slice_weights)
        out_x = rearrange(out_x, 'b h n d -> b n (h d)')
        return self.to_out(out_x)
