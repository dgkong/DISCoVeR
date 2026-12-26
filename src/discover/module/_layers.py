from typing import Literal

import torch.nn.functional as F
from torch import Tensor, nn

from ._constants import EPS

NormType = Literal["batch", "layer", "none"]


class MLP(nn.Module):
    """MLP with optional BatchNorm or LayerNorm and dropout in hidden layers."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        norm: NormType = "batch",
        dropout_rate: float = 0.0,
    ):
        super().__init__()

        dims = [in_dim, *hidden_dims, out_dim]
        layers: list[nn.Module] = []

        for hidden_in, hidden_out in zip(dims[:-2], dims[1:-1], strict=True):
            layers.append(nn.Linear(hidden_in, hidden_out))

            if norm == "batch":
                layers.append(nn.BatchNorm1d(hidden_out))
            elif norm == "layer":
                layers.append(nn.LayerNorm(hidden_out))
            elif norm != "none":
                raise ValueError(
                    f"norm must be 'batch', 'layer' or 'none', got {norm!r}."
                )

            layers.append(nn.ReLU())

            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class GaussianMLP(MLP):
    """MLP returning the location and positive scale of a diagonal Gaussian."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        norm: NormType = "batch",
        dropout_rate: float = 0.0,
    ):
        super().__init__(
            in_dim=in_dim,
            hidden_dims=hidden_dims,
            out_dim=2 * out_dim,
            norm=norm,
            dropout_rate=dropout_rate,
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        flat_x = x.reshape(-1, x.shape[-1])
        parameters = super().forward(flat_x)
        parameters = parameters.reshape(x.shape[:-1] + parameters.shape[-1:])

        loc, unconstrained_scale = parameters.chunk(2, dim=-1)
        scale = F.softplus(unconstrained_scale) + EPS
        return loc, scale
