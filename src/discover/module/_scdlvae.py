from __future__ import annotations

from typing import Literal, get_args

import pyro
import pyro.distributions as dist
import torch
import torch.nn.functional as F
from pyro import poutine
from torch import Tensor, nn
from torch.distributions import Distribution

from ._base import (
    AdversarialInput,
    BaseDLVAE,
    DecoderType,
    DropoutScope,
    NormType,
)
from ._constants import EPS

AdversarialTransform = Literal["none", "log1p_cp10k", "relative", "hellinger"]
AdversarialUmiMode = Literal["depth", "nb_fisher"]


class NBSCDLVAE(BaseDLVAE):
    """scRNA-seq DLVAE with a negative binomial gene likelihood.

    With ``adversarial_input="reconstruction"``, the classifier input is the
    Z-decoded normalized expression p (sums to 1 over genes).
    ``adversarial_transform="log1p_cp10k"`` passes ``log1p(1e4 * p)`` instead, and
    ``"relative"`` passes ``n_genes * p``: each gene's expression relative to a
    uniform profile, with mean 1 per cell whatever the number of genes.
    ``"hellinger"`` passes ``sqrt(n_genes * p + EPS)``: Euclidean distance between
    two cells' inputs is then proportional to the Hellinger distance between their
    profiles, and every cell's input has (near) the same norm, ``sqrt(n_genes)``.

    With ``adversarial_umi_weighting``, each cell's entropy in the model-side
    adversarial term is multiplied by ``clip(sqrt(s / s_med), *adversarial_umi_clip)``
    divided by that quantity's mean, where s is the cell's observed library size.
    The median s_med and the mean are fixed from the training cells by
    ``fit_adversarial_cell_weights``, so a cell's weight depends only on its own s.
    ``adversarial_umi_power`` replaces the square root by another power of
    ``s / s_med`` (1.0 is linear in depth). The classifier's own loss and the
    likelihood are not weighted. While ``adversarial_umi_uniform`` is True (set by
    ``train(adversarial_umi_delay_epochs=...)``), every cell gets the weight of a
    cell at the median depth instead.

    ``adversarial_umi_mode="nb_fisher"`` instead weights each cell by its
    negative binomial Fisher information for the log mean, summed over genes,
    ``sum_g mu_g / (1 + mu_g / theta_g)`` with ``mu = s * p`` from the Z-only
    decoder and the learned inverse dispersion theta (both detached), divided by
    a running mean of that quantity. The running mean starts at the mean training
    library size and is updated only in the training objective. The power and
    clip are not used in this mode.
    """

    _INITIAL_INVERSE_DISPERSION = 10.0

    def __init__(
        self,
        in_dim: int,
        label_dims: list[int],
        hidden_dim: int = 128,
        num_layers: int = 2,
        norm: NormType = "batch",
        dropout_rate: float = 0.0,
        dropout_scope: DropoutScope = "all",
        log_variational: bool = True,
        latent_dim: int = 10,
        w_dim: int | None = None,
        recon_weight: float = 1.0,
        recon_weight_z: float = 1.0,
        z_kl_weight: float = 1.0,
        w_kl_weight: float = 1.0,
        adversarial_weight: float = 1.0,
        adversarial_input: AdversarialInput = "reconstruction",
        adversarial_transform: AdversarialTransform = "none",
        classifier_layers: int = 1,
        classifier_norm: NormType | None = None,
        classifier_spectral_norm: bool = False,
        classifier_label_smoothing: float = 0.0,
        adversarial_umi_weighting: bool = False,
        adversarial_umi_clip: tuple[float, float] = (0.3, 2.5),
        adversarial_umi_power: float = 0.5,
        adversarial_umi_mode: AdversarialUmiMode = "depth",
        adversarial_fisher_momentum: float = 0.95,
        learnable_prior: bool = False,
        covariate_dim: int = 0,
        decoder_type: DecoderType = "nonlinear",
    ):
        if adversarial_transform not in get_args(AdversarialTransform):
            raise ValueError(
                f"adversarial_transform must be one of {get_args(AdversarialTransform)}, "
                f"got {adversarial_transform!r}."
            )
        super().__init__(
            in_dim=in_dim,
            label_dims=label_dims,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            norm=norm,
            dropout_rate=dropout_rate,
            dropout_scope=dropout_scope,
            log_variational=log_variational,
            latent_dim=latent_dim,
            w_dim=w_dim,
            recon_weight=recon_weight,
            recon_weight_z=recon_weight_z,
            z_kl_weight=z_kl_weight,
            w_kl_weight=w_kl_weight,
            adversarial_weight=adversarial_weight,
            adversarial_input=adversarial_input,
            classifier_layers=classifier_layers,
            classifier_norm=classifier_norm,
            classifier_spectral_norm=classifier_spectral_norm,
            classifier_label_smoothing=classifier_label_smoothing,
            learnable_prior=learnable_prior,
            covariate_dim=covariate_dim,
            decoder_type=decoder_type,
        )
        self.adversarial_transform = adversarial_transform
        self.adversarial_umi_weighting = adversarial_umi_weighting
        self.adversarial_umi_clip = tuple(float(v) for v in adversarial_umi_clip)
        low, high = self.adversarial_umi_clip
        if not 0 < low <= high:
            raise ValueError(
                "adversarial_umi_clip must be (low, high) with 0 < low <= high, "
                f"got {adversarial_umi_clip!r}."
            )
        if adversarial_umi_mode not in get_args(AdversarialUmiMode):
            raise ValueError(
                f"adversarial_umi_mode must be one of {get_args(AdversarialUmiMode)}, "
                f"got {adversarial_umi_mode!r}."
            )
        if adversarial_umi_power <= 0:
            raise ValueError(
                f"adversarial_umi_power must be positive, got {adversarial_umi_power!r}."
            )
        if not 0 <= adversarial_fisher_momentum < 1:
            raise ValueError(
                "adversarial_fisher_momentum must be in [0, 1), "
                f"got {adversarial_fisher_momentum!r}."
            )
        self.adversarial_umi_power = float(adversarial_umi_power)
        self.adversarial_umi_mode = adversarial_umi_mode
        self.adversarial_umi_uniform = False
        self.adversarial_fisher_momentum = float(adversarial_fisher_momentum)
        if adversarial_umi_weighting and adversarial_umi_mode == "nb_fisher":
            # Registered only in this mode, so older state dicts still load.
            self.register_buffer("adversarial_fisher_mean", torch.tensor(float("nan")))
        if adversarial_umi_weighting:
            # Registered only when used, so a state dict saved without the
            # weighting still loads. NaN until fit_adversarial_cell_weights or
            # a loaded state fills them.
            self.register_buffer("adversarial_umi_median", torch.tensor(float("nan")))
            self.register_buffer(
                "adversarial_umi_weight_mean", torch.tensor(float("nan"))
            )
        initial_inverse_dispersion = torch.full(
            (self.in_dim,),
            self._INITIAL_INVERSE_DISPERSION,
        )
        self.inverse_dispersion = nn.Parameter(
            torch.log(torch.expm1(initial_inverse_dispersion))
        )

    def decode(
        self,
        z: Tensor,
        w: Tensor | None = None,
        batch_covariates: Tensor | None = None,
    ) -> Tensor:
        """Decode normalized expression from Z alone or from W and Z."""
        if w is None:
            return self._normalized_expression(self.decoder_z, z, batch_covariates)
        w_z = torch.cat((w, z), dim=-1)
        return self._normalized_expression(self.decoder, w_z, batch_covariates)

    def _adversarial_features(
        self,
        z: Tensor,
        batch_covariates: Tensor | None = None,
        *,
        decoded_z: Tensor | None = None,
    ) -> Tensor:
        features = super()._adversarial_features(
            z, batch_covariates, decoded_z=decoded_z
        )
        # The transforms describe expression, so they do not apply to a Z input.
        if self.adversarial_input != "reconstruction":
            return features
        if self.adversarial_transform == "log1p_cp10k":
            return torch.log1p(1e4 * features)
        if self.adversarial_transform == "relative":
            return features.shape[-1] * features
        if self.adversarial_transform == "hellinger":
            # EPS keeps the gradient finite where p underflows to 0.
            return torch.sqrt(features.shape[-1] * features + EPS)
        return features

    def _depth_power(self, relative_depth: Tensor) -> Tensor:
        # The default keeps sqrt, so earlier runs are reproduced exactly.
        if self.adversarial_umi_power == 0.5:
            return relative_depth.sqrt()
        return relative_depth.pow(self.adversarial_umi_power)

    def _clipped_sqrt_depth(self, library_size: Tensor) -> Tensor:
        low, high = self.adversarial_umi_clip
        return self._depth_power(library_size / self.adversarial_umi_median).clamp(
            low, high
        )

    def _nb_fisher_depth(self, library_size: Tensor, decoded_z: Tensor) -> Tensor:
        """Effective depth: sum over genes of mu / (1 + mu / theta), mu = s * p."""
        mean = library_size.unsqueeze(-1) * decoded_z.detach()
        inverse_dispersion = self._inverse_dispersion().detach().type_as(mean)
        return (mean / (1.0 + mean / inverse_dispersion)).sum(dim=-1)

    @property
    def adversarial_cell_weights_use_decoded_z(self) -> bool:
        return self.adversarial_umi_weighting and self.adversarial_umi_mode == "nb_fisher"

    @property
    def fits_adversarial_cell_weights(self) -> bool:
        return self.adversarial_umi_weighting

    def fit_adversarial_cell_weights(self, library_size: Tensor) -> None:
        """Fix the median library size and the mean weight from training cells."""
        if not self.adversarial_umi_weighting:
            return
        library_size = torch.as_tensor(library_size, dtype=torch.float64)
        library_size = library_size.reshape(-1).clamp_min(EPS).cpu()
        low, high = self.adversarial_umi_clip
        median = library_size.quantile(0.5).item()
        weight_mean = (
            self._depth_power(library_size / median).clamp(low, high).mean().item()
        )
        self.adversarial_umi_median.fill_(median)
        self.adversarial_umi_weight_mean.fill_(weight_mean)
        if self.adversarial_umi_mode == "nb_fisher":
            self.adversarial_fisher_mean.fill_(library_size.mean().item())

    def _adversarial_cell_weights(
        self,
        x: Tensor,
        *,
        decoded_z: Tensor | None = None,
        update: bool = False,
    ) -> Tensor | None:
        if not self.adversarial_umi_weighting:
            return None
        if torch.isnan(self.adversarial_umi_median):
            raise RuntimeError(
                "adversarial_umi_weighting needs fit_adversarial_cell_weights "
                "(done by train) before the adversarial term is evaluated."
            )
        library_size = self._observed_library_size(x).squeeze(-1)
        if self.adversarial_umi_mode == "nb_fisher":
            if decoded_z is None:
                raise RuntimeError(
                    'adversarial_umi_mode="nb_fisher" needs the Z-decoded profile.'
                )
            with torch.no_grad():
                effective_depth = self._nb_fisher_depth(library_size, decoded_z)
                if update and self.training:
                    momentum = self.adversarial_fisher_momentum
                    self.adversarial_fisher_mean.mul_(momentum).add_(
                        (1.0 - momentum) * effective_depth.mean()
                    )
                return effective_depth / self.adversarial_fisher_mean
        if self.adversarial_umi_uniform:
            library_size = self.adversarial_umi_median.expand_as(library_size)
        return self._clipped_sqrt_depth(library_size) / self.adversarial_umi_weight_mean

    def _observed_library_size(self, x: Tensor) -> Tensor:
        return x.sum(dim=-1, keepdim=True).clamp_min(EPS)

    def _inverse_dispersion(self) -> Tensor:
        return F.softplus(self.inverse_dispersion) + EPS

    def _normalized_expression(
        self,
        decoder: nn.Module,
        latent: Tensor,
        batch_covariates: Tensor | None = None,
    ) -> Tensor:
        logits = decoder(self._decoder_input(latent, batch_covariates))
        return torch.softmax(logits, dim=-1)

    def _negative_binomial_distribution(
        self,
        decoder: nn.Module,
        latent: Tensor,
        x: Tensor,
        batch_covariates: Tensor | None = None,
    ) -> tuple[Distribution, Tensor]:
        decoder_logits = decoder(self._decoder_input(latent, batch_covariates))
        log_normalized_expression = F.log_softmax(decoder_logits, dim=-1)
        normalized_expression = log_normalized_expression.exp()
        library_size = self._observed_library_size(x).type_as(decoder_logits)
        inverse_dispersion = self._inverse_dispersion().type_as(decoder_logits)
        nb_logits = (
            library_size.log() + log_normalized_expression - inverse_dispersion.log()
        )
        reconstruction_dist = dist.NegativeBinomial(
            total_count=inverse_dispersion,
            logits=nb_logits,
            validate_args=False,
        )
        return reconstruction_dist, normalized_expression

    def _reconstruct(
        self,
        w_z: Tensor,
        x: Tensor,
        batch_covariates: Tensor | None = None,
    ) -> Tensor:
        x_dist, normalized_expression = self._negative_binomial_distribution(
            self.decoder,
            w_z,
            x,
            batch_covariates,
        )
        with poutine.scale(scale=self.recon_weight):
            pyro.sample("rec_w", x_dist.to_event(1), obs=x)
        return normalized_expression

    def _reconstruct_z(
        self,
        z: Tensor,
        x: Tensor,
        batch_covariates: Tensor | None = None,
    ) -> Tensor:
        x_dist, normalized_expression = self._negative_binomial_distribution(
            self.decoder_z,
            z,
            x,
            batch_covariates,
        )
        with poutine.scale(scale=self.recon_weight_z):
            pyro.sample("rec_z", x_dist.to_event(1), obs=x)
        return normalized_expression

    def _reconstruction_distribution(
        self,
        decoder: nn.Module,
        latent: Tensor,
        x: Tensor,
        batch_covariates: Tensor | None = None,
    ) -> tuple[Distribution, Tensor]:
        x_dist, _ = self._negative_binomial_distribution(
            decoder,
            latent,
            x,
            batch_covariates,
        )
        return x_dist, x
