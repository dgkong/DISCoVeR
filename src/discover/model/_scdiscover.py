from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from anndata import AnnData

from ..module import NBSCDLVAE
from ..module._scdlvae import AdversarialTransform, AdversarialUmiMode

from ._base import (
    AdversarialInput,
    BaseDiscover,
    DecoderType,
    DropoutScope,
    NormType,
)

GeneLikelihood = Literal["nb"]


class SCDiscover(BaseDiscover):
    """Negative binomial RNA DLVAE with nonlinear or linear-logit decoders.

    Set ``decoder_type="linear"`` to learn linear logits in both reconstruction
    heads. The likelihood uses each cell's observed library size and gene-specific
    inverse dispersion. Input data should be raw gene counts; by default, the
    encoder receives their log1p transform.
    """

    _registry_key = "_scdiscover"
    _module_classes = {
        "nb": NBSCDLVAE,
    }
    _likelihood_param = "gene_likelihood"

    def __init__(
        self,
        adata: AnnData,
        *,
        gene_likelihood: GeneLikelihood = "nb",
        hidden_dim: int = 128,
        num_layers: int = 1,
        norm: NormType = "batch",
        dropout_rate: float = 0.0,
        dropout_scope: DropoutScope = "all",
        log_variational: bool = True,
        latent_dim: int = 10,
        w_dim: int | None = None,
        recon_weight: float = 0.8,
        recon_weight_z: float = 0.2,
        z_kl_weight: float = 1e-2,
        w_kl_weight: float = 1e-2,
        adversarial_weight: float = 100.0,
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
        learnable_prior: bool = False,
        decoder_type: DecoderType = "nonlinear",
    ):
        if w_dim is None:
            w_dim = latent_dim

        self._initialize(
            adata,
            likelihood=gene_likelihood,
            init_params={
                "gene_likelihood": gene_likelihood,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "norm": norm,
                "dropout_rate": dropout_rate,
                "dropout_scope": dropout_scope,
                "log_variational": log_variational,
                "latent_dim": latent_dim,
                "w_dim": w_dim,
                "recon_weight": recon_weight,
                "recon_weight_z": recon_weight_z,
                "z_kl_weight": z_kl_weight,
                "w_kl_weight": w_kl_weight,
                "adversarial_weight": adversarial_weight,
                "adversarial_input": adversarial_input,
                "adversarial_transform": adversarial_transform,
                "classifier_layers": classifier_layers,
                "classifier_norm": classifier_norm,
                "classifier_spectral_norm": classifier_spectral_norm,
                "classifier_label_smoothing": classifier_label_smoothing,
                "adversarial_umi_weighting": adversarial_umi_weighting,
                "adversarial_umi_clip": list(adversarial_umi_clip),
                "adversarial_umi_power": adversarial_umi_power,
                "adversarial_umi_mode": adversarial_umi_mode,
                "learnable_prior": learnable_prior,
                "decoder_type": decoder_type,
            },
        )

    def _get_module_init_params(self) -> dict:
        module_init_params = super()._get_module_init_params()
        for name in (
            "adversarial_transform",
            "classifier_norm",
            "classifier_spectral_norm",
            "classifier_label_smoothing",
            "adversarial_umi_weighting",
            "adversarial_umi_clip",
        ):
            module_init_params[name] = self.init_params[name]
        # Absent from checkpoints saved before these options existed.
        for name, default in (
            ("adversarial_umi_power", 0.5),
            ("adversarial_umi_mode", "depth"),
        ):
            module_init_params[name] = self.init_params.get(name, default)
        return module_init_params

    def get_normalized_expression(
        self,
        adata: AnnData | None = None,
        *,
        indices: Sequence[int] | Sequence[bool] | np.ndarray | None = None,
        z_only: bool = False,
        use_posterior_mean: bool = True,
        n_samples: int = 1,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Return decoder-normalized expression for selected observations.

        The output is the softmax of the decoder logits. Observed library sizes
        and gene-specific inverse dispersion are used only to construct the
        negative binomial likelihood. By default, posterior-mean latents are
        decoded. Set ``use_posterior_mean=False`` to average posterior draws.
        """
        return self._decode_posterior(
            adata,
            indices=indices,
            z_only=z_only,
            use_posterior_mean=use_posterior_mean,
            n_samples=n_samples,
            batch_size=batch_size,
        )
