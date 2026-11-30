from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch.distributions import MultivariateNormal

from irtorch.estimation_algorithms import MML, VAE
from irtorch.torch_modules.gaussian_mixture_model import GaussianMixtureModel

if TYPE_CHECKING:
    from irtorch.models.base_irt_model import BaseIRTModel
    from irtorch.quantile_mv_normal import QuantileMVNormal

logger = logging.getLogger("irtorch")

VALID_LATENT_DENSITY_METHODS = ("data", "encoder sampling", "qmvn", "gmm", "standard normal")


def cv_gaussian_mixture_model(
    data: torch.Tensor, cv_n_components: list[int]
) -> GaussianMixtureModel:
    """Select the number of GMM components via 5-fold cross-validation and fit on full data."""
    if len(cv_n_components) > 1:
        logger.info("Performing cross-validation for Gaussian Mixture Model components...")
        n_folds = 5
        average_log_likelihood = torch.zeros(len(cv_n_components))
        for comp_ind, components in enumerate(cv_n_components):
            log_likelihoods = torch.zeros(n_folds)
            data_chunks = data.chunk(n_folds)
            for i, data_val in enumerate(data_chunks):
                train_chunks = [x for j, x in enumerate(data_chunks) if j != i]
                data_train = torch.cat(train_chunks, dim=0)

                gmm = GaussianMixtureModel(n_components=components, n_features=data.shape[1])
                gmm.fit(data_train)
                log_likelihoods[i] = gmm(data_val)

            average_log_likelihood[comp_ind] = log_likelihoods.mean()

        optimal_n_components = cv_n_components[int(average_log_likelihood.argmax().item())]
        logger.info("Fitting Gaussian Mixture Model for latent variable density.")
        gmm = GaussianMixtureModel(n_components=optimal_n_components, n_features=data.shape[1])
    else:
        logger.info("Fitting Gaussian Mixture Model for latent variable density.")
        gmm = GaussianMixtureModel(n_components=cv_n_components[0], n_features=data.shape[1])

    gmm.fit(data)
    return gmm


@torch.no_grad()
def min_max_theta_for_integration(
    model: BaseIRTModel,
    theta: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retrieve min and max theta bounds (padded by one std) for latent space integration."""
    if theta is None:
        if model.algorithm is not None and model.algorithm.training_theta_scores is not None:
            theta = model.algorithm.training_theta_scores
            theta_min = theta.min(dim=0)[0]
            theta_max = theta.max(dim=0)[0]
            theta_stds = theta.std(dim=0)
        else:
            theta_min = torch.full((model.latent_variables,), -3)
            theta_max = torch.full((model.latent_variables,), 3)
            theta_stds = torch.ones(model.latent_variables)
    else:
        theta_min = theta.min(dim=0)[0]
        theta_max = theta.max(dim=0)[0]
        theta_stds = theta.std(dim=0)

    return theta_min - theta_stds, theta_max + theta_stds


def validate_latent_density_method(model: BaseIRTModel, latent_density_method: str) -> None:
    """Validate that the requested latent density approximation method is supported."""
    if latent_density_method not in VALID_LATENT_DENSITY_METHODS:
        raise ValueError(
            f"Invalid latent density method. Must be one of {list(VALID_LATENT_DENSITY_METHODS)}."
        )
    if latent_density_method == "encoder sampling" and not isinstance(model.algorithm, VAE):
        raise ValueError("Encoder sampling is only available for variational autoencoder models.")


def resolve_population_theta_scores(
    model: BaseIRTModel,
    population_data: torch.Tensor | None,
    ml_map_device: str,
    lbfgs_learning_rate: float,
) -> torch.Tensor:
    """Retrieve or estimate population theta scores for marginal integration."""
    if population_data is None:
        algorithm = model.algorithm
        if algorithm is not None and algorithm.training_theta_scores is not None:
            return algorithm.training_theta_scores
        if isinstance(algorithm, MML) and algorithm.covariance_matrix is not None:
            logger.info("Sampling from multivariate normal as population theta scores.")
            mvn = MultivariateNormal(
                torch.zeros(model.latent_variables), algorithm.covariance_matrix
            )
            return mvn.sample((4000,)).to(dtype=torch.float32)
        raise ValueError(
            "population_data must be provided when training theta scores are unavailable."
        )

    scores = model.latent_scores(
        population_data,
        theta_estimation="NN",
        device=ml_map_device,
        lbfgs_learning_rate=lbfgs_learning_rate,
        rescale=False,
    )
    return scores[0] if isinstance(scores, tuple) else scores


def build_trapezoidal_grid_and_weights(
    model: BaseIRTModel,
    latent_density_method: str,
    min_theta: torch.Tensor,
    max_theta: torch.Tensor,
    trapezoidal_segments: int,
    latent_density: GaussianMixtureModel | QuantileMVNormal | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a Cartesian trapezoidal integration grid and normalized density weights."""
    lin_spaces = [
        torch.linspace(min_theta[i], max_theta[i], trapezoidal_segments)
        for i in range(len(min_theta))
    ]
    theta_grid = torch.cartesian_prod(*lin_spaces).reshape(-1, len(lin_spaces))

    if latent_density_method == "standard normal":
        mvn = MultivariateNormal(
            torch.zeros(model.latent_variables, device=theta_grid.device),
            torch.eye(model.latent_variables, device=theta_grid.device),
        )
        weights = torch.exp(mvn.log_prob(theta_grid))
    else:
        if latent_density is None:
            raise RuntimeError("Latent density approximation has not been initialized.")
        weights = latent_density.pdf(theta_grid)

    weights = weights / weights.sum()
    return theta_grid, weights
