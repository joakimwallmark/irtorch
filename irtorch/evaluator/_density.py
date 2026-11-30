from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch.distributions import MultivariateNormal

from irtorch.estimation_algorithms import MML, VAE
from irtorch.quantile_mv_normal import QuantileMVNormal
from irtorch.torch_modules.gaussian_mixture_model import GaussianMixtureModel

if TYPE_CHECKING:
    from irtorch.evaluator.evaluator import Evaluator

logger = logging.getLogger("irtorch")


@torch.no_grad()
def approximate_latent_density(
    evaluator: Evaluator,
    theta_scores: torch.Tensor,
    approximation: str = "qmvn",
    cv_n_components: list[int] | None = None,
) -> None:
    """Approximate the latent space density using QMVN or cross-validated GMM."""
    if approximation == "gmm":
        cv_n_components = [2, 3, 4, 5, 10] if cv_n_components is None else cv_n_components
        evaluator.latent_density = evaluator._cv_gaussian_mixture_model(
            theta_scores, cv_n_components
        )
    elif approximation == "qmvn":
        qmvn = QuantileMVNormal()
        qmvn.fit(theta_scores)
        evaluator.latent_density = qmvn
    else:
        raise ValueError("Invalid approximation method. Choose either 'qmvn' or 'gmm'.")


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
    evaluator: Evaluator,
    theta: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retrieve min and max theta bounds (padded by one std) for latent space integration."""
    if theta is None:
        if (
            evaluator.model.algorithm is not None
            and evaluator.model.algorithm.training_theta_scores is not None
        ):
            theta = evaluator.model.algorithm.training_theta_scores
            theta_min = theta.min(dim=0)[0]
            theta_max = theta.max(dim=0)[0]
            theta_stds = theta.std(dim=0)
        else:
            theta_min = torch.full((evaluator.model.latent_variables,), -3)
            theta_max = torch.full((evaluator.model.latent_variables,), 3)
            theta_stds = torch.ones(evaluator.model.latent_variables)
    else:
        theta_min = theta.min(dim=0)[0]
        theta_max = theta.max(dim=0)[0]
        theta_stds = theta.std(dim=0)

    return theta_min - theta_stds, theta_max + theta_stds


def validate_latent_density_method(evaluator: Evaluator, latent_density_method: str) -> None:
    """Validate that the requested latent density approximation method is supported."""
    valid_methods = ["data", "encoder sampling", "qmvn", "gmm", "standard normal"]
    if latent_density_method not in valid_methods:
        raise ValueError(f"Invalid latent density method. Must be one of {valid_methods}.")
    if latent_density_method == "encoder sampling" and not isinstance(
        evaluator.model.algorithm, VAE
    ):
        raise ValueError("Encoder sampling is only available for variational autoencoder models.")


def get_theta_scores_and_weights(
    evaluator: Evaluator,
    latent_density_method: str,
    population_data: torch.Tensor | None,
    trapezoidal_segments: int,
    sample_size: int,
    ml_map_device: str = "cuda" if torch.cuda.is_available() else "cpu",
    lbfgs_learning_rate: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute evaluation theta grid points and normalized integration weights."""
    if population_data is None:
        algorithm = evaluator.model.algorithm
        if algorithm is not None and algorithm.training_theta_scores is not None:
            theta_scores = algorithm.training_theta_scores
        elif isinstance(algorithm, MML) and algorithm.covariance_matrix is not None:
            logger.info("Sampling from multivariate normal as population theta scores.")
            mvn = MultivariateNormal(
                torch.zeros(evaluator.model.latent_variables), algorithm.covariance_matrix
            )
            theta_scores = mvn.sample((4000,)).to(dtype=torch.float32)
        else:
            raise ValueError(
                "population_data must be provided when training theta scores are unavailable."
            )
    else:
        scores = evaluator.model.latent_scores(
            population_data,
            theta_estimation="NN",
            device=ml_map_device,
            lbfgs_learning_rate=lbfgs_learning_rate,
            rescale=False,
        )
        theta_scores = scores[0] if isinstance(scores, tuple) else scores

    if latent_density_method in ["data", "encoder sampling"]:
        weights = torch.ones(theta_scores.shape[0]) / theta_scores.shape[0]
        if latent_density_method == "encoder sampling":
            if not isinstance(evaluator.model.algorithm, VAE):
                raise ValueError(
                    "Encoder sampling is only available for variational autoencoder models."
                )
            theta_scores = evaluator.model.algorithm.sample_latent_variables(
                model=evaluator.model, sample_size=sample_size, input_data=population_data
            )
    else:
        theta_scores, weights = get_theta_scores_and_weights_for_latent_density_methods(
            evaluator, latent_density_method, theta_scores, population_data, trapezoidal_segments
        )

    return theta_scores, weights


def get_theta_scores_and_weights_for_latent_density_methods(
    evaluator: Evaluator,
    latent_density_method: str,
    theta_scores: torch.Tensor,
    population_data: torch.Tensor | None,
    trapezoidal_segments: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build trapezoidal integration grid and density weights for qmvn, gmm, or standard normal."""
    if latent_density_method != "standard normal" and (
        population_data is not None
        or (
            (
                latent_density_method != "qmvn"
                or not isinstance(evaluator.latent_density, QuantileMVNormal)
            )
            and (
                latent_density_method != "gmm"
                or not isinstance(evaluator.latent_density, GaussianMixtureModel)
            )
        )
    ):
        evaluator.approximate_latent_density(
            theta_scores=theta_scores, approximation=latent_density_method
        )

    if latent_density_method == "standard normal":
        min_theta = torch.full(
            (evaluator.model.latent_variables,), -6.0, device=theta_scores.device
        )
        max_theta = torch.full((evaluator.model.latent_variables,), 6.0, device=theta_scores.device)
    else:
        min_theta, max_theta = evaluator._min_max_theta_for_integration(theta_scores)

    lin_spaces = [
        torch.linspace(min_theta[i], max_theta[i], trapezoidal_segments)
        for i in range(len(min_theta))
    ]
    theta_scores = torch.cartesian_prod(*lin_spaces).reshape(-1, len(lin_spaces))

    if latent_density_method == "standard normal":
        mvn = MultivariateNormal(
            torch.zeros(evaluator.model.latent_variables, device=theta_scores.device),
            torch.eye(evaluator.model.latent_variables, device=theta_scores.device),
        )
        weights = torch.exp(mvn.log_prob(theta_scores))
    else:
        if evaluator.latent_density is None:
            raise RuntimeError("Latent density approximation has not been initialized.")
        weights = evaluator.latent_density.pdf(theta_scores)

    weights = weights / weights.sum()
    return theta_scores, weights
