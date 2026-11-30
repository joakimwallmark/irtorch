from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch
from torch.distributions import MultivariateNormal

from irtorch._internal_utils import (
    get_missing_mask,
    impute_missing_internal,
    one_hot_encode_test_data,
    progress_bar,
)

if TYPE_CHECKING:
    from irtorch.models.base_irt_model import BaseIRTModel

logger = logging.getLogger("irtorch")


@torch.no_grad()
def latent_scores(
    model: BaseIRTModel,
    data: torch.Tensor,
    standard_errors: bool = False,
    theta_estimation: str = "ML",
    lbfgs_learning_rate: float = 0.2,
    eap_theta_integration_points: int | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    rescale: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Estimate latent theta scores (and optionally standard errors) for test data."""
    if theta_estimation not in ["NN", "ML", "EAP", "MAP"]:
        raise ValueError("Invalid theta_estimation. Choose either 'NN', 'ML', 'EAP' or 'MAP'.")
    if standard_errors and theta_estimation not in ["ML", "NN", "EAP"]:
        raise ValueError(
            "Standard errors are only available for theta scores with ML, NN, or EAP estimation."
        )
    if not hasattr(model.algorithm, "encoder") and theta_estimation == "NN":
        raise ValueError("NN estimation is only available for autoencoder models.")

    data = data.contiguous()
    if data.dim() == 1:
        data = data.view(1, -1)

    encoder_data = data
    if theta_estimation == "EAP":
        eap_result = model._eap_theta_scores(data, eap_theta_integration_points, standard_errors)
        if standard_errors:
            if rescale and model.scale:
                raise NotImplementedError(
                    "Rescaling standard errors for EAP is not implemented yet."
                )
            if isinstance(eap_result, tuple):
                return eap_result[0], eap_result[1]
            raise RuntimeError("Expected (scores, standard_errors) tuple from EAP estimation.")
        theta = eap_result[0] if isinstance(eap_result, tuple) else eap_result
    else:
        algorithm: Any = model.algorithm
        if algorithm is not None and hasattr(algorithm, "one_hot_encoded"):
            if data.isnan().any() or data.eq(-1).any():
                if algorithm.imputation_method is not None:
                    encoder_data = impute_missing_internal(
                        data=data,
                        method=algorithm.imputation_method,
                    )
                elif not algorithm.one_hot_encoded:
                    raise ValueError(
                        "The algorithm encoder does not use one-hot encoded data, and autoencoder does not have a pre-specified imputation method. Please impute beforehand."
                    )
                else:
                    encoder_data = data
            else:
                encoder_data = data

            if algorithm.one_hot_encoded:
                encoder_data = one_hot_encode_test_data(encoder_data, model.item_categories)
                theta = algorithm.theta_scores(encoder_data).clone()
            else:
                theta = algorithm.theta_scores(encoder_data).clone()
        else:
            if (
                algorithm is not None
                and hasattr(algorithm, "training_theta_scores")
                and algorithm.training_theta_scores is not None
            ):
                logger.info(
                    "Finding training data theta scores to use as initial theta estimates..."
                )
                theta = model._initial_theta_from_training_data(data, device=device)
            else:
                theta = torch.zeros(data.shape[0], model.latent_variables).float()

        if theta_estimation in ["ML", "MAP"]:
            theta = model._ml_map_theta_scores(
                data, theta, theta_estimation, learning_rate=lbfgs_learning_rate, device=device
            )

    return_theta = model.transform_theta(theta) if rescale and model.scale else theta

    if standard_errors:
        algorithm_se: Any = model.algorithm
        if theta_estimation in ["ML", "NN"]:
            if (
                algorithm_se is not None
                and hasattr(algorithm_se, "latent_mean_se")
                and theta_estimation == "NN"
            ):
                theta_orig, se = algorithm_se.latent_mean_se(encoder_data)
                if rescale and model.scale:
                    var = torch.diag_embed(se) ** 2
                    jacobian = model.theta_transform_jacobian(theta_orig)
                    se = torch.sqrt(
                        torch.einsum("...ij,...jk,...ik->...i", jacobian, var, jacobian)
                    )
            else:
                fisher_info = model.information(theta, item=True, degrees=None, rescale=rescale)
                remove_missing = True
                if (
                    algorithm_se is not None
                    and hasattr(algorithm_se, "one_hot_encoded")
                    and algorithm_se.one_hot_encoded
                ):
                    remove_missing = False
                if remove_missing:
                    fisher_info = fisher_info.masked_fill(
                        get_missing_mask(data)[:, :, None, None], 0.0
                    )
                    fisher_info = fisher_info.sum(dim=1)
                else:
                    fisher_info = fisher_info.nansum(dim=1)
                se = 1 / torch.einsum("...ii->...i", fisher_info).sqrt()
            return return_theta, se
        logger.warning(
            "Standard errors are only implemented for theta scores with ML or NN estimation."
        )

    return return_theta


def initial_theta_from_training_data(
    model: BaseIRTModel, data: torch.Tensor, device: str
) -> torch.Tensor:
    """Get initial theta estimates from the model's training data theta scores."""
    try:
        model.to(device)
        data = data.to(device)
        if model.algorithm is None or model.algorithm.training_theta_scores is None:
            raise AttributeError("Model has no training theta scores.")
        training_thetas = model.algorithm.training_theta_scores.to(device)
        max_size = 1e6
        if data.shape[0] * training_thetas.shape[0] > max_size:
            if data.shape[0] > 5e5:
                logger.info(
                    "Large dataset of more than half a million respondents. Setting initial theta estimates to the median training data theta scores."
                )
                return training_thetas.median(dim=0).values.repeat(data.shape[0], 1)
            logger.info("Sampling training data theta scores to avoid running out of memory...")
            sample_size = int(max_size / data.shape[0])
            sampled_indices = torch.randperm(training_thetas.shape[0])[:sample_size]
            training_thetas = training_thetas[sampled_indices]

        logits = model(training_thetas)
        missing_mask = get_missing_mask(data)
        theta = training_thetas.repeat(data.shape[0], 1)
        init_data = data.repeat_interleave(training_thetas.shape[0], dim=0)
        missing_mask = missing_mask.repeat_interleave(training_thetas.shape[0], dim=0)

        logits = logits.repeat(data.shape[0], 1)
        lls = model.log_likelihood(init_data, logits, missing_mask, loss_reduction="none")
        lls = lls.view(logits.shape[0], -1).nansum(dim=1)
        lls = lls.view(data.shape[0], -1)
        best_theta_ind = lls.argmax(dim=1)
        best_theta_ind = (
            torch.arange(0, data.shape[0], device=device) * training_thetas.shape[0]
            + best_theta_ind
        )
        theta = theta[best_theta_ind, :]
    except Exception as e:
        logger.error("Error in initial theta estimation. Using all zeros. Error message: %s", e)
        model.to("cpu")
        return torch.zeros(data.shape[0], model.latent_variables).to("cpu")
    finally:
        model.to("cpu")
    return theta.to("cpu")


def standard_normal_theta_grid(latent_variables: int) -> torch.Tensor:
    """Generate a theta grid at equally spaced standard normal quantiles."""
    grid_points = {
        1: 1001,
        2: 40,
        3: 10,
    }.get(latent_variables, 6)

    p = torch.linspace(0.0001, 0.9999, grid_points)
    quantiles = torch.special.ndtri(p)
    return torch.cartesian_prod(*([quantiles] * latent_variables)).reshape(-1, latent_variables)


@torch.no_grad()
def ml_map_theta_scores(
    model: BaseIRTModel,
    data: torch.Tensor,
    initial_theta_scores: torch.Tensor | None = None,
    theta_estimation: str = "ML",
    learning_rate: float = 0.3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    """Optimize latent theta scores via L-BFGS using ML or MAP estimation."""
    i = 0
    try:
        algorithm: Any = model.algorithm
        if theta_estimation == "MAP":
            if (
                algorithm is not None
                and hasattr(algorithm, "training_theta_scores")
                and algorithm.training_theta_scores is not None
            ):
                train_theta_scores = algorithm.training_theta_scores
                mean_centered_theta_scores = train_theta_scores - train_theta_scores.mean(dim=0)
                cov_matrix = (
                    mean_centered_theta_scores.T
                    @ mean_centered_theta_scores
                    / (train_theta_scores.shape[0] - 1)
                )
                prior_density = MultivariateNormal(
                    torch.zeros(train_theta_scores.shape[1]).to(device), cov_matrix.to(device)
                )
            elif algorithm is not None and hasattr(algorithm, "covariance_matrix"):
                prior_density = MultivariateNormal(
                    torch.zeros(model.latent_variables).to(device),
                    algorithm.covariance_matrix.to(device),
                )

        model.requires_grad_(False)

        if initial_theta_scores is None:
            initial_theta_scores = torch.zeros(data.shape[0], model.latent_variables).float()

        if device == "cuda":
            model.to(device)
            initial_theta_scores = initial_theta_scores.to(device)
            data = data.to(device)
            max_iter = 50
        else:
            max_iter = 40

        optimized_theta_scores = initial_theta_scores.clone().detach().requires_grad_(True)

        optimizer = torch.optim.LBFGS([optimized_theta_scores], lr=learning_rate)
        loss_history: list[float] = []
        tolerance = 1e-8

        logger.info("Optimizing theta scores...")
        missing_mask = get_missing_mask(data)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            forward_output = model(optimized_theta_scores)
            if theta_estimation == "MAP":
                loss = (
                    -model.log_likelihood(data, forward_output, missing_mask, loss_reduction="sum")
                    - prior_density.log_prob(optimized_theta_scores).sum()
                )
            else:
                loss = -model.log_likelihood(
                    data, forward_output, missing_mask, loss_reduction="sum"
                )
            loss.backward()
            return loss

        converged_iter: int | None = None
        with progress_bar(desc=f"Optimizing {theta_estimation} theta scores", unit="it") as pbar:
            for i in range(max_iter):
                optimizer.step(closure)
                with torch.no_grad():
                    forward_output = model(optimized_theta_scores)
                    if theta_estimation == "MAP":
                        loss_tensor = (
                            -model.log_likelihood(
                                data, forward_output, missing_mask, loss_reduction="sum"
                            )
                            - prior_density.log_prob(optimized_theta_scores).sum()
                        )
                    else:
                        loss_tensor = -model.log_likelihood(
                            data, forward_output, missing_mask, loss_reduction="sum"
                        )
                    loss = loss_tensor.item()

                denominator = data.numel()
                pbar.set_postfix(loss=f"{loss:.4f}", refresh=False)
                pbar.update(1)
                logger.debug("Iteration %d: Current Loss = %.4f", i + 1, loss)
                if len(loss_history) > 0 and abs(loss - loss_history[-1]) / denominator < tolerance:
                    converged_iter = i + 1
                    break

                loss_history.append(loss)

        if converged_iter is not None:
            logger.info("Converged at iteration %s.", converged_iter)
    except Exception as e:
        logger.error("Error in %s iteration %s: %s", theta_estimation, i + 1, e)
        raise e
    finally:
        model.to("cpu")
        optimized_theta_scores = optimized_theta_scores.detach().to("cpu")
        model.requires_grad_(True)
    return optimized_theta_scores


@torch.no_grad()
def eap_theta_scores(
    model: BaseIRTModel,
    data: torch.Tensor,
    grid_points: int | None = None,
    return_se: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute EAP theta scores (and optionally posterior standard errors) by grid integration."""
    if model.latent_variables > 4:
        raise ValueError(
            "EAP is not implemented for more than 4 latent variables because of large integration grid."
        )

    if grid_points is None:
        grid_points = {1: 200, 2: 15, 3: 7, 4: 5}.get(model.latent_variables, 15)

    algorithm: Any = model.algorithm
    if algorithm is None or algorithm.training_theta_scores is None:
        grid_values = torch.linspace(-3, 3, grid_points)
        grid = torch.cartesian_prod(*([grid_values] * model.latent_variables)).reshape(
            -1, model.latent_variables
        )

        if algorithm is not None and hasattr(algorithm, "covariance_matrix"):
            cov_matrix = algorithm.covariance_matrix
        else:
            cov_matrix = torch.eye(model.latent_variables)
    else:
        train_theta_scores = algorithm.training_theta_scores.to("cpu")
        grid = model._theta_grid(train_theta_scores, grid_size=grid_points)
        mean_centered_theta_scores = train_theta_scores - train_theta_scores.mean(dim=0)
        cov_matrix = (
            mean_centered_theta_scores.T
            @ mean_centered_theta_scores
            / (train_theta_scores.shape[0] - 1)
        )

    means = torch.zeros(model.latent_variables)
    prior_density = MultivariateNormal(means, cov_matrix)
    log_prior = prior_density.log_prob(grid)

    batch_size = 100
    expected_theta_list = []
    se_list = []

    logits_grid = model(grid)

    for i in range(0, data.shape[0], batch_size):
        batch_data = data[i : i + batch_size]
        replicated_data = batch_data.repeat_interleave(grid.shape[0], dim=0)
        replicated_logits = logits_grid.repeat(batch_data.shape[0], 1, 1)
        batch_log_prior = log_prior.repeat(batch_data.shape[0])
        missing_mask = get_missing_mask(replicated_data)

        grid_log_likelihoods = model.log_likelihood(
            replicated_data, replicated_logits, missing_mask, loss_reduction="none"
        )
        grid_log_likelihoods = grid_log_likelihoods.view(-1, data.shape[1]).nansum(dim=1)

        log_posterior = (batch_log_prior + grid_log_likelihoods).view(-1, grid.shape[0])
        exp_log_posterior = log_posterior.to(dtype=torch.float64).exp()
        posterior = (exp_log_posterior.T / exp_log_posterior.sum(dim=1)).T.view(-1, 1)

        batch_replicated_theta_grid = grid.repeat(batch_data.shape[0], 1)
        posterior_times_theta = batch_replicated_theta_grid * posterior
        weighted_grid = posterior_times_theta.reshape(
            -1, grid.shape[0], posterior_times_theta.shape[1]
        )

        batch_theta_scores = weighted_grid.sum(dim=1)
        expected_theta_list.append(batch_theta_scores.to(dtype=torch.float32))

        if return_se:
            grid_reshaped = batch_replicated_theta_grid.view(batch_data.shape[0], grid.shape[0], -1)
            posterior_reshaped = posterior.view(batch_data.shape[0], grid.shape[0], 1)
            scores_reshaped = batch_theta_scores.unsqueeze(1).to(dtype=torch.float64)
            squared_diff = (grid_reshaped - scores_reshaped).pow(2)
            variance = (squared_diff * posterior_reshaped).sum(dim=1)
            se_list.append(variance.sqrt().to(dtype=torch.float32))

    scores = torch.cat(expected_theta_list, dim=0)
    if return_se:
        se_scores = torch.cat(se_list, dim=0)
        return scores, se_scores
    return scores


@torch.no_grad()
def theta_grid(theta_scores: torch.Tensor, grid_size: int | None = None) -> torch.Tensor:
    """Return a Cartesian product grid covering the range of theta scores with 25% padding."""
    if grid_size is None:
        grid_size = int(1e7 / (100 ** theta_scores.shape[1]))
    min_vals, _ = theta_scores.min(dim=0)
    max_vals, _ = theta_scores.max(dim=0)
    plus_minus = (max_vals - min_vals) * 0.25
    min_vals = min_vals - plus_minus
    max_vals = max_vals + plus_minus

    grids = [
        torch.linspace(min_val, max_val, grid_size)
        for min_val, max_val in zip(min_vals, max_vals, strict=True)
    ]
    result = torch.cartesian_prod(*grids)
    return result.view(-1, theta_scores.shape[1])
