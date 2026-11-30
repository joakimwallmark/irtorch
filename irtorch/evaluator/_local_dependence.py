from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch

from irtorch._internal_utils import (
    conditional_score_distribution,
    correlation_matrix,
    entropy,
    joint_entropy_matrix,
    sum_incorrect_probabilities,
)

if TYPE_CHECKING:
    from irtorch.evaluator.evaluator import Evaluator

logger = logging.getLogger("irtorch")


@torch.no_grad()
def mutual_information_difference(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    sample_hypothesis_test: bool = False,
    samples: int = 1000,
    log_base: float = 2.0,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Compute MID/AMID local independence statistics and optional null-distribution p-values."""
    data = evaluator._require_train_data() if data is None else data.contiguous()
    if theta is None:
        scores = evaluator.model.latent_scores(data=data, rescale=False, **kwargs)
        theta = scores[0] if isinstance(scores, tuple) else scores

    data_joint_entropies = joint_entropy_matrix(data, log_base=log_base)
    data_entropies = data_joint_entropies.diag()
    data_entropy_sums = data_entropies.unsqueeze(dim=-1) + data_entropies.unsqueeze(dim=0)
    data_mutual_information = data_entropy_sums - data_joint_entropies

    model_probabilities = evaluator.model.probabilities_from_output(evaluator.model(theta))
    expected_item_entropies = entropy(model_probabilities.mean(dim=0), log_base=log_base)
    expected_proportions = (
        torch.einsum("bik, bjl -> ijkl", model_probabilities, model_probabilities)
        / model_probabilities.shape[0]
    )

    expected_joint_entropies = entropy(
        expected_proportions.reshape(
            expected_proportions.shape[0], expected_proportions.shape[1], -1
        ),
        log_base=log_base,
    )
    expected_entropy_sums = expected_item_entropies.unsqueeze(
        dim=-1
    ) + expected_item_entropies.unsqueeze(dim=0)
    expected_mutual_information = expected_entropy_sums - expected_joint_entropies

    mid = data_mutual_information - expected_mutual_information
    amid = torch.abs(mid)
    mid_df = pd.DataFrame(mid.detach().numpy())
    mid_df.columns = [f"Item {i + 1}" for i in range(mid.shape[0])]
    mid_df.index = [f"Item {i + 1}" for i in range(mid.shape[0])]
    amid_df = pd.DataFrame(amid.detach().numpy())
    amid_df.columns = [f"Item {i + 1}" for i in range(mid.shape[0])]
    amid_df.index = [f"Item {i + 1}" for i in range(mid.shape[0])]

    df_no_diag = amid_df.where(~np.eye(amid_df.shape[0], dtype=bool))
    max_value = df_no_diag.max().max()
    max_location = df_no_diag.stack().idxmax()
    logger.info(
        "Largest AMID is %.2f between %s and %s.", max_value, max_location[0], max_location[1]
    )

    if sample_hypothesis_test:
        sample_amids = torch.zeros(samples, *data_mutual_information.shape)
        for sample in range(samples):
            logger.debug(
                "Computing AMID p-values by null distribution sampling. Sample: %d",
                sample + 1,
            )
            sample_data = evaluator.model.sample_test_data(theta)
            sample_joint_entropies = joint_entropy_matrix(sample_data, log_base=log_base)
            sample_entropies = sample_joint_entropies.diag()
            sample_entropy_sums = sample_entropies.unsqueeze(dim=-1) + sample_entropies.unsqueeze(
                dim=0
            )
            sample_mutual_information = sample_entropy_sums - sample_joint_entropies
            sample_amids[sample, :, :] = (
                sample_mutual_information - expected_mutual_information
            ).abs()

        observed_amid = amid.unsqueeze(0).expand(sample_amids.shape[0], -1, -1)
        counts = (sample_amids > observed_amid).sum(dim=0)
        p_values = counts / sample_amids.shape[0]
        p_values.fill_diagonal_(torch.nan)

        p_values_df = pd.DataFrame(p_values.detach().numpy())
        p_values_df.columns = [f"Item {i + 1}" for i in range(p_values.shape[0])]
        p_values_df.index = [f"Item {i + 1}" for i in range(p_values.shape[0])]
        return mid_df, amid_df, p_values_df.round(3)

    return mid_df, amid_df, None


@torch.no_grad()
def sum_score_probabilities(
    evaluator: Evaluator,
    latent_density_method: str = "data",
    population_data: torch.Tensor | None = None,
    trapezoidal_segments: int = 1000,
    sample_size: int = 100000,
) -> torch.Tensor:
    """Compute marginal probabilities for each sum score over the latent space density."""
    evaluator._validate_latent_density_method(latent_density_method)
    theta_scores, weights = evaluator._get_theta_scores_and_weights(
        latent_density_method, population_data, trapezoidal_segments, sample_size
    )
    probabilities = evaluator.model.item_probabilities(theta_scores)
    if evaluator.model.mc_correct is not None:
        probabilities = sum_incorrect_probabilities(
            probabilities=probabilities, mc_correct=evaluator.model.mc_correct
        )
        item_categories = [2] * len(evaluator.model.item_categories)
    else:
        item_categories = evaluator.model.item_categories

    conditional_total_score_probs = conditional_score_distribution(probabilities, item_categories)
    probs = conditional_total_score_probs * weights.view(-1, 1)
    return probs.sum(dim=0)


@torch.no_grad()
def marginal_reliability(
    evaluator: Evaluator,
    latent_density_method: str = "data",
    population_data: torch.Tensor | None = None,
    trapezoidal_segments: int = 1000,
    sample_size: int = 100000,
    degrees: list[int] | None = None,
    rescale: bool = True,
) -> torch.Tensor:
    """Compute marginal test reliability over the population latent space density."""
    evaluator._validate_latent_density_method(latent_density_method)
    theta_scores, weights = evaluator._get_theta_scores_and_weights(
        latent_density_method, population_data, trapezoidal_segments, sample_size
    )

    var_theta_scores = (
        evaluator.model.transform_theta(theta_scores)
        if rescale and evaluator.model.scale
        else theta_scores
    )

    theta_mean = (var_theta_scores * weights.view(-1, 1)).sum(dim=0)
    theta_sq_mean = ((var_theta_scores**2) * weights.view(-1, 1)).sum(dim=0)
    theta_variance = theta_sq_mean - theta_mean**2

    info = evaluator.model.information(theta_scores, item=False, degrees=degrees, rescale=rescale)

    if degrees is None:
        info_diag = torch.diagonal(info, dim1=1, dim2=2)
        reliabilities = (info_diag / (info_diag + 1.0 / theta_variance) * weights.view(-1, 1)).sum(
            dim=0
        )
    else:
        theta_centered = var_theta_scores - theta_mean
        cov_matrix = torch.einsum("bi,bj,b->ij", theta_centered, theta_centered, weights)
        cos_degrees = torch.tensor(degrees).float().deg2rad_().cos_()
        dir_variance = torch.einsum("i,ij,j->", cos_degrees, cov_matrix, cos_degrees)
        reliabilities = (info / (info + 1.0 / dir_variance) * weights).sum(dim=0)

    return reliabilities


def q3(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    sample_hypothesis_test: bool = False,
    samples: int = 1000,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Compute the Q3 local dependence statistic and optional null-distribution p-values."""
    data = evaluator._require_train_data() if data is None else data.contiguous()
    if theta is None:
        scores = evaluator.model.latent_scores(data=data, rescale=False, **kwargs)
        theta = scores[0] if isinstance(scores, tuple) else scores

    res = evaluator.residuals(data=data, theta=theta, average_over="none", **kwargs)
    corr_matrix = correlation_matrix(res)
    corr_matrix.fill_diagonal_(torch.nan)
    corr_matrix_df = pd.DataFrame(corr_matrix.detach().numpy())
    corr_matrix_df.columns = [f"Item {i + 1}" for i in range(corr_matrix.shape[0])]
    corr_matrix_df.index = [f"Item {i + 1}" for i in range(corr_matrix.shape[0])]

    df_no_diag = corr_matrix_df.where(~np.eye(corr_matrix_df.shape[0], dtype=bool))
    max_value = df_no_diag.max().max()
    max_location = df_no_diag.stack().idxmax()
    logger.info(
        "Largest Q3 is %.2f between %s and %s.", max_value, max_location[0], max_location[1]
    )

    if sample_hypothesis_test:
        sample_corr_matrices = torch.zeros(samples, *corr_matrix.shape)
        for sample in range(samples):
            logger.debug(
                "Computing Q3 p-values by null distribution sampling. Sample: %d",
                sample + 1,
            )
            sample_data = evaluator.model.sample_test_data(theta)
            sample_residuals = evaluator.residuals(
                sample_data, theta=theta, average_over="none", **kwargs
            )
            sample_corr_matrices[sample, :, :] = correlation_matrix(sample_residuals)

        observed_q3 = corr_matrix.unsqueeze(0).expand(sample_corr_matrices.shape[0], -1, -1)
        counts1 = (sample_corr_matrices < observed_q3).sum(dim=0)
        counts2 = (sample_corr_matrices >= observed_q3).sum(dim=0)
        p_values = torch.min(counts1, counts2).float() * 2 / sample_corr_matrices.shape[0]
        p_values.fill_diagonal_(torch.nan)

        p_values_df = pd.DataFrame(p_values.detach().numpy())
        p_values_df.columns = [f"Item {i + 1}" for i in range(corr_matrix.shape[0])]
        p_values_df.index = [f"Item {i + 1}" for i in range(corr_matrix.shape[0])]
        return corr_matrix_df.round(3), p_values_df.round(3)

    return corr_matrix_df.round(3), None
