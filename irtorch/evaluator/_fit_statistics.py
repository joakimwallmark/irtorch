from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import torch

from irtorch._internal_utils import get_missing_mask

if TYPE_CHECKING:
    from irtorch.evaluator.evaluator import Evaluator


@torch.no_grad()
def residuals(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    average_over: str = "none",
    **kwargs,
) -> torch.Tensor:
    """Compute model residuals for the supplied data."""
    data, theta, missing_mask = evaluator._evaluate_data_theta_input(data, theta, **kwargs)

    if evaluator.model.mc_correct is not None:
        probabilities = evaluator.model.item_probabilities(theta)
        safe_data = data.masked_fill(missing_mask, 0).long().unsqueeze(-1)
        model_probs = probabilities.gather(2, safe_data).squeeze(-1)
        res = 1 - model_probs
    else:
        res = data - evaluator.model.expected_scores(theta, return_item_scores=True)

    res[missing_mask] = float("nan")
    if average_over == "items":
        return res.nanmean(dim=1)
    if average_over == "respondents":
        return res.nanmean(dim=0)
    if average_over == "everything":
        return res.nanmean(dim=None)

    return res


@torch.no_grad()
def group_fit_residuals(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    latent_variable: int = 1,
    standardize: bool = True,
    groups: int = 10,
    theta_estimation: str = "ML",
    rescale: bool = True,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute observed vs. model-estimated residuals across ordered latent score groups."""
    grouped_data_probabilities, grouped_model_probabilities, group_mid_points = (
        evaluator.latent_group_probabilities(
            data=data,
            theta=theta,
            rescale=rescale,
            latent_variable=latent_variable,
            groups=groups,
            theta_estimation=theta_estimation,
            **kwargs,
        )
    )

    raw_residuals = grouped_data_probabilities - grouped_model_probabilities
    if standardize:
        resolved_data = evaluator._require_train_data() if data is None else data
        data_chunks = torch.chunk(resolved_data, groups)
        group_n = torch.tensor([group.shape[0] for group in data_chunks])

        std_residuals = (
            raw_residuals
            / (
                grouped_model_probabilities
                * (1 - grouped_model_probabilities)
                / group_n.reshape(-1, 1, 1)
            ).sqrt()
        )
        return std_residuals, group_mid_points

    for item, categories in enumerate(evaluator.model.item_categories):
        raw_residuals[:, item, categories:] = float("nan")

    return raw_residuals, group_mid_points


@torch.no_grad()
def accuracy(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    level: str = "all",
    **kwargs,
) -> torch.Tensor:
    """Calculate model prediction accuracy at the 'all', 'item', or 'respondent' level."""
    data, theta, missing_mask = evaluator._evaluate_data_theta_input(data, theta, **kwargs)

    probabilities = evaluator.model.item_probabilities(theta)
    acc = (torch.argmax(probabilities, dim=2) == data).float()
    acc[missing_mask] = float("nan")

    if level == "item":
        dim: int | None = 0
    elif level == "respondent":
        dim = 1
    else:
        dim = None

    return acc.nanmean(dim=dim)


@torch.no_grad()
def predictions(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Compute per-item precision, recall, F1, and their weighted variants."""
    data, theta, missing_mask = evaluator._evaluate_data_theta_input(data, theta, **kwargs)

    probabilities = evaluator.model.item_probabilities(theta)
    preds = torch.argmax(probabilities, dim=2)

    precision = torch.zeros(evaluator.model.items)
    recall = torch.zeros(evaluator.model.items)
    f1 = torch.zeros(evaluator.model.items)
    w_precision = torch.zeros(evaluator.model.items)
    w_recall = torch.zeros(evaluator.model.items)
    w_f1 = torch.zeros(evaluator.model.items)
    for item in range(evaluator.model.items):
        item_categories = evaluator.model.item_categories[item]
        for resp in range(item_categories):
            category_pred = preds[~missing_mask[:, item], item] == resp
            category_obs = data[~missing_mask[:, item], item] == resp
            weight = category_obs.sum() / category_obs.numel()
            tp = (category_obs & category_pred).sum()
            fp = (~category_obs & category_pred).sum()
            fn = (category_obs & ~category_pred).sum()
            inner_precision = 0 if tp == 0 else tp / (tp + fp)
            inner_recall = 0 if tp == 0 else tp / (tp + fn)
            inner_f1 = (
                0
                if inner_precision * inner_recall == 0
                else 2 * inner_precision * inner_recall / (inner_precision + inner_recall)
            )

            precision[item] += inner_precision / item_categories
            recall[item] += inner_recall / item_categories
            f1[item] += inner_f1 / item_categories
            w_precision[item] += inner_precision * weight
            w_recall[item] += inner_recall * weight
            w_f1[item] += inner_f1 * weight

    return pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "w_precision": w_precision,
            "w_recall": w_recall,
            "w_f1": w_f1,
        }
    )


@torch.no_grad()
def infit_outfit(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    level: str = "item",
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate person or item infit and outfit fit statistics."""
    if level not in ["item", "respondent"]:
        raise ValueError("Invalid level. Choose either 'item' or 'respondent'.")

    data, theta, missing_mask = evaluator._evaluate_data_theta_input(data, theta, **kwargs)

    observed_scores = data
    if evaluator.model.mc_correct is not None:
        expected_scores = evaluator.model.expected_scores(theta, return_item_scores=True)
        variance = expected_scores * (1 - expected_scores)
        observed_scores = (
            data == torch.tensor(evaluator.model.mc_correct, device=data.device)
        ).int()
    else:
        probabilities = evaluator.model.item_probabilities(theta)
        possible_scores = torch.arange(probabilities.shape[2], device=probabilities.device)
        expected_scores = (probabilities * possible_scores).sum(dim=2)
        variance = ((possible_scores - expected_scores.unsqueeze(2)) ** 2 * probabilities).sum(
            dim=2
        )

    mse = (observed_scores - expected_scores) ** 2
    mse[missing_mask] = torch.nan
    variance[missing_mask] = torch.nan
    wmse = mse / variance
    wmse[mse == 0] = 0

    if level == "item":
        infit = mse.nansum(dim=0) / variance.nansum(dim=0)
        outfit = wmse.nanmean(dim=0)
    else:
        infit = mse.nansum(dim=1) / variance.nansum(dim=1)
        outfit = wmse.nanmean(dim=1)

    return infit, outfit


@torch.no_grad()
def log_likelihood(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    reduction: str = "sum",
    level: str = "all",
    **kwargs,
) -> torch.Tensor:
    """Calculate the log-likelihood for the provided data."""
    data, theta, missing_mask = evaluator._evaluate_data_theta_input(data, theta, **kwargs)

    dim: int | None = None
    if reduction != "none":
        if level == "item":
            dim = 0
        elif level == "respondent":
            dim = 1

    likelihoods = evaluator.model.log_likelihood(
        data, evaluator.model(theta), missing_mask, loss_reduction="none"
    )
    likelihoods[likelihoods == -torch.inf] = -30.0
    likelihoods = likelihoods.view(theta.shape[0], -1)
    if reduction == "mean":
        return likelihoods.nanmean(dim=dim)
    if reduction == "sum":
        return likelihoods.nansum(dim=dim)

    return likelihoods


@torch.no_grad()
def group_fit_log_likelihood(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    groups: int = 10,
    latent_variable: int = 1,
    **kwargs,
) -> torch.Tensor:
    """Calculate average log-likelihood within ordered latent variable groups."""
    data, theta, missing_mask = evaluator._evaluate_data_theta_input(data, theta, **kwargs)

    indices = torch.sort(theta[:, latent_variable - 1], dim=0)[1]
    theta = theta[indices]
    data = data[indices]
    missing_mask = missing_mask[indices]
    likelihoods = evaluator.model.log_likelihood(
        data, evaluator.model(theta), missing_mask, loss_reduction="none"
    )
    respondent_likelihoods = likelihoods.view(theta.shape[0], -1).sum(dim=1)
    group_mean_likelihoods = torch.zeros(groups)
    start_index = 0
    for group in range(groups):
        group_size = respondent_likelihoods.shape[0] // groups
        remainder = len(respondent_likelihoods) % groups
        if group < remainder:
            group_size += 1
        group_mean_likelihoods[group] = respondent_likelihoods[
            start_index : start_index + group_size
        ].mean()
        start_index += group_size

    return group_mean_likelihoods


def latent_group_probabilities(
    evaluator: Evaluator,
    data: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    latent_variable: int = 1,
    groups: int = 10,
    theta_estimation: str = "ML",
    rescale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute observed and model-predicted item response probabilities across latent groups."""
    data, theta, _ = evaluator._evaluate_data_theta_input(
        data=data, theta=theta, theta_estimation=theta_estimation
    )

    if rescale and evaluator.model.scale:
        transformed_scores = evaluator.model.transform_theta(theta)
        _, indices = torch.sort(transformed_scores[:, latent_variable - 1], dim=0)
        transformed_scores = transformed_scores[indices]
        theta = theta[indices]

        grouped_transformed = torch.chunk(transformed_scores, groups)
        grouped_theta = torch.chunk(theta, groups)
        group_mid_points = torch.tensor(
            [group[:, latent_variable - 1].mean() for group in grouped_transformed]
        )
    else:
        _, indices = torch.sort(theta[:, latent_variable - 1], dim=0)
        theta = theta[indices]
        grouped_theta = torch.chunk(theta, groups)
        group_mid_points = torch.tensor(
            [group[:, latent_variable - 1].median() for group in grouped_theta]
        )

    data = data[indices]
    grouped_data = torch.chunk(data, groups)
    grouped_data_probabilities = evaluator._grouped_data_probabilities(grouped_data)
    grouped_model_probabilities = evaluator._grouped_theta_probabilities(grouped_theta)
    return grouped_data_probabilities, grouped_model_probabilities, group_mid_points


def observed_item_score_proportions(evaluator: Evaluator, data: torch.Tensor) -> torch.Tensor:
    """Compute observed response proportions for each item."""
    item_responses = evaluator.model.item_categories
    item_score_proportions = torch.zeros(len(item_responses), max(item_responses))
    missing_mask = get_missing_mask(data)
    for item_i, _ in enumerate(item_responses):
        counts = torch.bincount(
            data[:, item_i][~missing_mask[:, item_i]].int(), minlength=max(item_responses)
        )
        item_score_proportions[item_i, :] = counts.float() / counts.sum()
    return item_score_proportions


@torch.no_grad()
def grouped_theta_probabilities(
    evaluator: Evaluator, grouped_theta: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Compute average model-predicted item response probabilities per latent group."""
    group_probabilities = torch.zeros(
        len(grouped_theta),
        len(evaluator.model.item_categories),
        max(evaluator.model.item_categories),
    )
    for group_i, group in enumerate(grouped_theta):
        item_probabilities = evaluator.model.item_probabilities(group)
        group_probabilities[group_i, :, :] = item_probabilities.mean(dim=0)
    return group_probabilities


@torch.no_grad()
def grouped_data_probabilities(
    evaluator: Evaluator, grouped_data: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Compute observed item response proportions per latent group."""
    item_responses = evaluator.model.item_categories
    group_probabilities = torch.zeros(len(grouped_data), len(item_responses), max(item_responses))
    for group_i, group in enumerate(grouped_data):
        missing_mask = get_missing_mask(group)
        for item_i, _ in enumerate(item_responses):
            counts = torch.bincount(
                group[:, item_i][~missing_mask[:, item_i]].int(), minlength=max(item_responses)
            )
            group_probabilities[group_i, item_i, :] = counts.float() / counts.sum()
    return group_probabilities
