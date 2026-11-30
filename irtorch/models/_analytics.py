from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from irtorch._internal_utils import linear_regression

if TYPE_CHECKING:
    from irtorch.models.base_irt_model import BaseIRTModel

logger = logging.getLogger("irtorch")


def rescale_gradients(
    model: BaseIRTModel, gradients: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    """
    Rescale gradients to the transformed theta scale using the transformation Jacobian.
    """
    original_shape = gradients.shape
    non_transform_gradients = gradients.unsqueeze(-1).view(-1, model.latent_variables, 1)
    transform_jacobian = model.theta_transform_jacobian(theta)
    transform_jacobian_t = transform_jacobian.transpose(1, 2)
    transform_jacobian_t = transform_jacobian_t.repeat_interleave(
        int(non_transform_gradients.shape[0] / transform_jacobian_t.shape[0]), dim=0
    )
    rescaled = torch.linalg.solve(transform_jacobian_t, non_transform_gradients)
    rescaled[rescaled.isnan()] = 0.0
    rescaled[rescaled == torch.inf] = 0.0
    return rescaled.view(original_shape)


@torch.inference_mode(False)
def expected_item_score_gradients(
    model: BaseIRTModel,
    theta: torch.Tensor,
    rescale_by_item_score: bool = True,
    rescale: bool = True,
) -> torch.Tensor:
    """Compute expected item score gradients with respect to theta."""
    theta = theta.clone().requires_grad_(True)

    def compute_expected_scores(theta_single: torch.Tensor) -> torch.Tensor:
        return model.expected_scores(theta_single.unsqueeze(0), return_item_scores=True).squeeze(0)

    logger.info("Computing expected item score gradients...")
    gradients = torch.vmap(torch.func.jacrev(compute_expected_scores))(theta)

    if not model.mc_correct and rescale_by_item_score:
        gradients = gradients / (torch.tensor(model.item_categories, device=theta.device) - 1).view(
            1, -1, 1
        )

    if rescale and model.scale:
        gradients = model._rescale_gradients(gradients, theta)

    return gradients.detach()


@torch.inference_mode(False)
def probability_gradients(
    model: BaseIRTModel, theta: torch.Tensor, rescale: bool = True
) -> torch.Tensor:
    """Compute gradients of item response probabilities with respect to theta."""
    theta = theta.clone().requires_grad_(True)

    def compute_jacobian(theta_single: torch.Tensor) -> torch.Tensor:
        jacobian = torch.func.jacrev(model.item_probabilities)(theta_single.view(1, -1))
        return jacobian.squeeze((0, 3))

    logger.info("Computing Jacobian for all items and item categories...")
    gradients = torch.vmap(compute_jacobian)(theta)

    if rescale and model.scale:
        gradients = model._rescale_gradients(gradients, theta)

    return gradients


def information(
    model: BaseIRTModel,
    theta: torch.Tensor,
    item: bool = True,
    degrees: list[int] | None = None,
    rescale: bool = True,
) -> torch.Tensor:
    """Calculate the Fisher information matrix (or directional information) for theta scores."""
    if degrees is not None and len(degrees) != model.latent_variables:
        raise ValueError("There must be one degree for each latent variable.")

    probabilities = model.item_probabilities(theta.clone())
    gradients = model.probability_gradients(theta, rescale=rescale).detach()

    squared_grad_matrices = torch.einsum("...i,...j->...ij", gradients, gradients)
    information_matrices = squared_grad_matrices / probabilities.unsqueeze(-1).unsqueeze(
        -1
    ).expand_as(squared_grad_matrices)
    information_matrices = information_matrices.nansum(dim=2)  # sum over item categories

    if degrees is not None and theta.shape[1] > 1:
        cos_degrees = torch.tensor(degrees).float().deg2rad_().cos_()
        info = torch.einsum("i,...ij,j->...", cos_degrees, information_matrices, cos_degrees)
    else:
        info = information_matrices

    if item:
        return info.detach()
    return info.detach().nansum(dim=1)  # sum over items


def item_theta_relationship_directions(model: BaseIRTModel, theta: torch.Tensor) -> torch.Tensor:
    """Get the relationship directions between each item and latent variable."""
    item_sum_scores = model.expected_scores(theta)
    weights = linear_regression(theta, item_sum_scores)
    return weights[1:].T.sign().int()


def population_difficulty(model: BaseIRTModel, theta: torch.Tensor | None = None) -> torch.Tensor:
    """Compute average population difficulty (0 to 1) for each item."""
    if theta is None:
        theta = model._standard_normal_theta_grid()
    item_scores = model.expected_scores(theta, return_item_scores=True)
    if model.mc_correct:
        item_scores = 1 - item_scores
    else:
        item_scores = item_scores / (torch.tensor(model.item_categories, device=theta.device) - 1)
        item_scores = 1 - item_scores
    return item_scores.mean(dim=0)


def population_discrimination(
    model: BaseIRTModel,
    theta: torch.Tensor | None = None,
    item_overall: bool = False,
    standard_normal_covariance: bool = True,
    rescale: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Compute average population discrimination for each item."""
    if theta is None:
        theta = model._standard_normal_theta_grid()
    item_gradients = model.expected_item_score_gradients(
        theta, rescale_by_item_score=True, rescale=rescale, **kwargs
    )
    if item_overall:
        if standard_normal_covariance:
            sigma = torch.eye(theta.shape[1], device=theta.device)
        else:
            sigma = torch.cov(theta.T)
            if sigma.dim() == 0:
                sigma = sigma.view(1, 1)
        sigma_g = torch.einsum("njd,de->nje", item_gradients, sigma)
        g_sigma_g = (item_gradients * sigma_g).sum(dim=-1)
        item_gradients = g_sigma_g.clamp(min=0).sqrt()
    return item_gradients.mean(dim=0)
