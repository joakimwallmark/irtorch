from __future__ import annotations

import torch


def validate_item_theta_relationships(
    item_theta_relationships: torch.Tensor | None,
    items: int,
    latent_variables: int,
) -> torch.Tensor:
    """
    Validate or construct the boolean item-to-latent-variable relationship matrix.

    Parameters
    ----------
    item_theta_relationships : torch.Tensor | None
        Optional boolean tensor of shape ``(items, latent_variables)`` indicating which
        items load on which latent variables. If ``None``, all items load on all latent
        variables.
    items : int
        Number of items in the model.
    latent_variables : int
        Number of latent variables in the model.

    Returns
    -------
    torch.Tensor
        A validated boolean tensor of shape ``(items, latent_variables)``.

    Raises
    ------
    ValueError
        If the shape is invalid, the dtype is not boolean, or any item has no
        relationship with any latent variable.
    """
    if item_theta_relationships is None:
        return torch.ones((items, latent_variables), dtype=torch.bool)

    if item_theta_relationships.shape != (items, latent_variables):
        raise ValueError(
            f"item_theta_relationships must have shape ({items}, {latent_variables})."
        )
    if item_theta_relationships.dtype != torch.bool:
        raise ValueError("item_theta_relationships must be boolean type.")
    if not torch.all(item_theta_relationships.sum(dim=1) > 0):
        raise ValueError(
            "All items must have a relationship with at least one latent variable."
        )
    return item_theta_relationships
