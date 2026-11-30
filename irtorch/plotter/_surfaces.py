from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
import torch

from irtorch.plotter._primitives import (
    DEFAULT_COLORSCALE,
    trim_monotonic_boundary,
    validate_plot_latent_args,
)

if TYPE_CHECKING:
    from irtorch.plotter.plotter import Plotter

logger = logging.getLogger("irtorch")


def log_likelihood(
    plotter: Plotter,
    data: torch.Tensor,
    latent_variables: tuple[int, ...] = (1,),
    items: list[int] | None = None,
    expected_sum_score: bool = False,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    color: str | None = None,
    colorscale: str = DEFAULT_COLORSCALE,
    theta_range: tuple[float, float] | None = None,
    second_theta_range: tuple[float, float] | None = None,
    steps: int | None = None,
    fixed_thetas: torch.Tensor | None = None,
    rescale: bool = True,
) -> go.Figure:
    """Plot the log-likelihood curve or surface for a response pattern."""
    validate_plot_latent_args(
        plotter.model.latent_variables, latent_variables, theta_range, second_theta_range
    )
    if steps is None:
        steps = 100 if len(latent_variables) == 1 else 18

    latent_indices = [theta - 1 for theta in latent_variables]
    theta_grid = plotter._get_theta_grid_for_plotting(
        latent_variables,
        theta_range,
        second_theta_range,
        steps,
        fixed_thetas,
        latent_indices,
        rescale,
    )

    if expected_sum_score:
        scores_to_plot = plotter.model.expected_scores(
            theta_grid, return_item_scores=False
        ).unsqueeze(1)
    elif rescale and plotter.model.scale:
        scores_to_plot = plotter.model.transform_theta(theta_grid)[:, latent_indices]
    else:
        scores_to_plot = theta_grid[:, [var - 1 for var in latent_variables]]
        if scores_to_plot.dim() == 1:
            scores_to_plot = scores_to_plot.unsqueeze(1)

    duplicated_data = data.repeat(theta_grid.shape[0], 1)
    ll_values = plotter.model.evaluate.log_likelihood(duplicated_data, theta_grid, reduction="none")
    if items is not None:
        item_mask = torch.zeros(plotter.model.items, dtype=torch.bool)
        item_mask[[item - 1 for item in items]] = 1
        ll_values = ll_values[:, item_mask]

    ll_values = ll_values.sum(dim=1)

    if len(latent_variables) == 1:
        scores_to_plot.squeeze_()
        scores_to_plot, ll_values = trim_monotonic_boundary(
            scores_to_plot, ll_values.detach_().squeeze_()
        )

        if x_label is None and expected_sum_score:
            x_label = "Expected sum score"

        fig = plotter._2d_line_plot(
            x=scores_to_plot,
            y=ll_values,
            title=title or None,
            x_label=x_label or "Latent variable",
            y_label=y_label or "Log-likelihood",
            color=color or None,
        )
        if expected_sum_score:
            fig.add_vline(x=data.sum().item(), line_dash="dash", line_color="gray", opacity=0.7)
            fig.add_annotation(
                x=data.sum().item(),
                y=1.0,
                yref="paper",
                text=f"Observed sum score: {data.sum().item()}",
                showarrow=True,
                arrowhead=1,
                ax=0,
                ay=-40,
            )
        return fig

    grid_size = int(np.sqrt(ll_values.numel()))
    return plotter._3d_surface_plot(
        x=scores_to_plot[:, 0].reshape((grid_size, grid_size)),
        y=scores_to_plot[:, 1].reshape((grid_size, grid_size)),
        z=ll_values.reshape((grid_size, grid_size)),
        title=title or "Log-likelihood",
        x_label=x_label or "Latent variable 1",
        y_label=y_label or "Latent variable 2",
        z_label="Log-likelihood",
        colorscale=colorscale,
    )


@torch.no_grad()
def information(
    plotter: Plotter,
    items: list[int] | None = None,
    latent_variables: tuple[int, ...] = (1,),
    degrees: list[int] | None = None,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    color: str | None = None,
    colorscale: str = DEFAULT_COLORSCALE,
    theta_range: tuple[float, float] | None = None,
    second_theta_range: tuple[float, float] | None = None,
    steps: int | None = None,
    fixed_thetas: torch.Tensor | None = None,
    rescale: bool = True,
) -> go.Figure:
    """Plot item or test Fisher information against one or two latent variables."""
    model_dim = plotter.model.latent_variables
    validate_plot_latent_args(model_dim, latent_variables, theta_range, second_theta_range)
    if degrees is None and model_dim > 1:
        raise ValueError("Degrees must be provided for multidimensional models.")
    if steps is None:
        steps = 100 if len(latent_variables) == 1 else 18

    latent_indices = [theta - 1 for theta in latent_variables]
    theta_grid = plotter._get_theta_grid_for_plotting(
        latent_variables,
        theta_range,
        second_theta_range,
        steps,
        fixed_thetas,
        latent_indices,
        rescale,
    )

    if theta_grid.shape[0] > 2000:
        logger.warning(
            "A large grid of latent variable values is used for plotting. This may take a while. Consider lowering the steps argument."
        )

    if rescale and plotter.model.scale:
        scores_to_plot = plotter.model.transform_theta(theta_grid)
    else:
        scores_to_plot = theta_grid[:, [var - 1 for var in latent_variables]]
        if scores_to_plot.dim() == 1:
            scores_to_plot = scores_to_plot.unsqueeze(1)

    if items is not None:
        item_mask = torch.zeros(plotter.model.items, dtype=torch.bool)
        item_mask[[item - 1 for item in items]] = 1
        info_values = plotter.model.information(
            theta_grid, item=True, degrees=degrees, rescale=rescale
        )[:, item_mask].sum(dim=1)
    else:
        info_values = plotter.model.information(
            theta_grid, item=False, degrees=degrees, rescale=rescale
        )

    if len(latent_variables) == 1:
        scores_to_plot.squeeze_()
        scores_to_plot, info_values = trim_monotonic_boundary(
            scores_to_plot, info_values.detach_().squeeze_()
        )
        return plotter._2d_line_plot(
            x=scores_to_plot,
            y=info_values,
            title=title or "Information",
            x_label=x_label or "Latent variable",
            y_label=y_label or "Information",
            color=color or None,
        )

    grid_size = int(np.sqrt(info_values.numel()))
    return plotter._3d_surface_plot(
        x=scores_to_plot[:, 0].reshape((grid_size, grid_size)),
        y=scores_to_plot[:, 1].reshape((grid_size, grid_size)),
        z=info_values.reshape((grid_size, grid_size)),
        title=title or "Information",
        x_label=x_label or "Latent variable 1",
        y_label=y_label or "Latent variable 2",
        z_label="Information",
        colorscale=colorscale,
    )


def expected_sum_score(
    plotter: Plotter,
    items: list[int] | None = None,
    latent_variables: tuple[int, ...] = (1,),
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    color: str | None = None,
    colorscale: str = DEFAULT_COLORSCALE,
    theta_range: tuple[float, float] | None = None,
    second_theta_range: tuple[float, float] | None = None,
    steps: int | None = None,
    fixed_thetas: torch.Tensor | None = None,
    rescale: bool = True,
) -> go.Figure:
    """Plot expected test or item sum score against one or two latent variables."""
    validate_plot_latent_args(
        plotter.model.latent_variables, latent_variables, theta_range, second_theta_range
    )
    if steps is None:
        steps = 100 if len(latent_variables) == 1 else 18

    latent_indices = [theta - 1 for theta in latent_variables]
    theta_grid = plotter._get_theta_grid_for_plotting(
        latent_variables,
        theta_range,
        second_theta_range,
        steps,
        fixed_thetas,
        latent_indices,
        rescale,
    )

    if items is not None:
        sum_scores = plotter.model.expected_scores(theta_grid, return_item_scores=True)[
            :, [item - 1 for item in items]
        ].sum(dim=1)
    else:
        sum_scores = plotter.model.expected_scores(theta_grid, return_item_scores=False)

    if rescale and plotter.model.scale:
        scores_to_plot = plotter.model.transform_theta(theta_grid)[:, latent_indices]
    else:
        scores_to_plot = theta_grid[:, [var - 1 for var in latent_variables]]
        if scores_to_plot.dim() == 1:
            scores_to_plot = scores_to_plot.unsqueeze(1)

    if items is not None and len(items) == 1:
        title = f"Expected score. Item {items[0]}" if title is None else title

    if len(latent_variables) == 1:
        if items is not None and len(items) == 1:
            y_label = "Expected item score" if y_label is None else y_label
        scores_to_plot.squeeze_()
        scores_to_plot, sum_scores = trim_monotonic_boundary(scores_to_plot, sum_scores)

        fig = plotter._2d_line_plot(
            x=scores_to_plot,
            y=sum_scores,
            title=title or "Expected sum score",
            x_label=x_label or "Latent variable",
            y_label=y_label or "Expected sum score",
            color=color or None,
        )
        fig.update_yaxes(range=[0, None])
        return fig

    grid_size = int(np.sqrt(sum_scores.numel()))
    return plotter._3d_surface_plot(
        x=scores_to_plot[:, 0].reshape((grid_size, grid_size)),
        y=scores_to_plot[:, 1].reshape((grid_size, grid_size)),
        z=sum_scores.reshape((grid_size, grid_size)),
        title=title or "Expected sum score",
        x_label=x_label or "Latent variable 1",
        y_label=y_label or "Latent variable 2",
        z_label="Expected sum score",
        colorscale=colorscale,
    )
