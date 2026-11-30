from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch

from irtorch._internal_utils import entropy
from irtorch.plotter._primitives import (
    DEFAULT_COLORSCALE,
    trim_monotonic_boundary,
    validate_plot_latent_args,
)

if TYPE_CHECKING:
    from irtorch.plotter.plotter import Plotter


def item_entropy(
    plotter: Plotter,
    item: int,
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
    """Plot item response entropy against one or two latent variables."""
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

    mean_output = plotter.model(theta_grid)
    item_entropies = entropy(plotter.model.probabilities_from_output(mean_output))[:, item - 1]

    if rescale and plotter.model.scale:
        scores_to_plot = plotter.model.transform_theta(theta_grid)[:, latent_indices]
    else:
        scores_to_plot = theta_grid[:, [var - 1 for var in latent_variables]]
        if scores_to_plot.dim() == 1:
            scores_to_plot = scores_to_plot.unsqueeze(1)

    if len(latent_variables) == 1:
        scores_to_plot.squeeze_()
        scores_to_plot, item_entropies = trim_monotonic_boundary(scores_to_plot, item_entropies)
        fig = plotter._2d_line_plot(
            x=scores_to_plot,
            y=item_entropies,
            title=title or f"Item {item} entropy",
            x_label=x_label or "Latent variable",
            y_label=y_label or "Entropy",
            color=color or None,
        )
        fig.update_yaxes(range=[0, None])
        return fig

    grid_size = int(np.sqrt(item_entropies.numel()))
    return plotter._3d_surface_plot(
        x=scores_to_plot[:, 0].reshape((grid_size, grid_size)),
        y=scores_to_plot[:, 1].reshape((grid_size, grid_size)),
        z=item_entropies.reshape((grid_size, grid_size)),
        title=title or f"Item {item} entropy",
        x_label=x_label or "Latent variable 1",
        y_label=y_label or "Latent variable 2",
        z_label="Entropy",
        colorscale=colorscale,
    )


@torch.no_grad()
def item_latent_variable_relationships(
    plotter: Plotter,
    relationships: torch.Tensor | None = None,
    theta: torch.Tensor | None = None,
    title: str = "Relationships: Items vs. latent variables",
    x_label: str = "Latent variable",
    y_label: str = "Items",
    colorscale: str = DEFAULT_COLORSCALE,
) -> go.Figure:
    """Create a heatmap of item-to-latent-variable relationships."""
    if relationships is None:
        if theta is None:
            if (
                plotter.model.algorithm is not None
                and plotter.model.algorithm.training_theta_scores is not None
            ):
                theta = plotter.model.algorithm.training_theta_scores
            else:
                raise ValueError(
                    "relationships or theta need to be provided if there are no training theta scores."
                )
        relationships = plotter.model.expected_item_score_gradients(theta).mean(dim=0)

    relationships_np = relationships.numpy()

    df = pd.DataFrame(relationships_np)
    df.columns = [f"{i + 1}" for i in range(df.shape[1])]
    df.index = [f"Item {i + 1}" for i in range(df.shape[0])]

    fig = px.imshow(
        df,
        labels={"x": x_label, "y": y_label, "color": "Relationship"},
        x=df.columns,
        y=df.index,
        aspect="auto",
        title=title,
        color_continuous_scale=colorscale,
    )

    base_height = 200
    per_item_height = 20
    total_height = base_height + (per_item_height * 80)
    fig.update_layout(height=total_height, width=800)
    return fig


@torch.no_grad()
def item_probabilities(
    plotter: Plotter,
    item: int,
    latent_variables: tuple[int, ...] = (1,),
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    theta_range: tuple[float, float] | None = None,
    second_theta_range: tuple[float, float] | None = None,
    steps: int | None = None,
    fixed_thetas: torch.Tensor | None = None,
    plot_group_fit: bool = False,
    group_fit_groups: int = 10,
    group_fit_data: torch.Tensor | None = None,
    group_fit_population_theta: torch.Tensor | None = None,
    theta_estimation: str = "ML",
    grayscale: bool = False,
    plot_derivative: bool = False,
    rescale: bool = True,
) -> go.Figure:
    """Plot 2D or 3D item response functions (IRFs) with optional group-fit overlays."""
    model_dim = plotter.model.latent_variables
    validate_plot_latent_args(model_dim, latent_variables, theta_range, second_theta_range)
    if plot_group_fit and model_dim > 1:
        raise TypeError(
            "Group fit plots are only supported for unidimensional models with one latent variable"
        )
    if steps is None:
        steps = 200 if len(latent_variables) == 1 else 25

    latent_indices = [theta - 1 for theta in latent_variables]

    mask = torch.ones(model_dim, dtype=torch.bool)
    mask[latent_indices] = False
    if fixed_thetas is None:
        if (
            plotter.model.algorithm is not None
            and hasattr(plotter.model.algorithm, "training_theta_scores")
            and plotter.model.algorithm.training_theta_scores is not None
        ):
            fixed_thetas = (
                plotter.model.algorithm.training_theta_scores[:, mask].median(dim=0).values
            )
        else:
            fixed_thetas = torch.zeros(model_dim)[mask]
    elif len(fixed_thetas) != model_dim - len(latent_variables):
        raise TypeError(
            "If specified, the number of fixed latent variables needs to be the same as the number of variables in the model not used for plotting."
        )

    theta_grid = plotter._get_theta_grid_for_plotting(
        latent_variables,
        theta_range,
        second_theta_range,
        steps,
        fixed_thetas,
        latent_indices,
        rescale,
    )

    if rescale and plotter.model.scale:
        scores_to_plot = plotter.model.transform_theta(theta_grid)
    else:
        scores_to_plot = theta_grid

    if plot_derivative and len(latent_variables) == 1:
        prob_matrix = plotter.model.probability_gradients(theta_grid, rescale)[
            :, item - 1, : plotter.model.item_categories[item - 1], latent_variables[0] - 1
        ]
    else:
        prob_matrix = plotter.model.item_probabilities(theta_grid)[
            :, item - 1, : plotter.model.item_categories[item - 1]
        ]

    if len(latent_variables) == 1:
        group_probs_data: torch.Tensor | None = None
        group_probs_model: torch.Tensor | None = None
        latent_group_means: torch.Tensor | None = None
        if plot_group_fit:
            (
                group_probs_data,
                group_probs_model,
                latent_group_means,
            ) = plotter.model.evaluate.latent_group_probabilities(
                data=group_fit_data,
                theta=group_fit_population_theta,
                rescale=rescale,
                latent_variable=latent_variables[0],
                groups=group_fit_groups,
                theta_estimation=theta_estimation,
            )

            group_probs_data = group_probs_data[
                :, item - 1, 0 : plotter.model.item_categories[item - 1]
            ]
            group_probs_model = group_probs_model[
                :, item - 1, 0 : plotter.model.item_categories[item - 1]
            ]

        return plotter._item_probabilities_plot(
            scores_to_plot[:, latent_indices[0]],
            prob_matrix,
            latent_group_means,
            group_probs_data,
            group_probs_model,
            title=title or f"IRF - Item {item}",
            x_label=x_label or "Latent variable",
            y_label=y_label or "Probability",
            grayscale=grayscale,
        )

    return plotter._item_probabilities_3dplot(
        scores_to_plot[:, latent_indices[0]],
        scores_to_plot[:, latent_indices[1]],
        prob_matrix,
        title=title or f"IRF - Item {item}",
        x_label=x_label or f"Latent variable {latent_variables[0]}",
        y_label=y_label or f"Latent variable {latent_variables[1]}",
        z_label="Probability",
        grayscale=grayscale,
    )


def item_probabilities_plot(
    plotter: Plotter,
    latent_scores: torch.Tensor,
    prob_matrix: torch.Tensor,
    latent_group_means: torch.Tensor | None = None,
    group_probs_data: torch.Tensor | None = None,
    group_probs_model: torch.Tensor | None = None,
    x_label: str = "Latent variable",
    y_label: str = "Probability",
    title: str = "IRF",
    grayscale: bool = False,
) -> go.Figure:
    """Build a 2D Plotly figure for item category probability curves."""
    latent_scores, prob_matrix = trim_monotonic_boundary(latent_scores, prob_matrix)

    latent_scores_np = latent_scores.cpu().numpy()
    prob_matrix_np = prob_matrix.cpu().numpy()
    latent_group_means_np = (
        latent_group_means.cpu().numpy() if latent_group_means is not None else None
    )
    group_probs_data_np = group_probs_data.cpu().numpy() if group_probs_data is not None else None
    group_probs_model_np = (
        group_probs_model.cpu().numpy() if group_probs_model is not None else None
    )

    fig = go.Figure()
    num_categories = prob_matrix_np.shape[1]

    if grayscale:
        colors = plotter._generate_grayscale_colors(num_categories)
    else:
        colors = px.colors.qualitative.Plotly

    if len(colors) < num_categories:
        colors = colors * (num_categories // len(colors) + 1)

    for i in range(prob_matrix_np.shape[1]):
        response_text = f"Option {i + 1}" if plotter.model.mc_correct is not None else f"{i}"
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=latent_scores_np,
                y=prob_matrix_np[:, i],
                mode="lines",
                name=response_text,
                line={"color": color},
            )
        )

        if (
            latent_group_means_np is not None
            and group_probs_data_np is not None
            and group_probs_model_np is not None
        ):
            fig.add_trace(
                go.Scatter(
                    x=latent_group_means_np,
                    y=group_probs_data_np[:, i],
                    mode="markers",
                    name="Data",
                    marker={"symbol": "circle-open", "color": color},
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=latent_group_means_np,
                    y=group_probs_model_np[:, i],
                    mode="markers",
                    name="Model",
                    marker={"symbol": "circle", "color": color},
                )
            )

    legend_title = "Item response" if plotter.model.mc_correct is not None else "Score"
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        legend_title=legend_title,
    )
    return fig


def item_probabilities_3dplot(
    plotter: Plotter,
    latent_variable_x: torch.Tensor,
    latent_variable_y: torch.Tensor,
    prob_matrix: torch.Tensor,
    title: str = "IRF",
    x_label: str = "Latent variable",
    y_label: str = "Latent variable",
    z_label: str = "Probability",
    grayscale: bool = False,
) -> go.Figure:
    """Build a 3D Plotly surface figure for item response category probabilities."""
    latent_variable_x_np = latent_variable_x.cpu().numpy()
    latent_variable_y_np = latent_variable_y.cpu().numpy()
    prob_matrix_np = prob_matrix.cpu().numpy()
    steps = int(np.sqrt(len(latent_variable_x_np)))
    num_responses = prob_matrix_np.shape[1]

    x = np.array(latent_variable_x_np).reshape((steps, steps))
    y = np.array(latent_variable_y_np).reshape((steps, steps))

    if grayscale:
        colors = plotter._generate_grayscale_colors(num_responses)
    else:
        colors = px.colors.qualitative.Plotly

    if len(colors) < num_responses:
        colors += colors * (num_responses // len(colors) + 1)

    fig = go.Figure()
    for response_category in range(num_responses):
        z = prob_matrix_np[:, response_category].reshape((steps, steps))
        fig.add_trace(
            go.Surface(
                x=x,
                y=y,
                z=z,
                name=f"Response {response_category}",
                showscale=False,
                colorscale=[
                    (0, colors[response_category % len(colors)]),
                    (1, colors[response_category % len(colors)]),
                ],
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker={"size": 10, "color": colors[response_category % len(colors)]},
                showlegend=True,
                name=f"Response {response_category}",
            )
        )

    fig.update_layout(
        title=title,
        scene={
            "xaxis_title": x_label,
            "yaxis_title": y_label,
            "zaxis_title": z_label,
        },
        legend_title="Item responses",
        autosize=True,
    )
    return fig
