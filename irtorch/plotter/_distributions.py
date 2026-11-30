from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch

from irtorch.estimation_algorithms import AE, VAE
from irtorch.plotter._primitives import DEFAULT_COLORSCALE

if TYPE_CHECKING:
    from irtorch.plotter.plotter import Plotter

logger = logging.getLogger("irtorch")


def training_history(plotter: Plotter) -> go.Figure:
    """Plot training and validation loss history for a fitted model."""
    if plotter.model.algorithm is None or all(
        len(val) == 0 for val in plotter.model.algorithm.training_history.values()
    ):
        logger.error("Model has not been trained yet")
        raise AttributeError("Model has not been trained yet")

    history = plotter.model.algorithm.training_history
    data_frames = []

    if isinstance(plotter.model.algorithm, (AE, VAE)):
        x_label = "Iteration interval"
    else:
        x_label = "Iteration"

    if "train_loss" in history and len(history["train_loss"]) > 0:
        train_df = pd.DataFrame(
            {
                x_label: range(1, len(history["train_loss"]) + 1),
                "Loss": history["train_loss"],
                "Type": "Training",
            }
        )
        data_frames.append(train_df)

    if "validation_loss" in history and len(history["validation_loss"]) > 0:
        validation_df = pd.DataFrame(
            {
                x_label: range(1, len(history["validation_loss"]) + 1),
                "Loss": history["validation_loss"],
                "Type": "Validation",
            }
        )
        data_frames.append(validation_df)

    if not data_frames:
        raise ValueError("No training or validation loss data available for plotting.")

    plot_df = pd.concat(data_frames)

    fig = px.line(
        plot_df,
        x=x_label,
        y="Loss",
        color="Type",
        labels={"Loss": "Loss", x_label: x_label},
        title="Training History",
    )

    if plot_df["Type"].nunique() > 1:
        fig.update_layout(showlegend=True)
    else:
        fig.update_layout(showlegend=False)

    return fig


@torch.no_grad()
def latent_score_distribution(
    plotter: Plotter,
    scores_to_plot: torch.Tensor | None = None,
    population_data: torch.Tensor | None = None,
    latent_variables: tuple[int, ...] = (1,),
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    color: str | None = None,
    contour_colorscale: str = DEFAULT_COLORSCALE,
    contour_plot_bins: int | None = None,
    rescale: bool = True,
    **kwargs,
) -> go.Figure:
    """Plot 1D histogram or 2D contour distribution of latent scores."""
    if len(latent_variables) > 2:
        raise ValueError(
            "Can only plot 1 or 2 latent variables. Select a subset using the latent_variables argument."
        )
    if len(latent_variables) > plotter.model.latent_variables:
        raise ValueError(
            f"Cannot plot {len(latent_variables)} dimensions. "
            f"Fitted model is a {plotter.model.latent_variables} dimensional model."
        )
    if max(latent_variables) > plotter.model.latent_variables:
        raise ValueError(
            f"Cannot plot latent variable {latent_variables}. "
            f"Fitted model is a {plotter.model.latent_variables} dimensional model."
        )

    if scores_to_plot is None:
        if population_data is None:
            if plotter.model.algorithm is None or plotter.model.algorithm.train_data is None:
                raise AttributeError("Model has not been trained yet")
            population_data = plotter.model.algorithm.train_data
        else:
            population_data = population_data.contiguous()

        computed = plotter.model.latent_scores(data=population_data, rescale=rescale, **kwargs)
        scores = computed[0] if isinstance(computed, tuple) else computed
    else:
        scores = scores_to_plot

    if scores[:, [i - 1 for i in latent_variables]].shape[1] > 1:
        x_label = x_label or f"Latent variable {latent_variables[0]}"
        y_label = y_label or f"Latent variable {latent_variables[1]}"

    return plotter._distribution_plot(
        latent_scores=scores[:, [i - 1 for i in latent_variables]],
        title=title,
        x_label=x_label,
        y_label=y_label,
        color=color,
        contour_colorscale=contour_colorscale,
        contour_plot_bins=contour_plot_bins,
    )


def distribution_plot(
    plotter: Plotter,
    latent_scores: torch.Tensor,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    color: str | None = None,
    contour_colorscale: str = DEFAULT_COLORSCALE,
    contour_plot_bins: int | None = None,
) -> go.Figure:
    """Dispatch to 1D histogram or 2D contour plot for latent score distributions."""
    latent_scores_np = latent_scores.cpu().numpy()
    latent_variables = latent_scores_np.shape[1]

    if latent_variables > 2:
        raise ValueError("Can not plot for more than two latent score dimensions.")

    if latent_variables == 1:
        if x_label is None:
            x_label = "Latent variable"
        return plotter._single_latent_variable_distribution_plot(
            latent_scores_np.squeeze(), title, x_label, color
        )

    if x_label is None:
        x_label = "Latent variable 1"
    if y_label is None:
        y_label = "Latent variable 2"
    return plotter._two_latent_variables_distribution_plot(
        latent_scores_np, title, x_label, y_label, contour_colorscale, contour_plot_bins
    )


def single_latent_variable_distribution_plot(
    scores: np.ndarray, title: str | None, x_label: str, color: str | None
) -> go.Figure:
    """Plot a 1D histogram with marginal box plot."""
    df = pd.DataFrame(scores, columns=["values"])
    histogram_kwargs: dict[str, object] = {"x": "values", "marginal": "box"}
    if color:
        histogram_kwargs["color_discrete_sequence"] = [color]
    fig = px.histogram(df, **histogram_kwargs)
    fig.update_layout(title=title, xaxis_title=x_label)
    return fig


def two_latent_variables_distribution_plot(
    scores: np.ndarray,
    title: str | None,
    x_label: str,
    y_label: str,
    contour_colorscale: str,
    contour_plot_bins: int | None,
) -> go.Figure:
    """Plot a 2D density contour from a 2D histogram."""
    if contour_plot_bins is None:
        contour_plot_bins = int(np.log2(scores.shape[0])) + 1  # Sturges' Rule
    histogram2d, x_edges, y_edges = np.histogram2d(
        scores[:, 0], scores[:, 1], bins=contour_plot_bins, density=True
    )
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    fig = go.Figure(
        data=go.Contour(
            z=histogram2d.T,
            x=x_centers,
            y=y_centers,
            colorscale=contour_colorscale,
        )
    )
    fig.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label)
    return fig


@torch.no_grad()
def scale_transformations(
    plotter: Plotter,
    input_latent_variable: int = 1,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    color: str | None = None,
    colorscale: str = DEFAULT_COLORSCALE,
    input_theta_range: tuple[float, float] | None = None,
    steps: int | None = None,
    fixed_thetas: torch.Tensor | None = None,
) -> go.Figure:
    """Plot original vs. transformed latent variable scales."""
    del colorscale  # retained in public signature for API compatibility
    model_dim = plotter.model.latent_variables
    if input_latent_variable > model_dim:
        raise TypeError(
            f"Cannot plot latent variable {input_latent_variable} with a {model_dim}-dimensional model."
        )
    if input_theta_range is not None and len(input_theta_range) != 2:
        raise TypeError("input_theta_range needs to have a length of 2.")
    if steps is None:
        steps = 100

    theta_grid = plotter._get_theta_grid_for_plotting(
        (input_latent_variable,),
        input_theta_range,
        None,
        steps,
        fixed_thetas,
        [input_latent_variable - 1],
        rescale=False,
    )

    if plotter.model.scale:
        transformed_theta = plotter.model.transform_theta(theta_grid)
    else:
        raise ValueError("No scale transformations available.")

    original_vals = theta_grid[:, input_latent_variable - 1]
    fig = go.Figure()
    default_colors = px.colors.qualitative.Plotly
    for i in range(model_dim):
        trace_color = color if color is not None else default_colors[i % len(default_colors)]
        fig.add_trace(
            go.Scatter(
                x=original_vals.cpu().detach().numpy(),
                y=transformed_theta[:, i].cpu().detach().numpy(),
                mode="lines",
                name=f"Latent variable {i + 1}",
                line={"color": trace_color},
            )
        )
    fig.update_layout(
        title=title or "Scale Transformation(s)",
        xaxis_title=x_label or "Original scale",
        yaxis_title=y_label or "Transformed scale",
        legend_title="Transformed latent variable",
    )
    return fig
