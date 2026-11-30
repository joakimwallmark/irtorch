from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch

if TYPE_CHECKING:
    from irtorch.plotter.plotter import Plotter

DEFAULT_COLORSCALE = "Greens"


def validate_plot_latent_args(
    model_dim: int,
    latent_variables: tuple[int, ...],
    theta_range: tuple[float, float] | None,
    second_theta_range: tuple[float, float] | None,
) -> None:
    """Validate common latent variable and theta-range arguments for 2D/3D plots."""
    if len(latent_variables) > 2:
        raise TypeError("Cannot plot more than two latent variables in one plot.")
    if len(latent_variables) > model_dim:
        raise TypeError(
            f"Cannot plot {len(latent_variables)} latent variables with a {model_dim}-dimensional model."
        )
    if not all(num <= model_dim for num in latent_variables):
        raise TypeError(
            f"The latent variables to plot need to be smaller than or equal to {model_dim} (the number of variabels in the model)."
        )
    if theta_range is not None and len(theta_range) != 2:
        raise TypeError("theta_range needs to have a length of 2.")
    if (
        len(latent_variables) == 1
        and second_theta_range is not None
        and len(second_theta_range) != 2
    ):
        raise TypeError("second_theta_range needs to have a length of 2 if specified.")


def trim_monotonic_boundary(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Trim duplicated minimum-boundary points produced by flat/reversed scale transformations."""
    min_indices = (x == x.min()).nonzero().flatten()
    if min_indices[-1] == len(x) - 1:  # if we have reversed theta scale
        start_idx = int(min_indices[0].item())
        return x[:start_idx], y[:start_idx]
    start_idx = int(min_indices[-1].item())
    return x[start_idx:], y[start_idx:]


def get_theta_grid_for_plotting(
    plotter: Plotter,
    latent_variables: tuple[int, ...],
    theta_range: tuple[float, float] | None,
    second_theta_range: tuple[float, float] | None,
    steps: int,
    fixed_thetas: torch.Tensor | None,
    latent_indices: list[int],
    rescale: bool,
) -> torch.Tensor:
    """Construct a 1D or 2D theta evaluation grid for plotting."""
    mask = torch.ones(plotter.model.latent_variables, dtype=torch.bool)
    mask[latent_indices] = False
    invertible = bool(len(plotter.model.scale)) and all(
        scale.invertible for scale in plotter.model.scale
    )
    algorithm = plotter.model.algorithm
    has_training_theta_scores = (
        plotter.model is not None
        and algorithm is not None
        and hasattr(algorithm, "training_theta_scores")
        and algorithm.training_theta_scores is not None
    )
    use_transformed_train_theta = invertible and rescale and has_training_theta_scores

    if (
        has_training_theta_scores
        and algorithm is not None
        and algorithm.training_theta_scores is not None
    ):
        if use_transformed_train_theta:
            theta_source = plotter.model.transform_theta(algorithm.training_theta_scores)
        else:
            theta_source = algorithm.training_theta_scores
    else:
        theta_source = None

    if fixed_thetas is None:
        if theta_source is not None:
            fixed_thetas = theta_source[:, mask].median(dim=0).values
        else:
            fixed_thetas = torch.zeros(plotter.model.latent_variables)[mask]

    if theta_range is None:
        if theta_source is not None:
            theta_range = (
                theta_source[:, latent_variables[0] - 1].min().item(),
                theta_source[:, latent_variables[0] - 1].max().item(),
            )
        else:
            theta_range = (-3.0, 3.0)

    if second_theta_range is None and len(latent_indices) > 1:
        if theta_source is not None:
            second_theta_range = (
                theta_source[:, latent_variables[1] - 1].min().item(),
                theta_source[:, latent_variables[1] - 1].max().item(),
            )
        else:
            second_theta_range = (-3.0, 3.0)

    latent_theta_1 = torch.linspace(theta_range[0], theta_range[1], steps=steps)
    if len(latent_indices) == 1:
        theta_grid = latent_theta_1.unsqueeze(1).repeat(1, plotter.model.latent_variables)
        theta_grid[:, mask] = fixed_thetas
    else:
        assert_second_range = second_theta_range if second_theta_range is not None else (-3.0, 3.0)
        latent_theta_2 = torch.linspace(assert_second_range[0], assert_second_range[1], steps=steps)
        latent_theta_1, latent_theta_2 = torch.meshgrid(
            latent_theta_1, latent_theta_2, indexing="ij"
        )
        theta_grid = torch.zeros(latent_theta_1.numel(), plotter.model.latent_variables)
        theta_grid[:, latent_indices[0]] = latent_theta_1.flatten()
        theta_grid[:, latent_indices[1]] = latent_theta_2.flatten()
        theta_grid[:, mask] = fixed_thetas

    if use_transformed_train_theta:
        theta_grid = plotter.model.inverse_transform_theta(theta_grid)
    return theta_grid


def line_plot_2d(
    x: torch.Tensor,
    y: torch.Tensor,
    title: str | None,
    x_label: str,
    y_label: str,
    color: str | None,
) -> go.Figure:
    """Create a styled 2D spline line plot."""
    df = pd.DataFrame(
        {
            "x": x.cpu().detach().numpy() if x.is_cuda else x.detach().numpy(),
            "y": y.cpu().detach().numpy() if y.is_cuda else y.detach().numpy(),
        }
    )
    fig = px.line(
        df,
        x="x",
        y="y",
        title=title,
        color_discrete_sequence=[color] if color is not None else None,
        line_shape="spline",
    )
    fig.update_layout(xaxis_title=x_label, yaxis_title=y_label)
    return fig


def surface_plot_3d(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    title: str | None,
    x_label: str,
    y_label: str,
    z_label: str,
    colorscale: str,
) -> go.Figure:
    """Create a styled 3D surface plot."""
    x_np = x.cpu().detach().numpy() if x.is_cuda else x.detach().numpy()
    y_np = y.cpu().detach().numpy() if y.is_cuda else y.detach().numpy()
    z_np = z.cpu().detach().numpy() if z.is_cuda else z.detach().numpy()
    fig = go.Figure(data=[go.Surface(z=z_np, x=x_np, y=y_np, colorscale=colorscale)])
    fig.update_layout(
        title=title,
        scene={
            "xaxis": {"title": x_label},
            "yaxis": {"title": y_label},
            "zaxis": {"title": z_label},
        },
    )
    return fig


def generate_grayscale_colors(n: int, start_color: str = "#b0b0b0") -> list[str]:
    """Generate a list of n hexadecimal grayscale colors from start_color to black."""
    start_rgb = np.array([int(start_color[i : i + 2], 16) for i in (1, 3, 5)])
    end_rgb = np.array([0, 0, 0])
    colors = [(start_rgb + (end_rgb - start_rgb) * i / (n - 1)).astype(int) for i in range(n)]
    return ["#" + "".join(f"{int(c):02x}" for c in color) for color in colors]
