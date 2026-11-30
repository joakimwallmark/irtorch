from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import torch

from irtorch._internal_utils import entropy
from irtorch.estimation_algorithms import AE, VAE
from irtorch.plotter._primitives import (
    DEFAULT_COLORSCALE,
    build_theta_grid,
    generate_grayscale_colors,
    line_plot_2d,
    surface_plot_3d,
    trim_monotonic_boundary,
    validate_plot_latent_args,
)

if TYPE_CHECKING:
    from irtorch.models.base_irt_model import BaseIRTModel

pio.templates.default = "plotly_white"
logger = logging.getLogger("irtorch")


class Plotter:
    """
    Class for producing various plots from an IRT model.
    A fitted :doc:`model <irt_models>` typically holds an instance of this class in its `plot` property.
    Thus the methods can be accessed through `model.plot.method_name()`.

    Parameters
    ----------
    model : BaseIRTModel
        The IRT model to use for plotting.
    """

    def __init__(self, model: BaseIRTModel):
        self.model = model
        self.linewidth = 2.5
        self.markersize = 9

    def training_history(self) -> go.Figure:
        """
        Plots the training history of the model.

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        if self.model.algorithm is None or all(
            len(val) == 0 for val in self.model.algorithm.training_history.values()
        ):
            logger.error("Model has not been trained yet")
            raise AttributeError("Model has not been trained yet")

        history = self.model.algorithm.training_history
        data_frames = []

        if isinstance(self.model.algorithm, (AE, VAE)):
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
        self,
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
        """
        Plots the distribution of latent scores.

        Parameters
        ----------
        scores_to_plot : torch.Tensor, optional
            If provided, the requested latent variable distributions are plotted directly.
            If None, scores are computed from the population data or the model training data. (default is None)
        population_data : torch.Tensor, optional
            The data used to compute the latent scores. If None, uses the training data. (default is None)
        latent_variables : tuple[int, ...], optional
            The latent dimensions to include in the plot. (default is (1,))
        title : str, optional
            The title for the plot. (default is None)
        x_label : str, optional
            The label for the X-axis. (default is None and uses "Latent variable" for one latent variable and "Latent variable 1" for two latent variables)
        y_label : str, optional
            The label for the Y-axis. (default is None and uses "Density" for one latent variable and "Latent variable 2" for two latent variables)
        color : str, optional
            The color to use for plots with one latent variable. (default is None and uses the default color sequence for the plotly_white template)
        contour_colorscale : str, optional
            Sets the colorscale for the multiple latent variable contour plots. See https://plotly.com/python/builtin-colorscales/ (default is "Greens")
        contour_plot_bins : int, optional
            The number of histogram bins to use for creating the contour plot. (default is None and uses Sturges' Rule)
        rescale : bool, optional
            Whether to plot the transformed latent scores if a transformation scale exists. (default is True)
        **kwargs : dict, optional
            Additional keyword arguments to be passed to :meth:`irtorch.models.BaseIRTModel.latent_scores` if scores_to_plot is not provided.

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        if len(latent_variables) > 2:
            raise ValueError(
                "Can only plot 1 or 2 latent variables. Select a subset using the latent_variables argument."
            )
        if len(latent_variables) > self.model.latent_variables:
            raise ValueError(
                f"Cannot plot {len(latent_variables)} dimensions. "
                f"Fitted model is a {self.model.latent_variables} dimensional model."
            )
        if max(latent_variables) > self.model.latent_variables:
            raise ValueError(
                f"Cannot plot latent variable {latent_variables}. "
                f"Fitted model is a {self.model.latent_variables} dimensional model."
            )

        if scores_to_plot is None:
            if population_data is None:
                if self.model.algorithm is None or self.model.algorithm.train_data is None:
                    raise AttributeError("Model has not been trained yet")
                population_data = self.model.algorithm.train_data
            else:
                population_data = population_data.contiguous()

            computed = self.model.latent_scores(data=population_data, rescale=rescale, **kwargs)
            scores = computed[0] if isinstance(computed, tuple) else computed
        else:
            scores = scores_to_plot

        if scores[:, [i - 1 for i in latent_variables]].shape[1] > 1:
            x_label = x_label or f"Latent variable {latent_variables[0]}"
            y_label = y_label or f"Latent variable {latent_variables[1]}"

        return self._distribution_plot(
            latent_scores=scores[:, [i - 1 for i in latent_variables]],
            title=title,
            x_label=x_label,
            y_label=y_label,
            color=color,
            contour_colorscale=contour_colorscale,
            contour_plot_bins=contour_plot_bins,
        )

    def item_entropy(
        self,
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
        """
        Plot the entropy of an item against the latent variable(s).

        Parameters
        ----------
        item : int
            The item for which to plot the entropy.
        latent_variables : tuple[int], optional
            The latent variables to plot. (default is (1,))
        title : str, optional
            The title for the plot. (default is None and prints "Item {item} entropy")
        x_label : str, optional
            The label for the X-axis. (default is None and uses "Latent variable" for one latent variable and "Latent variable 1" for two latent variables)
        y_label : str, optional
            The label for the Y-axis. (default is None and uses 'Entropy' for one latent variable, and "Latent variable 2" for two latent variables)
        color : str, optional
            The color to use for plots with one latent variable. (default is None and uses the default color sequence for the plotly_white template)
        colorscale : str, optional
            Sets the colorscale for the multiple latent variable surface plots. See https://plotly.com/python/builtin-colorscales/ (default is "Greens")
        theta_range : tuple[float, float], optional
            The theta range for plotting. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        second_theta_range : tuple[float, float], optional
            The range for plotting for the second latent variable. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        steps : int, optional
            The number of steps along each theta axis to construct the latent variable grid for which the sum score is evaluated at. (default is None and uses 100 for one latent variable and 18 for two latent variables)
        fixed_thetas: torch.Tensor, optional
            Only for multdimensional models. Fixed values for latent space variable not plotted. (default is None and uses the medians in the training data)
        rescale : bool, optional
            Whether to plot the transformed latent scores if a transformation scale exists. (default is True)

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        validate_plot_latent_args(
            self.model.latent_variables, latent_variables, theta_range, second_theta_range
        )
        if steps is None:
            steps = 100 if len(latent_variables) == 1 else 18

        latent_indices = [theta - 1 for theta in latent_variables]
        theta_grid = build_theta_grid(
            self.model,
            latent_variables,
            theta_range,
            second_theta_range,
            steps,
            fixed_thetas,
            latent_indices,
            rescale,
        )

        mean_output = self.model(theta_grid)
        item_entropies = entropy(self.model.probabilities_from_output(mean_output))[:, item - 1]

        if rescale and self.model.scale:
            scores_to_plot = self.model.transform_theta(theta_grid)[:, latent_indices]
        else:
            scores_to_plot = theta_grid[:, [var - 1 for var in latent_variables]]
            if scores_to_plot.dim() == 1:
                scores_to_plot = scores_to_plot.unsqueeze(1)

        if len(latent_variables) == 1:
            scores_to_plot.squeeze_()
            scores_to_plot, item_entropies = trim_monotonic_boundary(scores_to_plot, item_entropies)
            fig = line_plot_2d(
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
        return surface_plot_3d(
            x=scores_to_plot[:, 0].reshape((grid_size, grid_size)),
            y=scores_to_plot[:, 1].reshape((grid_size, grid_size)),
            z=item_entropies.reshape((grid_size, grid_size)),
            title=title or f"Item {item} entropy",
            x_label=x_label or "Latent variable 1",
            y_label=y_label or "Latent variable 2",
            z_label="Entropy",
            colorscale=colorscale,
        )

    def log_likelihood(
        self,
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
        """
        Plots the log-likelihood function against the latent variable(s) for the supplied response pattern.

        Parameters
        ----------
        data : torch.Tensor
            The response data. Needs to be a one row tensor with the same number of columns as the model has items.
        latent_variables : tuple[int], optional
            The latent variables to plot. (default is (1,))
        items : list[int], optional
            The items to consider for computing the log-likelihood. If None, all items in the model are used. (default is None)
        expected_sum_score : bool, optional
            Whether to plot the log-likelihood against the expected sum score instead of the latent variable(s). (default is False)
        title : str, optional
            The title for the plot. (default is None)
        x_label : str, optional
            The label for the X-axis. (default is None and uses "Latent variable" for one latent variable and "Latent variable 1" for two latent variables)
        y_label : str, optional
            The label for the Y-axis. (default is None and uses "Information" for one latent variable and "Latent variable 2" for two latent variables)
        color : str, optional
            The color to use for plots with one latent variable. (default is None and uses the default color sequence for the plotly_white template)
        colorscale : str, optional
            Sets the colorscale for the multiple latent variable surface plots. See https://plotly.com/python/builtin-colorscales/ (default is "Greens")
        theta_range : tuple[float, float], optional
            The theta range for plotting. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        second_theta_range : tuple[float, float], optional
            The range for plotting for the second latent variable. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        steps : int, optional
            The number of steps along each theta axis to construct the latent variable grid for which information is evaluated at. (default is None and uses 100 for one latent variable and 18 for two latent variables)
        fixed_thetas: torch.Tensor, optional
            Only for multdimensional models. Fixed values for latent space variable not plotted. (default is None and uses the medians in the training data)
        rescale : bool, optional
            Whether to plot the transformed latent scores if a transformation scale exists. (default is True)

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        validate_plot_latent_args(
            self.model.latent_variables, latent_variables, theta_range, second_theta_range
        )
        if steps is None:
            steps = 100 if len(latent_variables) == 1 else 18

        latent_indices = [theta - 1 for theta in latent_variables]
        theta_grid = build_theta_grid(
            self.model,
            latent_variables,
            theta_range,
            second_theta_range,
            steps,
            fixed_thetas,
            latent_indices,
            rescale,
        )

        if expected_sum_score:
            scores_to_plot = self.model.expected_scores(
                theta_grid, return_item_scores=False
            ).unsqueeze(1)
        elif rescale and self.model.scale:
            scores_to_plot = self.model.transform_theta(theta_grid)[:, latent_indices]
        else:
            scores_to_plot = theta_grid[:, [var - 1 for var in latent_variables]]
            if scores_to_plot.dim() == 1:
                scores_to_plot = scores_to_plot.unsqueeze(1)

        duplicated_data = data.repeat(theta_grid.shape[0], 1)
        ll_values = self.model.evaluate.log_likelihood(
            duplicated_data, theta_grid, reduction="none"
        )
        if items is not None:
            item_mask = torch.zeros(self.model.items, dtype=torch.bool)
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

            fig = line_plot_2d(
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
        return surface_plot_3d(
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
    def item_latent_variable_relationships(
        self,
        relationships: torch.Tensor | None = None,
        theta: torch.Tensor | None = None,
        title: str = "Relationships: Items vs. latent variables",
        x_label: str = "Latent variable",
        y_label: str = "Items",
        colorscale: str = DEFAULT_COLORSCALE,
    ) -> go.Figure:
        """
        Create a heatmap of item-latent variable relationships. Uses :meth:`irtorch.models.BaseIRTModel.expected_item_score_gradients` to compute the relationships if not provided.

        Parameters
        ----------
        relationships : torch.Tensor
            A tensor of item-latent variable relationships. Each row represents an item and each column represents a latent variable.
            If not provided, the relationships are computed using :meth:`irtorch.models.BaseIRTModel.expected_item_score_gradients`.
        theta : torch.Tensor, optional
            The theta scores to use for computing the relationships. Need to be on the original theta scale.
            If not provided, the training theta scores are used. (default is None)
        title : str, optional
            The title for the plot. (default is "Relationships: Items vs. latent variables")
        x_label : str, optional
            The label for the X-axis. (default is "Latent variable")
        y_label : str, optional
            The label for the Y-axis. (default is "Items")
        colorscale : str, optional
            Sets the colorscale figure. See https://plotly.com/python/builtin-colorscales/ (default is "Greens")

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        if relationships is None:
            if theta is None:
                if (
                    self.model.algorithm is not None
                    and self.model.algorithm.training_theta_scores is not None
                ):
                    theta = self.model.algorithm.training_theta_scores
                else:
                    raise ValueError(
                        "relationships or theta need to be provided if there are no training theta scores."
                    )
            relationships = self.model.expected_item_score_gradients(theta).mean(dim=0)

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
        self,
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
        """
        Plots the item probability curves for a given item. Supports 2D and 3D plots.

        Parameters
        ----------
        item : int
            The item to plot (starts from 1).
        latent_variables : tuple, optional
            The latent variables to plot. (default is (1,))
        title : str, optional
            The title for the plot. (default is None and uses "IRF - Item {item}")
        x_label : str, optional
            The label for the X-axis. (default is None and uses "Latent variable" for one latent variable and "Latent variable 1" for two latent variables)
        y_label : str, optional
            The label for the Y-axis. (default is None and uses "Probability")
        theta_range : tuple, optional
            The theta range for plotting. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        second_theta_range : tuple, optional
            The range for plotting for the second latent variable. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        steps : int, optional
            The number of steps along each theta axis used for probability evaluation. (default is None and uses 200 for one latent variable and 25 for two latent variables)
        fixed_thetas: torch.Tensor, optional
            Only for multdimensional models. Fixed values for latent space variable not plotted. (default is None and uses the medians in the training data)
        plot_group_fit : bool, optional
            Plot group average probabilities to assess fit. (default is False)
        group_fit_groups : int, optional
            Only for plot_group_fit = True. The number of groups. (default is 10)
        group_fit_data: torch.Tensor, optional
            Only for plot_group_fit = True. The data used for group fit plots. Uses training data if not provided. (default is None)
        group_fit_population_theta : torch.Tensor, optional
            Only for plot_group_fit = True. The theta scores corresponding to group_fit_data. Will be estimated using group_theta_estimation if not provided. (default is None)
        theta_estimation : str, optional
            Only for plot_group_fit = True. The estimation method for theta. Can be 'NN', 'ML', 'EAP' or 'MAP' for neural network, maximum likelihood, expected a posteriori or maximum a posteriori respectively. (default is 'ML')
        grayscale : bool, optional
            Plot the item probability curves in grey scale. (default is False)
        plot_derivative : bool, optional
            Plot the first derivative of the item probability curves. Only for plots with one latent variable. (default is False)
        rescale : bool, optional
            Whether to plot the transformed latent scores if a transformation scale exists. (default is True)

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        model_dim = self.model.latent_variables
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
                self.model.algorithm is not None
                and hasattr(self.model.algorithm, "training_theta_scores")
                and self.model.algorithm.training_theta_scores is not None
            ):
                fixed_thetas = (
                    self.model.algorithm.training_theta_scores[:, mask].median(dim=0).values
                )
            else:
                fixed_thetas = torch.zeros(model_dim)[mask]
        elif len(fixed_thetas) != model_dim - len(latent_variables):
            raise TypeError(
                "If specified, the number of fixed latent variables needs to be the same as the number of variables in the model not used for plotting."
            )

        theta_grid = build_theta_grid(
            self.model,
            latent_variables,
            theta_range,
            second_theta_range,
            steps,
            fixed_thetas,
            latent_indices,
            rescale,
        )

        if rescale and self.model.scale:
            scores_to_plot = self.model.transform_theta(theta_grid)
        else:
            scores_to_plot = theta_grid

        if plot_derivative and len(latent_variables) == 1:
            prob_matrix = self.model.probability_gradients(theta_grid, rescale)[
                :, item - 1, : self.model.item_categories[item - 1], latent_variables[0] - 1
            ]
        else:
            prob_matrix = self.model.item_probabilities(theta_grid)[
                :, item - 1, : self.model.item_categories[item - 1]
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
                ) = self.model.evaluate.latent_group_probabilities(
                    data=group_fit_data,
                    theta=group_fit_population_theta,
                    rescale=rescale,
                    latent_variable=latent_variables[0],
                    groups=group_fit_groups,
                    theta_estimation=theta_estimation,
                )

                group_probs_data = group_probs_data[
                    :, item - 1, 0 : self.model.item_categories[item - 1]
                ]
                group_probs_model = group_probs_model[
                    :, item - 1, 0 : self.model.item_categories[item - 1]
                ]

            return self._item_probabilities_plot(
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

        return self._item_probabilities_3dplot(
            scores_to_plot[:, latent_indices[0]],
            scores_to_plot[:, latent_indices[1]],
            prob_matrix,
            title=title or f"IRF - Item {item}",
            x_label=x_label or f"Latent variable {latent_variables[0]}",
            y_label=y_label or f"Latent variable {latent_variables[1]}",
            z_label="Probability",
            grayscale=grayscale,
        )

    @torch.no_grad()
    def information(
        self,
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
        """
        Plots the Fisher information function against the latent variable(s).
        Supports both item and test information.

        Parameters
        ----------
        items : list[int], optional
            The items to plot. If None, the full test information is plotted. (default is None)
        latent_variables : tuple[int], optional
            The latent variables to plot. (default is (1,))
        degrees : list[int], optional
            A list of angles in degrees between 0 and 90. One degree for each latent variable.
            Only applicable when the model is multidimensional.
            Information will be computed in the direction of the angles. (default is None)
        title : str, optional
            The title for the plot. (default is None)
        x_label : str, optional
            The label for the X-axis. (default is None and uses "Latent variable" for one latent variable and "Latent variable 1" for two latent variables)
        y_label : str, optional
            The label for the Y-axis. (default is None and uses "Information" for one latent variable and "Latent variable 2" for two latent variables)
        color : str, optional
            The color to use for plots with one latent variable. (default is None and uses the default color sequence for the plotly_white template)
        colorscale : str, optional
            Sets the colorscale for the multiple latent variable surface plots. See https://plotly.com/python/builtin-colorscales/ (default is "Greens")
        theta_range : tuple[float, float], optional
            The theta range for plotting. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        second_theta_range : tuple[float, float], optional
            The range for plotting for the second latent variable. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        steps : int, optional
            The number of steps along each theta axis to construct the latent variable grid for which information is evaluated at. (default is None and uses 100 for one latent variable and 18 for two latent variables)
        fixed_thetas: torch.Tensor, optional
            Only for multdimensional models. Fixed values for latent space variable not plotted. (default is None and uses the medians in the training data)
        rescale : bool, optional
            Whether to plot the transformed latent scores if a transformation scale exists. (default is True)

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        model_dim = self.model.latent_variables
        validate_plot_latent_args(model_dim, latent_variables, theta_range, second_theta_range)
        if degrees is None and model_dim > 1:
            raise ValueError("Degrees must be provided for multidimensional models.")
        if steps is None:
            steps = 100 if len(latent_variables) == 1 else 18

        latent_indices = [theta - 1 for theta in latent_variables]
        theta_grid = build_theta_grid(
            self.model,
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

        if rescale and self.model.scale:
            scores_to_plot = self.model.transform_theta(theta_grid)
        else:
            scores_to_plot = theta_grid[:, [var - 1 for var in latent_variables]]
            if scores_to_plot.dim() == 1:
                scores_to_plot = scores_to_plot.unsqueeze(1)

        if items is not None:
            item_mask = torch.zeros(self.model.items, dtype=torch.bool)
            item_mask[[item - 1 for item in items]] = 1
            info_values = self.model.information(
                theta_grid, item=True, degrees=degrees, rescale=rescale
            )[:, item_mask].sum(dim=1)
        else:
            info_values = self.model.information(
                theta_grid, item=False, degrees=degrees, rescale=rescale
            )

        if len(latent_variables) == 1:
            scores_to_plot.squeeze_()
            scores_to_plot, info_values = trim_monotonic_boundary(
                scores_to_plot, info_values.detach_().squeeze_()
            )
            return line_plot_2d(
                x=scores_to_plot,
                y=info_values,
                title=title or "Information",
                x_label=x_label or "Latent variable",
                y_label=y_label or "Information",
                color=color or None,
            )

        grid_size = int(np.sqrt(info_values.numel()))
        return surface_plot_3d(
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
        self,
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
        """
        Plots the expected sum score from the model against the latent variable(s).
        Supports full test scores, a single item or a subset of items.

        Parameters
        ----------
        items : list[int], optional
            The items used to compte the sum score. If None, all items are used. (default is None)
        latent_variables : tuple[int], optional
            The latent variables to plot. (default is (1,))
        title : str, optional
            The title for the plot. (default is None)
        x_label : str, optional
            The label for the X-axis. (default is None and uses "Latent variable" for one latent variable and "Latent variable 1" for two latent variables)
        y_label : str, optional
            The label for the Y-axis. (default is None and uses "Expected sum score" or "Expected item score" for one latent variable, and "Latent variable 2" for two latent variables)
        color : str, optional
            The color to use for plots with one latent variable. (default is None and uses the default color sequence for the plotly_white template)
        colorscale : str, optional
            Sets the colorscale for the multiple latent variable surface plots. See https://plotly.com/python/builtin-colorscales/ (default is "Greens")
        theta_range : tuple[float, float], optional
            The theta range for plotting. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        second_theta_range : tuple[float, float], optional
            The range for plotting for the second latent variable. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        steps : int, optional
            The number of steps along each theta axis to construct the latent variable grid for which the sum score is evaluated at. (default is None and uses 100 for one latent variable and 18 for two latent variables)
        fixed_thetas: torch.Tensor, optional
            Only for multdimensional models. Fixed values for latent space variable not plotted. (default is None and uses the medians in the training data)
        rescale : bool, optional
            Whether to plot the transformed latent scores if a transformation scale exists. (default is True)

        Returns
        -------
        go.Figure
            The plotly Figure object for the plot.
        """
        validate_plot_latent_args(
            self.model.latent_variables, latent_variables, theta_range, second_theta_range
        )
        if steps is None:
            steps = 100 if len(latent_variables) == 1 else 18

        latent_indices = [theta - 1 for theta in latent_variables]
        theta_grid = build_theta_grid(
            self.model,
            latent_variables,
            theta_range,
            second_theta_range,
            steps,
            fixed_thetas,
            latent_indices,
            rescale,
        )

        if items is not None:
            sum_scores = self.model.expected_scores(theta_grid, return_item_scores=True)[
                :, [item - 1 for item in items]
            ].sum(dim=1)
        else:
            sum_scores = self.model.expected_scores(theta_grid, return_item_scores=False)

        if rescale and self.model.scale:
            scores_to_plot = self.model.transform_theta(theta_grid)[:, latent_indices]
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

            fig = line_plot_2d(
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
        return surface_plot_3d(
            x=scores_to_plot[:, 0].reshape((grid_size, grid_size)),
            y=scores_to_plot[:, 1].reshape((grid_size, grid_size)),
            z=sum_scores.reshape((grid_size, grid_size)),
            title=title or "Expected sum score",
            x_label=x_label or "Latent variable 1",
            y_label=y_label or "Latent variable 2",
            z_label="Expected sum score",
            colorscale=colorscale,
        )

    def _item_probabilities_plot(
        self,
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
        """
        Creates a plot of item probabilities against latent variable.

        Parameters
        ----------
        latent_scores : torch.Tensor
            A tensor of latent scores. These form the X-axis values for the plot.
        prob_matrix : torch.Tensor
            A 2D tensor where each row represents a different latent score and each column represents a different item response category. The values in the matrix are the probabilities of each response category at each latent score. These form the Y-axis values for the plot.
        latent_group_means : torch.Tensor, optional
            A tensor of group means. (default is None)
        group_probs_data : torch.Tensor
            A 2D tensor where each row represents a latent score group and each column represents a different item response category. The values in the matrix are the probabilities of each response category at each latent score group retrieved from the data. These form the Y-axis values for the plot.
        group_probs_model : torch.Tensor
            A 2D tensor where each row represents a latent score group and each column represents a different item response category. The values in the matrix are the probabilities of each response category at each latent score group retrieved from the data. These form the Y-axis values for the plot.
        x_label : str, optional
            The label for the X-axis. (default is "Latent variable")
        y_label : str, optional
            The label for the Y-axis. (default is "Probability")
        title : str, optional
            The title for the plot. (default is "IRF")
        grayscale : bool, optional
            Grayscale plot. (default is False)

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        latent_scores, prob_matrix = trim_monotonic_boundary(latent_scores, prob_matrix)

        latent_scores_np = latent_scores.cpu().numpy()
        prob_matrix_np = prob_matrix.cpu().numpy()
        latent_group_means_np = (
            latent_group_means.cpu().numpy() if latent_group_means is not None else None
        )
        group_probs_data_np = (
            group_probs_data.cpu().numpy() if group_probs_data is not None else None
        )
        group_probs_model_np = (
            group_probs_model.cpu().numpy() if group_probs_model is not None else None
        )

        fig = go.Figure()
        num_categories = prob_matrix_np.shape[1]

        if grayscale:
            colors = generate_grayscale_colors(num_categories)
        else:
            colors = px.colors.qualitative.Plotly

        if len(colors) < num_categories:
            colors = colors * (num_categories // len(colors) + 1)

        for i in range(prob_matrix_np.shape[1]):
            response_text = f"Option {i + 1}" if self.model.mc_correct is not None else f"{i}"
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

        legend_title = "Item response" if self.model.mc_correct is not None else "Score"
        fig.update_layout(
            title=title,
            xaxis_title=x_label,
            yaxis_title=y_label,
            legend_title=legend_title,
        )
        return fig

    def _item_probabilities_3dplot(
        self,
        latent_variable_x: torch.Tensor,
        latent_variable_y: torch.Tensor,
        prob_matrix: torch.Tensor,
        title: str = "IRF",
        x_label: str = "Latent variable",
        y_label: str = "Latent variable",
        z_label: str = "Probability",
        grayscale: bool = False,
    ) -> go.Figure:
        """
        Creates a 3D plot of item probabilities against two latent variables.

        Parameters
        ----------
        latent_variable_x : torch.Tensor
            A tensor of latent scores for the X-axis.
        latent_variable_y : torch.Tensor
            A tensor of latent scores for the Y-axis.
        prob_matrix : torch.Tensor
            A 2D tensor with the probabilities. These form the Z-axis values for the plot.
        x_label : str, optional
            The label for the X-axis. (default is "Latent variable")
        y_label : str, optional
            The label for the Y-axis. (default is "Latent variable")
        z_label : str, optional
            The label for the Z-axis. (default is "Probability")
        title : str, optional
            The title for the plot. (default is "IRF")
        grayscale : bool, optional
            Grayscale plot. (default is False)

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        latent_variable_x_np = latent_variable_x.cpu().numpy()
        latent_variable_y_np = latent_variable_y.cpu().numpy()
        prob_matrix_np = prob_matrix.cpu().numpy()
        steps = int(np.sqrt(len(latent_variable_x_np)))
        num_responses = prob_matrix_np.shape[1]

        x = np.array(latent_variable_x_np).reshape((steps, steps))
        y = np.array(latent_variable_y_np).reshape((steps, steps))

        if grayscale:
            colors = generate_grayscale_colors(num_responses)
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

    def _distribution_plot(
        self,
        latent_scores: torch.Tensor,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        color: str | None = None,
        contour_colorscale: str = DEFAULT_COLORSCALE,
        contour_plot_bins=None,
    ) -> go.Figure:
        """
        Plots the latent score distribution.

        Parameters
        ----------
        latent_scores : torch.Tensor
            A tensor of latent scores for which to plot the kernel density estimate.
        title : str, optional
            The title for the plot. (default is None)
        x_label : str, optional
            The label for the X-axis. (default is None and uses "Latent variable" for one latent variable and "Latent variable 1" for two latent variables)
        y_label : str, optional
            For more than one latent variable. The label for the Y-axis. (default is None and uses "Latent variable 2" for two latent variables)
        color : str, optional
            The color to use for plots with one latent variable. (default is None and uses the default color sequence for the plotly_white template)
        contour_colorscale : str, optional
            Sets the colorscale for the multiple latent variable contour plots. See https://plotly.com/python/builtin-colorscales/ (default is "Greens")
        contour_plot_bins : int, optional
            The number of histogram bins to use for creating the contour plot. (default is None and uses Sturges' Rule)
        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        latent_scores_np = latent_scores.cpu().numpy()
        latent_variables = latent_scores_np.shape[1]

        if latent_variables > 2:
            raise ValueError("Can not plot for more than two latent score dimensions.")

        if latent_variables == 1:
            if x_label is None:
                x_label = "Latent variable"
            return self._single_latent_variable_distribution_plot(
                latent_scores_np.squeeze(), title, x_label, color
            )

        if x_label is None:
            x_label = "Latent variable 1"
        if y_label is None:
            y_label = "Latent variable 2"
        return self._two_latent_variables_distribution_plot(
            latent_scores_np, title, x_label, y_label, contour_colorscale, contour_plot_bins
        )

    def _single_latent_variable_distribution_plot(
        self, scores: np.ndarray, title: str | None, x_label: str, color: str | None
    ) -> go.Figure:
        df = pd.DataFrame(scores, columns=["values"])
        histogram_kwargs: dict[str, object] = {"x": "values", "marginal": "box"}
        if color:
            histogram_kwargs["color_discrete_sequence"] = [color]
        fig = px.histogram(df, **histogram_kwargs)
        fig.update_layout(title=title, xaxis_title=x_label)
        return fig

    def _two_latent_variables_distribution_plot(
        self,
        scores: np.ndarray,
        title: str | None,
        x_label: str,
        y_label: str,
        contour_colorscale: str,
        contour_plot_bins: int | None,
    ) -> go.Figure:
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
        self,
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
        """
        Plots the scale transformations for the latent variable(s).

        Parameters
        ----------
        input_latent_variable : int, optional
            The latent variable to visualize (the input dimension). For multidimensional models, other latent variables are fixed (see fixed_thetas below). (default is 1)
        title : str, optional
            The title for the plot. (default is None and uses "Scale Transformation(s)")
        x_label : str, optional
            The label for the X-axis. (default is None and uses "Original scale")
        y_label : str, optional
            The label for the Y-axis. (default is None and uses "Transformed scale")
        color : str, optional
            The color to use for plots with one latent variable. (default is None and uses the default color sequence for the plotly_white template)
        colorscale : str, optional
            Sets the colorscale for the multiple latent variable surface plots. See https://plotly.com/python/builtin-colorscales/ (default is "Greens")
        input_theta_range : tuple[float, float], optional
            The theta range for plotting. For invertible scale transformations, this is the range of the transformed theta scores. Otherwise it is the range of the original theta scores. (default is None and uses limits based on training data)
        steps : int, optional
            The number of steps along each theta axis to construct the latent variable grid for which information is evaluated at. (default is None and uses 100 for one latent variable and 18 for two latent variables)
        fixed_thetas: torch.Tensor, optional
            Only for multdimensional models. Fixed values for latent space variable not plotted. (default is None and uses the medians in the training data)

        Returns
        -------
        go.Figure
            The Plotly Figure object for the plot.
        """
        del colorscale  # retained in public signature for API compatibility
        model_dim = self.model.latent_variables
        if input_latent_variable > model_dim:
            raise TypeError(
                f"Cannot plot latent variable {input_latent_variable} with a {model_dim}-dimensional model."
            )
        if input_theta_range is not None and len(input_theta_range) != 2:
            raise TypeError("input_theta_range needs to have a length of 2.")
        if steps is None:
            steps = 100

        theta_grid = build_theta_grid(
            self.model,
            (input_latent_variable,),
            input_theta_range,
            None,
            steps,
            fixed_thetas,
            [input_latent_variable - 1],
            rescale=False,
        )

        if self.model.scale:
            transformed_theta = self.model.transform_theta(theta_grid)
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
