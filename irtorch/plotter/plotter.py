from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import torch

from irtorch.plotter import _distributions, _items, _primitives, _surfaces
from irtorch.plotter._primitives import DEFAULT_COLORSCALE

if TYPE_CHECKING:
    from irtorch.models.base_irt_model import BaseIRTModel

pio.templates.default = "plotly_white"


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
        return _distributions.training_history(self)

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
        return _distributions.latent_score_distribution(
            self,
            scores_to_plot=scores_to_plot,
            population_data=population_data,
            latent_variables=latent_variables,
            title=title,
            x_label=x_label,
            y_label=y_label,
            color=color,
            contour_colorscale=contour_colorscale,
            contour_plot_bins=contour_plot_bins,
            rescale=rescale,
            **kwargs,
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
        return _items.item_entropy(
            self,
            item=item,
            latent_variables=latent_variables,
            title=title,
            x_label=x_label,
            y_label=y_label,
            color=color,
            colorscale=colorscale,
            theta_range=theta_range,
            second_theta_range=second_theta_range,
            steps=steps,
            fixed_thetas=fixed_thetas,
            rescale=rescale,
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
        return _surfaces.log_likelihood(
            self,
            data=data,
            latent_variables=latent_variables,
            items=items,
            expected_sum_score=expected_sum_score,
            title=title,
            x_label=x_label,
            y_label=y_label,
            color=color,
            colorscale=colorscale,
            theta_range=theta_range,
            second_theta_range=second_theta_range,
            steps=steps,
            fixed_thetas=fixed_thetas,
            rescale=rescale,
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
        return _items.item_latent_variable_relationships(
            self,
            relationships=relationships,
            theta=theta,
            title=title,
            x_label=x_label,
            y_label=y_label,
            colorscale=colorscale,
        )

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
        return _items.item_probabilities(
            self,
            item=item,
            latent_variables=latent_variables,
            title=title,
            x_label=x_label,
            y_label=y_label,
            theta_range=theta_range,
            second_theta_range=second_theta_range,
            steps=steps,
            fixed_thetas=fixed_thetas,
            plot_group_fit=plot_group_fit,
            group_fit_groups=group_fit_groups,
            group_fit_data=group_fit_data,
            group_fit_population_theta=group_fit_population_theta,
            theta_estimation=theta_estimation,
            grayscale=grayscale,
            plot_derivative=plot_derivative,
            rescale=rescale,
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
        return _surfaces.information(
            self,
            items=items,
            latent_variables=latent_variables,
            degrees=degrees,
            title=title,
            x_label=x_label,
            y_label=y_label,
            color=color,
            colorscale=colorscale,
            theta_range=theta_range,
            second_theta_range=second_theta_range,
            steps=steps,
            fixed_thetas=fixed_thetas,
            rescale=rescale,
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
        return _surfaces.expected_sum_score(
            self,
            items=items,
            latent_variables=latent_variables,
            title=title,
            x_label=x_label,
            y_label=y_label,
            color=color,
            colorscale=colorscale,
            theta_range=theta_range,
            second_theta_range=second_theta_range,
            steps=steps,
            fixed_thetas=fixed_thetas,
            rescale=rescale,
        )

    def _get_theta_grid_for_plotting(
        self,
        latent_variables,
        theta_range,
        second_theta_range,
        steps,
        fixed_thetas,
        latent_indices,
        rescale,
    ) -> torch.Tensor:
        return _primitives.get_theta_grid_for_plotting(
            self,
            latent_variables=latent_variables,
            theta_range=theta_range,
            second_theta_range=second_theta_range,
            steps=steps,
            fixed_thetas=fixed_thetas,
            latent_indices=latent_indices,
            rescale=rescale,
        )

    def _2d_line_plot(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        title: str | None,
        x_label: str,
        y_label: str,
        color: str | None,
    ) -> go.Figure:
        return _primitives.line_plot_2d(
            x=x, y=y, title=title, x_label=x_label, y_label=y_label, color=color
        )

    def _3d_surface_plot(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        title: str | None,
        x_label: str,
        y_label: str,
        z_label: str,
        colorscale: str,
    ) -> go.Figure:
        return _primitives.surface_plot_3d(
            x=x,
            y=y,
            z=z,
            title=title,
            x_label=x_label,
            y_label=y_label,
            z_label=z_label,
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
        return _items.item_probabilities_plot(
            self,
            latent_scores=latent_scores,
            prob_matrix=prob_matrix,
            latent_group_means=latent_group_means,
            group_probs_data=group_probs_data,
            group_probs_model=group_probs_model,
            x_label=x_label,
            y_label=y_label,
            title=title,
            grayscale=grayscale,
        )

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
        return _items.item_probabilities_3dplot(
            self,
            latent_variable_x=latent_variable_x,
            latent_variable_y=latent_variable_y,
            prob_matrix=prob_matrix,
            title=title,
            x_label=x_label,
            y_label=y_label,
            z_label=z_label,
            grayscale=grayscale,
        )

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
        return _distributions.distribution_plot(
            self,
            latent_scores=latent_scores,
            title=title,
            x_label=x_label,
            y_label=y_label,
            color=color,
            contour_colorscale=contour_colorscale,
            contour_plot_bins=contour_plot_bins,
        )

    def _single_latent_variable_distribution_plot(
        self, scores: np.ndarray, title: str | None, x_label: str, color: str | None
    ) -> go.Figure:
        return _distributions.single_latent_variable_distribution_plot(
            scores=scores, title=title, x_label=x_label, color=color
        )

    def _two_latent_variables_distribution_plot(
        self,
        scores: np.ndarray,
        title: str | None,
        x_label: str,
        y_label: str,
        contour_colorscale: str,
        contour_plot_bins: int | None,
    ) -> go.Figure:
        return _distributions.two_latent_variables_distribution_plot(
            scores=scores,
            title=title,
            x_label=x_label,
            y_label=y_label,
            contour_colorscale=contour_colorscale,
            contour_plot_bins=contour_plot_bins,
        )

    def _generate_grayscale_colors(self, n: int, start_color: str = "#b0b0b0") -> list[str]:
        """
        Generates a list of n colors in grayscale from light gray to black.

        Parameters
        ----------
        n : int
            The number of colors to generate.
        start_color : str, optional
            The color to start from. (default is '#b0b0b0')

        Returns
        -------
        list
            A list of n colors in hexadecimal format.
        """
        return _primitives.generate_grayscale_colors(n=n, start_color=start_color)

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
        return _distributions.scale_transformations(
            self,
            input_latent_variable=input_latent_variable,
            title=title,
            x_label=x_label,
            y_label=y_label,
            color=color,
            colorscale=colorscale,
            input_theta_range=input_theta_range,
            steps=steps,
            fixed_thetas=fixed_thetas,
        )
