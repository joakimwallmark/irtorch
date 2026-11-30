from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from irtorch.models import _analytics, _scoring

if TYPE_CHECKING:
    from irtorch.estimation_algorithms import BaseIRTAlgorithm
    from irtorch.evaluator import Evaluator
    from irtorch.plotter import Plotter
    from irtorch.rescale.scale import Scale


class BaseIRTModel(ABC, nn.Module):
    """
    Abstract base class for Item Response Theory models. All IRT models should inherit from this class.

    Parameters
    ----------
    latent_variables : int
        The number of latent variables.
    item_categories : list[int]
        A list of the number of response categories for each item.
    mc_correct : list[int], optional
        A list of the correct response category for each multiple choice item. (default is None)
    """

    def __init__(
        self,
        latent_variables: int,
        item_categories: list[int],
        mc_correct: list[int] | None = None,
    ):
        super().__init__()
        if mc_correct is not None:
            if len(mc_correct) != len(item_categories):
                raise ValueError(
                    f"mc_correct must have one entry per item: got {len(mc_correct)} entries for {len(item_categories)} items."
                )
            if not all(
                0 <= mc < item for item, mc in zip(item_categories, mc_correct, strict=True)
            ):
                raise ValueError(
                    "mc_correct must be a valid category index (0 to categories - 1) for each item."
                )
        self.latent_variables = latent_variables
        self.item_categories = item_categories
        self.max_item_responses = max(self.item_categories)
        self.items = len(item_categories)
        self.mc_correct = mc_correct
        self.algorithm: BaseIRTAlgorithm | None = None
        self.scale: list[Scale] = []

        self._evaluate: Evaluator | None = None
        self._plot: Plotter | None = None

    def _require_algorithm(self) -> BaseIRTAlgorithm:
        if self.algorithm is None:
            raise AttributeError("Model has not been trained yet")
        return self.algorithm

    @property
    def evaluate(self) -> Evaluator:
        """
        Various methods for IRT model evaluation as described in :class:`irtorch.Evaluator`.

        Returns
        -------
        Evaluation
            An instance of the :class:`irtorch.Evaluator` class.
        """
        if self._evaluate is None:
            from ..evaluator import Evaluator

            self._evaluate = Evaluator(self)
        return self._evaluate

    @property
    def plot(self) -> Plotter:
        """
        Methods for IRT model plotting. An instance of :class:`irtorch.Plotter`.

        Returns
        -------
        Plotter
            An instance of the :class:`irtorch.Plotter` class.
        """
        if self._plot is None:
            from ..plotter import Plotter

            self._plot = Plotter(self)
        return self._plot

    @abstractmethod
    def forward(self, theta) -> torch.Tensor:
        """
        Forward pass of the model. PyTorch requires this method to be implemented in subclasses of nn.Module.

        Parameters
        ----------
        theta : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Output tensor.
        """

    def fit(self, train_data: torch.Tensor, algorithm: BaseIRTAlgorithm, **kwargs) -> None:
        """
        Train the model.

        Parameters
        ----------
        train_data : torch.Tensor
            The training data. Item responses should be coded 0, 1, ... and missing responses coded as nan or -1.
        algorithm : BaseIRTAlgorithm
            The algorithm to use for training the model. Needs to inherit :class:`irtorch.estimation_algorithms.BaseIRTAlgorithm`
        **kwargs
            Additional keyword arguments to pass to the algorithm's fit method.
        """
        algorithm.fit(self, train_data=train_data, **kwargs)
        self.algorithm = algorithm

    def add_scale_transformation(self, scale: Scale) -> None:
        """
        Add a scale transformation to the model. The rescaling instance should inherit from :class:`irtorch.rescale.Scale`.
        """
        self.scale.append(scale)

    def detach_scale_transformations(self) -> None:
        """
        Remove a scale transformation from the model.
        """
        self.scale = []

    def transform_theta(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Transform the latent variables using the scale transformation(s).

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor containing latent variable theta scores. Each column represents one latent variable.

        Returns
        -------
        torch.Tensor
            A 2D tensor containing transformed theta scores. Each column represents one latent variable.
        """
        for scale in self.scale:
            theta = scale(theta)
        return theta

    def inverse_transform_theta(self, transformed_theta: torch.Tensor) -> torch.Tensor:
        """
        Reverse transformed latent variables to their original theta scale.

        Parameters
        ----------
        transformed_theta : torch.Tensor
            A 2D tensor containing transformed theta scores. Each column represents one latent variable.

        Returns
        -------
        torch.Tensor
            A 2D tensor containing original theta scores. Each column represents one latent variable.
        """
        for scale in self.scale:
            transformed_theta = scale.inverse(transformed_theta)
        return transformed_theta

    def theta_transform_jacobian(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Compute the Jacobian matrix of the scale transformations for each row in the input theta scores.

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor containing latent variable theta scores. Each column represents one latent variable.

        Returns
        -------
        torch.Tensor
            A torch tensor with the gradients for each theta score. Dimensions are (theta rows, latent variables, latent variables) where the last two are the jacobians.
        """
        jacobian = torch.eye(self.latent_variables).repeat(theta.shape[0], 1, 1)
        for scale in self.scale:
            jacobian = torch.matmul(scale.jacobian(theta), jacobian)
            theta = scale(theta)
        return jacobian

    def probabilities_from_output(self, output: torch.Tensor) -> torch.Tensor:
        """
        Compute probabilities from the output tensor from the forward method.

        Parameters
        ----------
        output : torch.Tensor
            Output tensor from the forward pass.

        Returns
        -------
        torch.Tensor
            3D tensor with dimensions (respondents, items, item categories)
        """
        reshaped_output = output.reshape(-1, self.max_item_responses)
        return F.softmax(reshaped_output, dim=1).reshape(
            output.shape[0], self.items, self.max_item_responses
        )

    def item_probabilities(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Returns the probabilities for each possible response for all items.

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor. Rows are respondents and latent variables are columns.

        Returns
        -------
        torch.Tensor
            3D tensor with dimensions (respondents, items, item categories)
        """
        output = self(theta)
        return self.probabilities_from_output(output)

    def log_likelihood(
        self,
        data: torch.Tensor,
        output: torch.Tensor,
        missing_mask: torch.Tensor | None = None,
        loss_reduction: str = "sum",
    ) -> torch.Tensor:
        """
        Compute the log likelihood of the data given the model. This is equivalent to the negative cross entropy loss.

        Parameters
        ----------
        data: torch.Tensor
            A 2D tensor with test data. Columns are items and rows are respondents
        output: torch.Tensor
            A 2D tensor with output. Columns are item response categories and rows are respondents
        missing_mask: torch.Tensor, optional
            A 2D tensor with missing data mask. (default is None)
        loss_reduction: str, optional
            The reduction argument for torch.nn.functional.cross_entropy(). (default is 'sum')

        Returns
        -------
        torch.Tensor
            The log likelihood.
        """
        data = data.long()
        data = data.view(-1)
        reshaped_output = output.reshape(-1, self.max_item_responses)
        # Remove missing values from log likelihood calculation
        if missing_mask is not None:
            missing_mask = missing_mask.view(-1)
            reshaped_output = reshaped_output[~missing_mask]
            respondents = data.size(0)
            data = data[~missing_mask]

        ll = -F.cross_entropy(reshaped_output, data, reduction=loss_reduction)
        # For MML, we need the output to include missing values for missing item responses
        if loss_reduction == "none" and missing_mask is not None:
            ll_masked = torch.full((respondents,), torch.nan, device=ll.device)
            ll_masked[~missing_mask] = ll
            return ll_masked

        return ll

    def expected_scores(self, theta: torch.Tensor, return_item_scores: bool = True) -> torch.Tensor:
        r"""
        Computes the model expected item scores/test scores for each respondent (row in theta).

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor with theta scores. Each row represents one respondent, and each column represents a latent variable.
        return_item_scores : bool, optional
            Whether to return the expected item scores. If False, returns the expected sum scores (default is True)

        Returns
        -------
        torch.Tensor
            A tensor with the expected scores for each respondent.
        """
        item_probabilities = self.item_probabilities(theta)
        if self.mc_correct:
            item_scores = torch.zeros(
                item_probabilities.shape[1],
                item_probabilities.shape[2],
                device=item_probabilities.device,
            )
            item_scores.scatter_(
                1, torch.tensor(self.mc_correct, device=item_probabilities.device).unsqueeze(1), 1
            )
        else:
            item_scores = torch.arange(
                item_probabilities.shape[2], device=item_probabilities.device
            ).repeat(item_probabilities.shape[1], 1)
        expected_item_scores = (item_probabilities * item_scores).sum(dim=2)

        if return_item_scores:
            return expected_item_scores
        return expected_item_scores.sum(dim=1)

    @torch.inference_mode(False)
    def expected_item_score_gradients(
        self,
        theta: torch.Tensor,
        rescale_by_item_score: bool = True,
        rescale: bool = True,
    ) -> torch.Tensor:
        r"""
        Computes expected item score gradients for each item :math:`j` with respect to the latent variable(s) :math:`\mathbf{\theta}`.

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor with theta scores from the population of interest. Each row represents one respondent, and each column represents a latent variable.
        rescale_by_item_score : bool, optional
            Whether to rescale the expected items scores to have a max of one by dividing by the max item score. (default is True)
        rescale : bool, optional
            Whether to compute the gradients on the rescaled scale if it exists. Only possible for scale transformations for which gradients are available. (default is True)

        Returns
        -------
        torch.Tensor
            A 3D tensor with the expected item score gradients. Dimensions are (theta rows, items, latent_variables).

        Notes
        -----
        When rescale is True, the gradients are computed on the transformed scale using the Jacobian of the transformation.
        Let :math:`\mathbf{\theta} = f(\mathbf{\theta}^*)` be the transformed theta scores (original scores being :math:`\mathbf{\theta}^*`) with Jacobian :math:`\mathbf{J}_f`
        and Jacobian inverse :math:`\mathbf{J}^{-1}_f`.
        We know that :math:`\nabla_{\boldsymbol{\theta}} \mathbb{E}(X_j|\boldsymbol{\theta})=\nabla_{\boldsymbol{\theta}^*} \mathbb{E}(X_j|\boldsymbol{\theta}^*) \mathbf{J}^{-1}_f` by the chain rule.
        Thus we can rewrite as follows:

        .. math::

            \begin{aligned}
                \nabla_{\boldsymbol{\theta}} \mathbb{E}(X_j|\boldsymbol{\theta})\mathbf{J}_f &=\nabla_{\boldsymbol{\theta}^*} \mathbb{E}(X_j|\boldsymbol{\theta}^*) \mathbf{J}^{-1}_f\mathbf{J}_f \\
                \left(\nabla_{\boldsymbol{\theta}} \mathbb{E}(X_j|\boldsymbol{\theta})\mathbf{J}_f\right)^{T} &=\left(\nabla_{\boldsymbol{\theta}^*} \mathbb{E}(X_j|\boldsymbol{\theta}^*) \mathbf{I}\right)^{T}\\
                \mathbf{J}_f^{T}\nabla_{\boldsymbol{\theta}} \mathbb{E}(X_j|\boldsymbol{\theta})^T &=\nabla_{\boldsymbol{\theta}^*} \mathbb{E}(X_j|\boldsymbol{\theta}^*)^{T}.
            \end{aligned}

        The last line gives us a linear equation that is solved using `torch.linalg.solve` to get :math:`\nabla_{\boldsymbol{\theta}} \mathbb{E}(X_j|\boldsymbol{\theta})`.
        This is more efficient as computing :math:`\mathbf{J}^{-1}_f` is not needed.
        """
        return _analytics.expected_item_score_gradients(
            self,
            theta=theta,
            rescale_by_item_score=rescale_by_item_score,
            rescale=rescale,
        )

    def _rescale_gradients(self, gradients: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """
        Rescale the gradients to the original theta scale using the Jacobian of the transformation.

        Parameters
        ----------
        gradients : torch.Tensor
            A tensor with gradients with respect to the original thetas. The last dimension holds the partial derivatives.
        theta : torch.Tensor
            A 2D tensor with theta scores for which the gradients tensor were computed.

        Returns
        -------
        torch.Tensor
            A tensor with gradients with respect to the transformed thetas.
        """
        return _analytics.rescale_gradients(self, gradients, theta)

    def information(
        self,
        theta: torch.Tensor,
        item: bool = True,
        degrees: list[int] | None = None,
        rescale: bool = True,
    ) -> torch.Tensor:
        r"""
        Calculate the Fisher information matrix (FIM) for the theta scores (or the information in the direction supplied by degrees).

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor containing latent variable theta scores for which to compute the information. Each column represents one latent variable.
        item : bool, optional
            Whether to compute the information for each item (True) or for the test as a whole (False). (default is True)
        degrees : list[int], optional
            For multidimensional models. A list of angles in degrees between 0 and 90, one for each latent variable. Specifies the direction in which to compute the information. (default is None and returns the full FIM)
        rescale : bool, optional
            Whether to compute information on the rescaled scale if it exists. Only possible for scale transformations for which gradients are available. (default is True)

        Returns
        -------
        torch.Tensor
            A tensor with the information for each theta score. Dimensions are:

            - By default: (theta rows, items, FIM rows, FIM columns).
            - If degrees are specified: (theta rows, items).
            - If item is False: (theta rows, FIM rows, FIM columns).
            - If degrees are specified and item is False: (theta rows).

        Notes
        -----
        In the context of IRT, the Fisher information matrix measures the amount of information
        that a test taker's responses :math:`X` carries about the latent variable(s)
        :math:`\mathbf{\theta}`. It is defined as:

        .. math::

            I(\mathbf{\theta}) = \mathbb{E}_{X|\mathbf{\theta}}\left[ \left(\nabla_{\mathbf{\theta}} \ell(\mathbf{\theta}|X) \right) \left(\nabla_{\mathbf{\theta}} \ell(\mathbf{\theta}|X) \right)^T \right] =
            -\mathbb{E}_{X|\mathbf{\theta}}\left[\left(\nabla_{\mathbf{\theta}}^2 \ell(\mathbf{\theta}|X) \right)\right]

        Where:

        - :math:`I(\mathbf{\theta})` is the Fisher Information Matrix.
        - :math:`\ell(\mathbf{\theta}|X)` is the log-likelihood of :math:`\mathbf{\theta}`, given the latent variable vector :math:`X`.
        - :math:`\nabla_{\mathbf{\theta}} \ell(\mathbf{\theta}|X)` is the gradient vector of the log-likelihood with respect to :math:`\mathbf{\theta}`.
        - :math:`\nabla_{\mathbf{\theta}}^2 \ell(\mathbf{\theta}|X)` is the Hessian matrix (the second derivatives of the log-likelihood with respect to :math:`\mathbf{\theta}`).

        For additional details, see :cite:t:`Chang2017`.
        """
        return _analytics.information(
            self, theta=theta, item=item, degrees=degrees, rescale=rescale
        )

    def item_theta_relationship_directions(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Get the directions of the relationships between each item and latent variable for a fitted model.

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor with latent theta scores from the population of interest. Each row represents one respondent, and each column represents a latent variable.

        Returns
        -------
        torch.Tensor
            A 2D tensor with the relationships between the items and latent variables. Items are rows and latent variables are columns.
        """
        return _analytics.item_theta_relationship_directions(self, theta)

    @torch.no_grad()
    def sample_test_data(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Sample test data for the provided theta scores.

        Parameters
        ----------
        theta : torch.Tensor
            The latent scores.

        Returns
        -------
        torch.Tensor
            The sampled test data.
        """
        probs = self.item_probabilities(theta)
        dist = torch.distributions.Categorical(probs)
        return dist.sample().float()

    @torch.inference_mode(False)
    def probability_gradients(self, theta: torch.Tensor, rescale: bool = True) -> torch.Tensor:
        r"""
        Calculate the gradients of the item response probabilities with respect to the theta scores.

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor containing latent variable theta scores. Each column represents one latent variable.
        rescale : bool, optional
            Whether to compute the gradients on the rescaled scale if it exists. Only possible for scale transformations for which gradients are available. (default is True)

        Returns
        -------
        torch.Tensor
            A torch tensor with the gradients for each theta score. Dimensions are (theta rows, items, item categories, latent variables).


        Notes
        -----
        When rescale is True, the gradients are computed on the transformed scale using the Jacobian of the transformation.
        See notes for :meth:`expected_item_score_gradients` for more details as the method is the same.
        """
        return _analytics.probability_gradients(self, theta=theta, rescale=rescale)

    @torch.no_grad()
    def latent_scores(
        self,
        data: torch.Tensor,
        standard_errors: bool = False,
        theta_estimation: str = "ML",
        lbfgs_learning_rate: float = 0.2,
        eap_theta_integration_points: int | None = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        rescale: bool = True,
    ):
        r"""
        Returns the latent scores :math:`\mathbf{\theta}` for the provided test data using encoder the neural network (NN), maximum likelihood (ML), expected a posteriori (EAP) or maximum a posteriori (MAP).
        ML and MAP uses the LBFGS algorithm. EAP and MAP are not recommended for non-variational autoencoder models as there is nothing pulling the latent distribution towards a normal.
        EAP for models with more than three factors is not recommended since the integration grid becomes huge.

        Parameters
        ----------
        data : torch.Tensor
            A 2D tensor with test data. Each row represents one respondent, each column an item.
        standard_errors : bool, optional
            Whether to return standard errors for the latent scores. (default is False)
        theta_estimation : str, optional
            Method used to obtain the theta scores. Can be 'NN', 'ML', 'EAP' or 'MAP' for neural network, maximum likelihood, expected a posteriori or maximum a posteriori respectively. (default is 'ML')
        device: str, optional
            The device to use for computation. Can be 'cpu' or 'cuda'. (default is "cuda" if available else "cpu")
        lbfgs_learning_rate: float, optional
            For ML and MAP. The learning rate to use for the LBFGS optimizer. Try lowering this if your loss runs rampant. (default is 0.2)
        eap_theta_integration_points: int, optional
            For EAP. The number of integration points for each latent variable. (default is 'None' and uses a function of the number of latent variables)
        rescale : bool, optional
            Whether to compute the latent scores on the rescaled scale if it exists. (default is True)

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            A 2D tensor of latent scores, with latent variables as columns. If standard_errors is True, returns a tuple with the latent scores and the standard errors.
        """
        return _scoring.latent_scores(
            self,
            data=data,
            standard_errors=standard_errors,
            theta_estimation=theta_estimation,
            lbfgs_learning_rate=lbfgs_learning_rate,
            eap_theta_integration_points=eap_theta_integration_points,
            device=device,
            rescale=rescale,
        )

    def _initial_theta_from_training_data(self, data, device):
        """
        Get initial theta estimates from the training data.

        Parameters
        ----------
        data : torch.Tensor
            The input data.
        device : str
            The device to use for computation.

        Returns
        -------
        torch.Tensor
            The initial theta estimates.
        """
        return _scoring.initial_theta_from_training_data(self, data=data, device=device)

    def _standard_normal_theta_grid(self) -> torch.Tensor:
        """
        Generate a theta grid from a standard normal distribution.

        Creates theta values at equally spaced quantile probabilities
        from the standard normal distribution. For multidimensional models,
        it returns the Cartesian product of the points for each latent variable.

        Returns
        -------
        torch.Tensor
            A 2D tensor with grid points. Columns represent latent variables.
        """
        return _scoring.standard_normal_theta_grid(self.latent_variables)

    def population_difficulty(self, theta: torch.Tensor | None = None) -> torch.Tensor:
        r"""
        The average population difficulty for each item. Ranges from 0 to 1.

        Calculated as the average proportion of item points missing for each item as:

        .. math::

            \int_{\mathbf{\theta}}\left[ 1 - \frac{\mathbb{E}(x_j|\mathbf{\theta})}{\text{max}_j}\right]f(\mathbf{\theta})d\mathbf{\theta} \approx
            \frac{1}{N} \sum_{i=1}^{N} \left[1 - \frac{\mathbb{E}(x_j|\mathbf{\hat{\theta}}_i)}{\text{max}_j}\right]

        where:

        - :math:`f(\mathbf{\theta})` is the probability density function of the latent variables.

        - :math:`\mathbf{\theta}` is a vector of latent variables.
        - :math:`\mathbb{E}(x_j|\mathbf{\theta})` is the expected score on item :math:`j` given :math:`\mathbf{\theta}`.
        - :math:`\text{max}_j` is the maximum score on item :math:`j`.
        - :math:`N` is the sample size and :math:`\mathbf{\hat{\theta}}_i` is the estimated :math:`\mathbf{\theta}` for respondent :math:`i`.

        Parameters
        ----------
        theta : torch.Tensor, optional
            A 2D tensor with latent variable theta scores from the population of interest. Each row represents one respondent, and each column represents a latent variable. If not provided, assumes a standard normal distribution. (default is None)

        Returns
        -------
        torch.Tensor
            A 1D tensor with the difficulty for each item.
        """
        return _analytics.population_difficulty(self, theta=theta)

    def population_discrimination(
        self,
        theta: torch.Tensor | None = None,
        item_overall: bool = False,
        standard_normal_covariance: bool = True,
        rescale: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        The average population discrimination for each item.
        Relatively large values means that an item is good at distinguishing between higher and lower ability respondents for the population supplied by the theta argument.

        Calculated as the average gradients of the expected item scores with respect to the latent variables scaled by the maximum item scores.

        For each latent dimension, this is calculated as:

        .. math::

            \int_{\mathbf{\theta}}\left[ \frac{\nabla_{\mathbf{\theta}}\mathbb{E}(x_j|\mathbf{\theta})}{\text{max}_j}\right]f(\mathbf{\theta})d\mathbf{\theta} \approx
            \frac{1}{N} \sum_{i=1}^{N} \left[\frac{\nabla_{\mathbf{\theta}}\mathbb{E}(x_j|\mathbf{\hat{\theta}}_i)}{\text{max}_j}\right]

        If ``item_overall`` is True, the scalar population discrimination is returned using a covariance-weighted gradient norm:

        .. math::

            \int_{\mathbf{\theta}} \frac{\sqrt{\nabla_{\mathbf{\theta}}\mathbb{E}(x_j|\mathbf{\theta})^{\top}\,\boldsymbol{\Sigma}_\theta\,\nabla_{\mathbf{\theta}}\mathbb{E}(x_j|\mathbf{\theta})}}{\text{max}_j} f(\mathbf{\theta}) d\mathbf{\theta} \approx
            \frac{1}{N} \sum_{i=1}^{N} \frac{\sqrt{\nabla_{\mathbf{\theta}}\mathbb{E}(x_j|\mathbf{\hat{\theta}}_i)^{\top}\,\boldsymbol{\Sigma}_\theta\,\nabla_{\mathbf{\theta}}\mathbb{E}(x_j|\mathbf{\hat{\theta}}_i)}}{\text{max}_j}

        where:

        - :math:`f(\mathbf{\theta})` is the probability density function of the latent variables.
        - :math:`\mathbf{\theta}` is a vector of latent variables.
        - :math:`\mathbb{E}(x_j|\mathbf{\theta})` is the expected score on item :math:`j` given :math:`\mathbf{\theta}`.
        - :math:`\text{max}_j` is the maximum score on item :math:`j`.
        - :math:`N` is the sample size and :math:`\mathbf{\hat{\theta}}_i` is the estimated :math:`\mathbf{\theta}` for respondent :math:`i`.
        - :math:`\boldsymbol{\Sigma}_\theta` is the covariance matrix of the latent trait vector under the population distribution. When ``standard_normal_covariance`` is True, this is the identity matrix :math:`\mathbf{I}`. Otherwise it is estimated empirically from the supplied theta. Weighting by :math:`\boldsymbol{\Sigma}_\theta` gives more weight to directions where the population varies more and less weight to directions where it varies little.

        Parameters
        ----------
        theta : torch.Tensor, optional
            A 2D tensor with latent variable theta scores from the population of interest. Each row represents one respondent, and each column represents a latent variable. If not provided, assumes a standard normal distribution. (default is None)
        item_overall : bool, optional
            If True, calculates the scalar population discrimination using a covariance-weighted gradient norm, returning one scalar per item. If False, returns the discrimination separated by latent dimension. (default is False)
        standard_normal_covariance : bool, optional
            Only used when ``item_overall`` is True. If True, uses the identity matrix as :math:`\boldsymbol{\Sigma}_\theta`, corresponding to a standard normal population. If False, estimates :math:`\boldsymbol{\Sigma}_\theta` empirically from the supplied theta. (default is True)
        rescale : bool, optional
            Whether to compute the gradients on the rescaled scale if it exists. Only possible for scale transformations for which gradients are available. (default is True)
        **kwargs
            Additional keyword arguments to pass to the expected_item_score_gradients method.

        Returns
        -------
        torch.Tensor
            A tensor with the average expected item score gradients. If `item_overall` is True, this is a 1D tensor summarizing discrimination for each item (length `items`). If False, this is a 2D tensor with discrimination by latent variable (dimensions `(items, latent_variables)`).
        """
        return _analytics.population_discrimination(
            self,
            theta=theta,
            item_overall=item_overall,
            standard_normal_covariance=standard_normal_covariance,
            rescale=rescale,
            **kwargs,
        )

    @torch.no_grad()
    def _ml_map_theta_scores(
        self,
        data: torch.Tensor,
        initial_theta_scores: torch.Tensor | None = None,
        theta_estimation: str = "ML",
        learning_rate: float = 0.3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> torch.Tensor:
        """
        Get the latent scores from test data using an already fitted model.

        Parameters
        ----------
        data: torch.Tensor
            A 2D tensor with test data. Columns are items and rows are respondents
        initial_theta_scores: torch.Tensor, optional
            A 2D tensor with the theta scores of the training data. Columns are latent variables and rows are respondents. (default is None)
        theta_estimation: str, optional
            Method used to obtain the theta scores. Can be 'ML', 'MAP' for maximum likelihood or maximum a posteriori respectively. (default is 'ML')
        learning_rate: float, optional
            The learning rate to use for the LBFGS optimizer. (default is 0.3)
        device: str, optional
            The device to use for computation. Can be 'cpu' or 'cuda'. (default is "cuda" if available else "cpu")

        Returns
        -------
        torch.Tensor
            A torch.Tensor with the theta scores. The columns are latent variables and rows are respondents.
        """
        return _scoring.ml_map_theta_scores(
            self,
            data=data,
            initial_theta_scores=initial_theta_scores,
            theta_estimation=theta_estimation,
            learning_rate=learning_rate,
            device=device,
        )

    @torch.no_grad()
    def _eap_theta_scores(
        self, data: torch.Tensor, grid_points: int | None = None, return_se: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Get the latent theta scores from test data using an already fitted model.

        Parameters
        ----------
        data: torch.Tensor
            A 2D tensor with test data. Columns are items and rows are respondents
        grid_points: int, optional
            The number of grid points for each latent variable. (default is 'None' and uses a function of the number of latent variables)
        return_se: bool, optional
            If True, returns a tuple (scores, standard_errors). Defaults to False.
        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            If return_se is False: A tensor with theta scores. The columns are latent variables and rows are respondents.
            If return_se is True: A tuple (theta_scores, standard_errors).
        """
        return _scoring.eap_theta_scores(
            self, data=data, grid_points=grid_points, return_se=return_se
        )

    @torch.no_grad()
    def _theta_grid(self, theta_scores: torch.Tensor, grid_size: int | None = None):
        """
        Returns a new theta score tensor covering a large range of latent variable values in a grid.

        Parameters
        ----------
        theta_scores: torch.Tensor
            The input test scores. Typically obtained from the training data.
        grid_size: int, optional
            The number of grid points for each latent variable. (default is None)

        Returns
        -------
        torch.Tensor
            A tensor with all combinations of latent variable values. Latent variables as columns.
        """
        return _scoring.theta_grid(theta_scores, grid_size=grid_size)

    def save_model(self, path: str) -> None:
        """
        Save the fitted model.

        Parameters
        ----------
        path : str
            Where to save fitted model.
        """
        to_save = {
            "model_state_dict": self.state_dict(),
            "algorithm": self.algorithm,
            "scales": self.scale,
        }
        torch.save(to_save, path)

    def load_model(self, path: str) -> None:
        """
        Loads the model from a file. The initialized model should have the same structure and hyperparameter settings as the fitted model that is being loaded (e.g., the same number of latent variables).

        Parameters
        ----------
        path : str
            Where to load fitted model from.
        """
        checkpoint = torch.load(path, weights_only=False)
        self.load_state_dict(checkpoint["model_state_dict"])
        if "algorithm" in checkpoint:
            self.algorithm = checkpoint["algorithm"]
        if "scales" in checkpoint:
            self.scale = checkpoint["scales"]
