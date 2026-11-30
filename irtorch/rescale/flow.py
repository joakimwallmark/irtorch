import logging

import numpy as np
import torch
from torch.distributions import Distribution, Normal
from torch.utils.data import DataLoader, TensorDataset

from irtorch.rescale.scale import Scale
from irtorch.torch_modules import NeuralSplineFlow, RationalQuadraticSpline

logger = logging.getLogger("irtorch")


class Flow(Scale):
    """
    Normalizing flow transformation of IRT theta scales using rational quadratic splines as per :cite:t:`Durkan2019`.
    Supports gradient computation and the transformation is invertible.

    Parameters
    ----------
    latent_variables : int
        The number of latent variables.

    Examples
    --------
    >>> import irtorch
    >>> from irtorch.models import GradedResponse
    >>> from irtorch.estimation_algorithms import MML
    >>> from irtorch.rescale import Flow
    >>> data = irtorch.load_dataset.swedish_national_mathematics_1()
    >>> model = GradedResponse(data)
    >>> model.fit(train_data=data, algorithm=MML())
    >>> thetas = model.latent_scores(data)
    >>> # Initalize and fit the flow scale transformation. Supply it to the model.
    >>> flow = Flow(1)
    >>> flow.fit(thetas)
    >>> model.add_scale_transformation(flow)
    >>> # Estimate thetas on the transformed scale
    >>> rescaled_thetas = model.latent_scores(data)
    >>> # Or alternatively by directly converting the old ones
    >>> rescaled_thetas = model.transform_theta(thetas)
    >>> # Plot the differences
    >>> model.plot.latent_score_distribution(thetas).show()
    >>> model.plot.latent_score_distribution(rescaled_thetas).show()
    >>> # Put the thetas back to the original scale
    >>> original_thetas = model.inverse_transform_theta(rescaled_thetas)
    >>> # Plot an item on the flow transformed scale
    >>> model.plot.item_probabilities(1).show()
    """

    def __init__(self, latent_variables: int):
        super().__init__(invertible=True)
        self.latent_variables = latent_variables
        self.theta_means = torch.zeros(latent_variables)
        self.theta_stds = torch.ones(latent_variables)
        self.flow: NeuralSplineFlow | None = None

    def fit(
        self,
        theta: torch.Tensor,
        transformation: RationalQuadraticSpline | None = None,
        distribution: Distribution | None = None,
        batch_size: int | None = None,
        learning_rate: float = 0.01,
        learning_rate_updates_before_stopping: int = 2,
        evaluation_interval_size: int = 50,
        max_epochs: int = 1500,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        **kwargs,
    ):
        """
        Fits the normalizing flow to the data. Typically used from within an IRT model instance. Use batch_size if the data is too large to fit in memory.

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor containing latent variable theta scores of the population. Usually the training data. Each column represents one latent variable.
        transformation : RationalQuadraticSpline, optional
            The transformation to apply to the data.
        distribution : Distribution, optional
            The distribution to apply to the latent variables. If None, a standard normal distribution is used.
        batch_size : int, optional
            The batch size for the data loader. (default is None and uses the full dataset)
        learning_rate : float, optional
            The learning rate for the optimizer. (default is 0.01)
        learning_rate_updates_before_stopping : int, optional
            The number of learning rate updates before stopping the training. (default is 2)
        evaluation_interval_size: int, optional
            The number of iterations between each model evaluation during training. (default is 50)
        max_epochs : int, optional
            The maximum number of epochs to train the flow. (default is 1500)
        device : str, optional
            The device to use for the computation. (default is "cuda" if available, otherwise "cpu")
        **kwargs
            Additional keyword arguments for :class:`irtorch.torch_modules.RationalQuadraticSpline` constructor.
            By default, the spline is set to have 50 bins and the input bounds are set to -5.5 and 5.5 and output bounds to -3.0 and 3.0.
        """
        if transformation is None:
            spline_params = {
                "lower_input_bound": -5.5,
                "upper_input_bound": 5.5,
                "lower_output_bound": -3.0,
                "upper_output_bound": 3.0,
                "num_bins": 50,
            }
            spline_params.update(kwargs)
            transformation = RationalQuadraticSpline(self.latent_variables, **spline_params)

        if distribution is None:
            distribution = Normal(torch.zeros(1).to(device), torch.ones(1).to(device))
        if len(distribution.batch_shape) > 0 and distribution.batch_shape[0] not in [
            1,
            self.latent_variables,
        ]:
            raise ValueError(
                "The distribution batch shape should match the number of latent variables or be 0."
            )

        if batch_size is None:
            batch_size = theta.shape[0]

        # standardize the data and store the mean and std for later use
        self.theta_means = theta.mean(dim=0).to("cpu")
        self.theta_stds = theta.std(dim=0).to("cpu")
        theta = (theta - self.theta_means.to(theta.device)) / self.theta_stds.to(theta.device)

        self.flow = NeuralSplineFlow(transformation, distribution).to(device)
        optimizer = torch.optim.Adam(self.flow.parameters(), lr=learning_rate, amsgrad=True)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.6, patience=1
        )
        loader = DataLoader(TensorDataset(theta.to(device)), batch_size=batch_size, shuffle=True)

        lr_update_count = 0
        total_iterations = 0
        prev_losses = []
        for epoch in range(max_epochs):
            epoch_losses = []
            for batch in loader:
                loss = -self.flow.log_prob(batch[0]).mean()
                if torch.isnan(loss):
                    logger.warning(
                        "Loss is NaN. Stopping training. Try increasing batch size or lowering the learning rate."
                    )
                    break

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_iterations += 1
                prev_losses.append(loss.item())
                epoch_losses.append(loss.item())
                if len(prev_losses) > evaluation_interval_size:
                    prev_losses.pop(0)

                # Update the learning rate scheduler every self.evaluation_interval_size iterations if no improvement
                if (total_iterations) % evaluation_interval_size == 0 and total_iterations != 1:
                    mean_loss = np.mean(prev_losses)
                    scheduler.step(mean_loss)
                    logger.info("Iteration %s: Mean loss: %s", total_iterations, mean_loss.item())

                # Check if the learning rate has been updated
                if learning_rate != optimizer.param_groups[0]["lr"]:
                    learning_rate = optimizer.param_groups[0]["lr"]
                    lr_update_count += 1

                if lr_update_count >= learning_rate_updates_before_stopping:
                    logger.info(
                        "Stopping training after %s learning rate updates.",
                        learning_rate_updates_before_stopping,
                    )
                    break

            if torch.isnan(loss):
                break
            if lr_update_count >= learning_rate_updates_before_stopping:
                break

            logger.info("Epoch %s: Loss: %s", epoch, np.mean(epoch_losses))

        self.flow.to("cpu")
        self.flow.eval()

    def _flow_exists(self) -> NeuralSplineFlow:
        if self.flow is None:
            raise ValueError(
                "The flow has not been initialized. Please fit the flow first using the fit method."
            )
        return self.flow

    def transform(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Transforms the input theta scores into the new scale.

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor containing latent variable theta scores. Each column represents one latent variable.
        """
        flow = self._flow_exists()
        theta = (theta - self.theta_means.to(theta.device)) / self.theta_stds.to(theta.device)
        return flow(theta)

    def inverse(self, transformed_theta: torch.Tensor) -> torch.Tensor:
        """
        Puts the scores back to the original theta scale.

        Parameters
        ----------
        transformed_theta : torch.Tensor
            A 2D tensor containing transformed theta scores. Each column represents one latent variable.

        Returns
        -------
        torch.Tensor
            A 2D tensor containing theta scores on the the original scale.
        """
        flow = self._flow_exists()
        theta = flow.inverse(transformed_theta)
        # destandardize
        return theta * self.theta_stds.to(theta.device) + self.theta_means.to(theta.device)

    def jacobian(self, theta: torch.Tensor) -> torch.Tensor:
        r"""
        Computes the Jacobian of scale scores for each :math:`j` with respect to the input theta scores.

        Parameters
        ----------
        theta : torch.Tensor
            A 2D tensor containing latent variable theta scores. Each column represents one latent variable.

        Returns
        -------
        torch.Tensor
            A tensor with the Jacobian for each input row. Dimensions are (theta rows, latent variables, latent variables) where the last two are the jacobians.
        """
        flow = self._flow_exists()
        theta_scores = theta.clone()
        theta_scores.detach_().requires_grad_(True)
        standardized_theta_scores = (
            theta_scores - self.theta_means.to(theta.device)
        ) / self.theta_stds.to(theta.device)
        transformed_thetas = flow(standardized_theta_scores)
        (grad,) = torch.autograd.grad(transformed_thetas.sum(), theta_scores)
        jacobians = torch.diag_embed(
            grad
        )  # Since each transformation is only dependent on one theta score
        return jacobians
