import logging

import torch
from torch.distributions.multivariate_normal import MultivariateNormal

from irtorch.latent_variable_functions import (
    interp,
    quantile_transform,
)

logger = logging.getLogger("irtorch")


class QuantileMVNormal:
    """
    Quantile multivariate normal approximation of a multivariate joint density function.
    """

    def __init__(self):
        """
        Initializes a quantile multivariate normal distribution.
        """
        self.data: torch.Tensor | None = None
        self.qt_data: torch.Tensor | None = None
        self.mvnormal: MultivariateNormal | None = None

    def fit(self, data: torch.Tensor):
        """
        Fits the quantile multivariate normal distribution using the provided data tensor.

        Parameters
        ----------
        data : torch.Tensor
            2D data tensor used for fitting QuantileMVNorm. Columns are variables.
        """
        self.data = data
        self.qt_data = quantile_transform(data)
        self.mvnormal = self.fit_multivariate_normal(self.qt_data)

    def fit_multivariate_normal(self, data: torch.Tensor):
        """
        Fits a multivariate normal distribution to the given data.

        Parameters
        ----------
        data : torch.Tensor
            A 2D tensor with shape [num_samples, num_variables]. Each row is a sample,
            each column is a variable.

        Returns
        -------
        torch.distributions.MultivariateNormal
            The fitted multivariate normal distribution.

        Examples
        --------
        >>> import torch
        >>> from irtorch.quantile_mv_normal import QuantileMVNormal
        >>> data = torch.randn(1000, 2)
        >>> dist = QuantileMVNormal().fit_multivariate_normal(data)
        >>> samples = dist.sample((5,))  # Draw 5 samples
        >>> log_prob = dist.log_prob(data)  # Compute log probability of data
        """
        mean = data.mean(dim=0)
        data_centered = data - mean
        cov = data_centered.t().mm(data_centered) / (data.shape[0] - 1)
        return MultivariateNormal(mean, cov)

    def pdf(self, data: torch.Tensor):
        """
        Computes the probability density function at the given data points.

        Parameters
        ----------
        data : torch.Tensor
            The tensor of data points at which to evaluate the PDF.

        Returns
        -------
        torch.Tensor
            The PDF evaluated at the given data points.
        """
        if self.data is None or self.qt_data is None or self.mvnormal is None:
            raise ValueError("QuantileMVNormal must be fitted before calling pdf().")
        mv_norm_data = torch.zeros_like(data)
        for i in range(data.shape[1]):
            mv_norm_data[:, i] = interp(data[:, i], self.data[:, i], self.qt_data[:, i])

        return torch.exp(self.mvnormal.log_prob(mv_norm_data))

    def cdf(self, data: torch.Tensor):
        """
        Computes the cumulative distribution function at the given data points.

        Parameters
        ----------
        data : torch.Tensor
            The tensor of data points at which to evaluate the CDF.

        Returns
        -------
        torch.Tensor
            The CDF evaluated at the given data points.
        """
        raise NotImplementedError(
            "Not yet implemented as pytorch MultivariateNormal does not support cdf"
        )
