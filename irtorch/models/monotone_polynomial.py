import logging

import torch
import torch.nn.functional as F
from torch import nn

from irtorch.models.base_irt_model import BaseIRTModel
from irtorch.torch_modules import MonotonePolynomialModule

logger = logging.getLogger("irtorch")


class MonotonePolynomial(BaseIRTModel):
    r"""
    Monotonic Polynomial IRT model :cite:p:`Falk2016` with monotonic polynomials for each item or item response category.

    Parameters
    ----------
    data: torch.Tensor, optional
        A 2D torch tensor with test data. Used to automatically compute item_categories. Columns are items and rows are respondents. (default is None)
    latent_variables : int, optional
        Number of latent variables. (default is 1)
    item_categories : list[int], optional
        Number of categories for each item. One integer for each item. Missing responses excluded. (default is None)
    degree : int, optional
        The degree of the monotonic polynomials. (default is 3)
    separate : str, optional
        Whether to fit separate latent variable functions for items or items categories. Can be 'items' or 'categories'.
        Note that 'categories' results in a more flexible model with more parameters. (Default: 'categories')
    item_theta_relationships : torch.Tensor, optional
        A boolean tensor of shape (items, latent_variables). If specified, the model will have connections between latent dimensions and items where the tensor is True. If left out, all latent variables and items are related (Default: None)
    negative_latent_variable_item_relationships : bool, optional
        Whether to allow for negative latent variable item relationships. (Default: True)

    Examples
    --------
    >>> from irtorch.models import MonotonePolynomial
    >>> from irtorch.estimation_algorithms import MML
    >>> from irtorch.load_dataset import swedish_national_mathematics_1
    >>> data = swedish_national_mathematics_1()
    >>> model = MonotonePolynomial(data)
    >>> model.fit(train_data=data, algorithm=MML())
    """

    def __init__(
        self,
        data: torch.Tensor | None = None,
        latent_variables: int = 1,
        item_categories: list[int] | None = None,
        degree: int = 3,
        item_theta_relationships: torch.Tensor | None = None,
        separate: str = "categories",
        negative_latent_variable_item_relationships: bool = True,
    ):
        if item_categories is None:
            if data is None:
                raise ValueError(
                    "Either item_categories or data must be provided to initialize the model."
                )
            # replace nan with -inf to get max
            data_no_nan = torch.where(
                torch.isnan(data),
                torch.tensor(float("-inf"), device=data.device, dtype=data.dtype),
                data,
            )
            item_categories = (data_no_nan.max(dim=0).values + 1).int().tolist()

        super().__init__(latent_variables, item_categories)
        if item_theta_relationships is not None:
            if item_theta_relationships.shape != (len(item_categories), latent_variables):
                raise ValueError(
                    f"item_theta_relationships must have shape ({len(item_categories)}, {latent_variables})."
                )
            if not isinstance(item_theta_relationships, torch.Tensor):
                item_theta_relationships = torch.tensor(item_theta_relationships, dtype=torch.bool)
            elif item_theta_relationships.dtype != torch.bool:
                try:
                    item_theta_relationships = item_theta_relationships.bool()
                except RuntimeError as exc:
                    raise TypeError(
                        "item_theta_relationships must be convertible to boolean type."
                    ) from exc

            if not torch.all(item_theta_relationships.sum(dim=1) > 0):
                raise ValueError(
                    "all items must have a relationship with at least one latent variable."
                )
        else:
            item_theta_relationships = torch.tensor(
                [[True] * latent_variables] * self.items, dtype=torch.bool
            )

        self.separate = separate
        self.output_length = self.items * self.max_item_responses
        self.negative_latent_variable_item_relationships = (
            negative_latent_variable_item_relationships
        )
        if separate == "items":
            self.separations = self.items
        elif separate == "categories":
            self.separations = self.output_length
        else:
            raise ValueError("separate must be 'items' or 'categories'")

        missing_categories = torch.zeros(self.items, self.max_item_responses, dtype=torch.int)
        for item, item_cat in enumerate(self.item_categories):
            missing_categories[item, item_cat : self.max_item_responses] = 1
        missing_categories = missing_categories.reshape(-1)
        self.missing_categories: torch.Tensor
        self.free_bias: torch.Tensor
        self.register_buffer("missing_categories", missing_categories.bool())
        self.register_buffer("free_bias", (1 - missing_categories).bool())
        self.bias_param = nn.Parameter(torch.zeros(sum(self.item_categories)))

        shared_directions = self.max_item_responses if separate == "categories" else 1
        self.mono_poly = MonotonePolynomialModule(
            degree=degree,
            in_features=latent_variables,
            out_features=self.separations,
            intercept=False,
            relationship_matrix=item_theta_relationships.transpose(0, 1).repeat_interleave(
                shared_directions, dim=1
            ),
            negative_relationships=negative_latent_variable_item_relationships,
            shared_directions=shared_directions,
        )

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        out = self.mono_poly(theta)
        if self.separate == "items":
            out = out.repeat_interleave(self.max_item_responses, dim=1)

        out = (
            out.view(out.shape[0], -1, self.max_item_responses)
            .cumsum(dim=2)
            .reshape(out.shape[0], -1)
        )
        bias = torch.zeros(self.output_length, device=theta.device)
        bias[self.free_bias] = self.bias_param
        out += bias
        out[:, self.missing_categories] = -torch.inf
        return out

    def probabilities_from_output(self, output: torch.Tensor) -> torch.Tensor:
        """
        Compute item probabilities from the output tensor.

        Parameters
        ----------
        output : torch.Tensor
            Output tensor from the forward pass.

        Returns
        -------
        torch.Tensor
            3D torch tensor with dimensions (respondents, items, item categories).
        """
        reshaped_output = output.reshape(-1, self.max_item_responses)
        return F.softmax(reshaped_output, dim=1).reshape(
            output.shape[0], self.items, self.max_item_responses
        )

    def item_theta_relationship_directions(self, *args) -> torch.Tensor:
        """
        Get the relationship directions between each item and latent variable for a fitted model.

        Returns
        -------
        torch.Tensor
            A 2D tensor with the relationships between the items and latent variables. Items are rows and latent variables are columns.
        """
        if self.negative_latent_variable_item_relationships:
            return (
                (self.mono_poly.directions * self.mono_poly.directions_mask)
                .transpose(0, 1)
                .sign()
                .int()
            )
        return torch.ones(self.items, self.latent_variables).int()
