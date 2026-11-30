import logging

from torch import nn

from irtorch.estimation_algorithms.encoders.base_encoder import BaseEncoder

logger = logging.getLogger("irtorch")


class BoundedEncoder(BaseEncoder):
    def __init__(
        self,
        input_dim: int,
        latent_variables: int,
        hidden_dim: list[int],
        batch_normalization: bool = True,
        nonlinear: nn.Module | None = None,
    ):
        super().__init__(input_dim, latent_variables)
        if nonlinear is None:
            nonlinear = nn.ReLU()
        self.layers = nn.Sequential()
        # Input layer
        self.layers.add_module("linear0", nn.Linear(input_dim, hidden_dim[0]))
        if batch_normalization:
            self.layers.add_module("batchnorm0", nn.BatchNorm1d(hidden_dim[0]))
        self.layers.add_module("nonlinear0", nonlinear)

        # Hidden layers
        for i in range(1, len(hidden_dim)):
            self.layers.add_module(f"linear{i}", nn.Linear(hidden_dim[i - 1], hidden_dim[i]))
            if batch_normalization:
                self.layers.add_module("batchnorm0", nn.BatchNorm1d(hidden_dim[i]))
            self.layers.add_module(f"nonlinear{i}", nonlinear)

        # output layer
        self.layers.add_module(
            f"linear{len(hidden_dim) + 1}", nn.Linear(hidden_dim[-1], latent_variables)
        )
        self.layers.add_module(f"tanh{len(hidden_dim) + 1}", nn.Tanh())

    def forward(self, x):
        return self.layers(x)
