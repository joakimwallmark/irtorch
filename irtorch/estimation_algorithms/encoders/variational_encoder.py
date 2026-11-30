import logging

from torch import nn

from irtorch.estimation_algorithms.encoders.base_encoder import BaseEncoder

logger = logging.getLogger("irtorch")


class VariationalEncoder(BaseEncoder):
    def __init__(
        self,
        input_dim: int,
        latent_variables: int,
        hidden_dim: list[int],
        batch_normalization: bool = False,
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

        # variational layers
        self.mu_layer = nn.Linear(hidden_dim[-1], latent_variables)
        self.sigma_layer = nn.Linear(hidden_dim[-1], latent_variables)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.mu_layer.weight, mean=0.0, std=0.001)
        nn.init.normal_(self.mu_layer.bias, mean=0.0, std=0.001)
        nn.init.normal_(self.sigma_layer.weight, mean=0.0, std=0.001)
        nn.init.normal_(self.sigma_layer.bias, mean=1.0, std=0.001)

    def forward(self, x):
        encoded = self.layers(x)
        mu = self.mu_layer(encoded)
        logvar = self.sigma_layer(encoded)
        return mu, logvar
