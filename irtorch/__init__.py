"""
IRTorch: Item Response Theory in PyTorch.
"""

import logging

from . import load_dataset
from .config import set_verbosity
from .evaluator import Evaluator
from .plotter import Plotter
from .utils import (
    cross_validation,
    fit_multiple_models_cpu,
    gauss_hermite,
    get_item_categories,
    impute_missing,
    imv,
    set_seed,
    split_data,
)

__version__ = "0.5.7"

__all__ = [
    "Evaluator",
    "Plotter",
    "__version__",
    "cross_validation",
    "fit_multiple_models_cpu",
    "gauss_hermite",
    "get_item_categories",
    "impute_missing",
    "imv",
    "load_dataset",
    "set_seed",
    "set_verbosity",
    "split_data",
]

logger = logging.getLogger("irtorch")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
