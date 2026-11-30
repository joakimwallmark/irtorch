"""
IRTorch: Item Response Theory in PyTorch.
"""

import logging

from tqdm.auto import tqdm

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


class _TqdmLoggingHandler(logging.StreamHandler):
    """StreamHandler that writes via ``tqdm.write`` so log lines don't collide with progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg, file=self.stream)
            self.flush()
        except Exception:
            self.handleError(record)


logger = logging.getLogger("irtorch")
if not logger.handlers:
    _handler = _TqdmLoggingHandler()
    _handler.setFormatter(
        logging.Formatter("%(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
