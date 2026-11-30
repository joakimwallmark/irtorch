import logging

import pytest

import irtorch


def test_irtorch_logger_is_configured():
    pkg_logger = logging.getLogger("irtorch")
    assert len(pkg_logger.handlers) >= 1


@pytest.mark.parametrize(
    ("verbosity", "expected_level"),
    [
        (1, logging.CRITICAL),
        (2, logging.ERROR),
        (3, logging.WARNING),
        (4, logging.INFO),
        (5, logging.DEBUG),
    ],
)
def test_set_verbosity(verbosity, expected_level):
    pkg_logger = logging.getLogger("irtorch")
    original_level = pkg_logger.level
    try:
        irtorch.set_verbosity(verbosity)
        assert pkg_logger.level == expected_level
    finally:
        pkg_logger.setLevel(original_level)


def test_set_verbosity_invalid():
    with pytest.raises(ValueError, match="Invalid verbosity level"):
        irtorch.set_verbosity(99)
