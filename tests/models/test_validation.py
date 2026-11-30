import pytest
import torch

from irtorch.models import (
    GeneralizedPartialCredit,
    GradedResponse,
    MonotoneNN,
    NominalResponse,
    SurprisalSpline,
    ThreeParameterLogistic,
    TwoParameterLogistic,
)
from irtorch.models._validation import validate_item_theta_relationships


def test_validate_item_theta_relationships_default():
    result = validate_item_theta_relationships(None, items=4, latent_variables=2)
    assert result.shape == (4, 2)
    assert result.dtype == torch.bool
    assert torch.all(result)


def test_validate_item_theta_relationships_invalid_shape():
    with pytest.raises(ValueError, match=r"item_theta_relationships must have shape \(3, 2\)\."):
        validate_item_theta_relationships(
            torch.ones((2, 2), dtype=torch.bool), items=3, latent_variables=2
        )


def test_validate_item_theta_relationships_invalid_dtype():
    with pytest.raises(ValueError, match="item_theta_relationships must be boolean type"):
        validate_item_theta_relationships(
            torch.ones((3, 2), dtype=torch.int64), items=3, latent_variables=2
        )


def test_validate_item_theta_relationships_empty_item_row():
    relationships = torch.tensor([[True, False], [False, False], [True, True]], dtype=torch.bool)
    with pytest.raises(ValueError, match="at least one latent variable"):
        validate_item_theta_relationships(relationships, items=3, latent_variables=2)


@pytest.mark.parametrize(
    ("model_cls", "init_kwargs"),
    [
        (TwoParameterLogistic, {"items": 3, "latent_variables": 2}),
        (ThreeParameterLogistic, {"items": 3, "latent_variables": 2}),
        (GradedResponse, {"item_categories": [2, 3, 2], "latent_variables": 2}),
        (GeneralizedPartialCredit, {"item_categories": [2, 3, 2], "latent_variables": 2}),
        (NominalResponse, {"item_categories": [2, 3, 2], "latent_variables": 2}),
        (MonotoneNN, {"item_categories": [2, 3, 2], "latent_variables": 2}),
        (SurprisalSpline, {"item_categories": [2, 3, 2], "latent_variables": 2}),
    ],
)
def test_models_raise_value_error_for_invalid_relationships(model_cls, init_kwargs):
    non_bool = torch.ones((3, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="boolean"):
        model_cls(**init_kwargs, item_theta_relationships=non_bool)

    zero_row = torch.tensor([[True, False], [False, False], [False, True]], dtype=torch.bool)
    with pytest.raises(ValueError, match="at least one latent variable"):
        model_cls(**init_kwargs, item_theta_relationships=zero_row)
