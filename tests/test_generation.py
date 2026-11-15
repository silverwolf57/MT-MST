import json

import numpy as np
import pytest

from data.flow_generator import MOTION_TYPES, generate_flow
from data.mask_generator import MASK_TYPES, generate_mask


@pytest.mark.parametrize("kind", MOTION_TYPES)
@pytest.mark.parametrize("seed", [42, 123, 456])
def test_flow(kind, seed):
    flow, metadata = generate_flow(kind, seed=seed)
    assert flow.shape == (64, 64, 2)
    assert flow.dtype == np.float32
    assert np.isfinite(flow).all()
    assert np.linalg.norm(flow, axis=-1).max() <= 8.00001
    assert np.array_equal(flow, generate_flow(kind, seed=seed)[0])
    json.dumps(metadata)


@pytest.mark.parametrize("kind", MASK_TYPES)
@pytest.mark.parametrize("ratio", [0.0, 0.1, 0.4, 0.6, 0.75, 0.9])
def test_masks(kind, ratio):
    mask, actual = generate_mask(kind, ratio, seed=42)
    assert mask.shape == (64, 64)
    assert set(np.unique(mask)) <= {0.0, 1.0}
    assert abs(actual - ratio) <= 0.5 / mask.size + 1e-10
    assert np.isclose((mask == 0).mean(), actual)
    assert np.array_equal(mask, generate_mask(kind, ratio, seed=42)[0])
    flow, _ = generate_flow("piecewise", seed=123)
    observed = mask[..., None] * flow
    assert np.all(observed[mask == 0] == 0)
    assert np.array_equal(observed[mask == 1], flow[mask == 1])


def test_rectangular_field_and_noise():
    field, _ = generate_flow("mixed", height=24, width=48, noise_std=0.1, seed=42)
    mask, _ = generate_mask("irregular", 0.4, height=24, width=48, seed=42)
    assert field.shape == (24, 48, 2)
    assert mask.shape == (24, 48)
    assert np.isfinite(field).all()


def test_invalid_inputs():
    with pytest.raises(ValueError):
        generate_flow("unknown")
    with pytest.raises(ValueError):
        generate_mask("block", 0.91)