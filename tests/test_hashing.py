import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from openspecializer.core.hashing import canonical_json, content_hash, dataset_hash, derive_seed
from openspecializer.core.schemas import StageBudget

json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text(),
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(), children, max_size=4),
    max_leaves=20,
)


@given(json_values)
def test_canonical_json_is_stable(value):
    assert canonical_json(value) == canonical_json(value)
    assert content_hash(value).startswith("sha256:")


def test_key_order_does_not_matter():
    assert content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1})


def test_pydantic_models_hash_by_value():
    a = StageBudget(max_cost_usd=1, max_wall_seconds=2, max_tokens=3)
    b = StageBudget(max_cost_usd=1, max_wall_seconds=2, max_tokens=3)
    assert content_hash(a) == content_hash(b)


def test_non_finite_and_unknown_types_rejected():
    with pytest.raises(ValueError):
        canonical_json(math.nan)
    with pytest.raises(TypeError):
        canonical_json(object())


def test_sets_and_numpy_are_normalized():
    import numpy as np

    assert canonical_json({3, 1, 2}) == canonical_json([1, 2, 3])
    assert canonical_json(np.array([1, 2])) == "[1,2]"


def test_dataset_hash_is_order_sensitive():
    r = [{"id": 1}, {"id": 2}]
    assert dataset_hash(r) != dataset_hash(list(reversed(r)))
    assert dataset_hash([]) != dataset_hash([{}])


def test_derive_seed_scoped_and_stable():
    assert derive_seed(1, "a") == derive_seed(1, "a")
    assert derive_seed(1, "a") != derive_seed(1, "b")
    assert 0 <= derive_seed(2**62, "x") < 2**63
