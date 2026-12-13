from pathlib import Path

import numpy as np
import pytest

from app.config import BUNDLED_MODEL
from app.model import Model

SPLIT = np.load(Path(__file__).parent / "data" / "test_split.npz")
CARD_TEST_RMSE = 0.51865


@pytest.fixture(scope="module")
def model():
    return Model(BUNDLED_MODEL)


def test_quality_matches_model_card(model):
    errors = model.predict(SPLIT["x"])[:, 0] - SPLIT["y"]
    assert np.sqrt(np.mean(errors**2)) == pytest.approx(CARD_TEST_RMSE, abs=1e-4)


def test_batch_equals_single_rows(model):
    rows = SPLIT["x"][:32]
    singles = np.concatenate([model.predict(row[None]) for row in rows])
    np.testing.assert_allclose(model.predict(rows), singles, rtol=1e-4)


def test_any_finite_fp32_gives_a_finite_answer(model):
    raw = np.random.default_rng(0).bytes(4 * 8 * 50_000)
    rows = np.frombuffer(raw, dtype=np.float32).reshape(-1, 8)
    rows = rows[np.isfinite(rows).all(axis=1)]
    extremes = [np.full((1, 8), v, dtype=np.float32) for v in (0, -0.0, 3.4028235e38, -3.4028235e38, 1e-45)]
    predictions = model.predict(np.concatenate([rows, *extremes]))
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()
