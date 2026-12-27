"""Regression coverage for scalar BRISQUE features (issue #22)."""

import numpy as np
from brisque import BRISQUE, BRISQUETrainer


def test_feature_scaling_uses_scalar_statistics():
    """Scorer and trainer compute the same features from synthetic pixels."""
    image = np.random.default_rng(42).random((32, 32))
    scorer = BRISQUE.__new__(BRISQUE)
    features = scorer.calculate_brisque_features(image)
    expected = BRISQUETrainer()._calculate_brisque_features(image)
    scorer.scale_params = {"min_": np.zeros(18), "max_": np.ones(18)}

    scaled = scorer.scale_features(features)

    assert scaled.shape == (18,)
    assert all(np.isscalar(feature) for feature in features)
    np.testing.assert_allclose(scaled, 2 * expected - 1)
