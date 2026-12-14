"""Prudential Life Insurance Assessment."""

from .evaluate import (
    ValidationData,
    compute_residuals,
    ensemble_diagnostics,
    evaluate,
    evaluate_ensemble,
    generate_eda,
    smoke_test,
)
from .final_test import final_test, final_test_ensemble
from .mock import mock_proposal

metric_name = "QWK"
direction = "maximize"
load_validation = ValidationData
