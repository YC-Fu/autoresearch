"""ECML/PKDD 15: Taxi Trip Time Prediction (II)."""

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

metric_name = "RMSLE"
direction = "minimize"
load_validation = ValidationData
