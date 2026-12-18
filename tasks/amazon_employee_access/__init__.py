"""Amazon.com - Employee Access Challenge."""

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

metric_name = "ROC_AUC"
direction = "maximize"
load_validation = ValidationData
