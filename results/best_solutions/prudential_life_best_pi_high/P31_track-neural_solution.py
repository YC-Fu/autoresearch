"""Residual neural model for the Prudential ordinal response."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


BODY_COLUMNS = ("BMI", "Ins_Age", "Wt", "Ht")
CONTINUOUS_COLUMNS = (
    *BODY_COLUMNS, "Product_Info_4", "Employment_Info_1", "Employment_Info_4",
    "Employment_Info_6", "Insurance_History_5", "Family_Hist_2", "Family_Hist_3",
    "Family_Hist_4", "Family_Hist_5", "Medical_History_1", "Medical_History_10",
    "Medical_History_15", "Medical_History_24", "Medical_History_32",
)
SPIKE_COLUMNS = ("Product_Info_4", "Medical_History_15", "Medical_History_24", "Medical_History_32")
MEDICAL_NUMERIC_COLUMNS = tuple(f"Medical_History_{i}" for i in (1, 10, 15, 24, 32))
RESPONSE_GROUP_SIZES = (2, 3, 3)


class MedicalTailEncoder:
    def __init__(self, frame: pd.DataFrame, targets: np.ndarray):
        self.history_columns = [name for name in frame if name.startswith("Medical_History_")
                                and name not in MEDICAL_NUMERIC_COLUMNS]
        self.keyword_columns = [name for name in frame if name.startswith("Medical_Keyword_")]
        self.numeric_columns = [name for name in MEDICAL_NUMERIC_COLUMNS if name in frame]
        self.history_encoder = None
        if self.history_columns:
            self.history_encoder = OneHotEncoder(handle_unknown="ignore").fit(frame[self.history_columns])
        self.ridge = Ridge(alpha=50.0, solver="lsqr").fit(self._design(frame), targets)

    def _design(self, frame: pd.DataFrame) -> csr_matrix:
        blocks = [
            csr_matrix(frame[self.keyword_columns].fillna(0).to_numpy(dtype=np.float64)),
            csr_matrix(frame[self.numeric_columns].notna().to_numpy(dtype=np.float64)),
        ]
        if self.history_encoder is not None:
            blocks.insert(0, self.history_encoder.transform(frame[self.history_columns]))
        return hstack(blocks, format="csr")

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.ridge.predict(self._design(frame))


class ApplicantFeatures:
    def __init__(self, frame: pd.DataFrame):
        self.columns = [name for name in frame if name not in ("Id", "Response")]
        self.missing_columns = [name for name in self.columns if frame[name].isna().any()]
        self.keyword_columns = [name for name in self.columns if name.startswith("Medical_Keyword_")]
        self.continuous_columns = [name for name in CONTINUOUS_COLUMNS if name in self.columns]
        self.binary_values = {}
        self.vocabularies = {}
        coded, continuous = self._source_columns(frame)
        for name in coded:
            counts = coded[name].value_counts()
            if name != "Product_Info_2" and len(counts) <= 2 and name in self.columns:
                self.binary_values[name] = counts.index[-1] if len(counts) == 2 else None
            else:
                minimum = 8 if name == "Medical_History_2" else 1
                self.vocabularies[name] = {
                    value: index for index, value in enumerate(counts[counts >= minimum].index, start=1)
                }

        self.center = continuous.mean().fillna(0).to_numpy(dtype=np.float32)
        self.scale = continuous.std(ddof=0).fillna(0).to_numpy(dtype=np.float32)
        self.scale[self.scale < 1e-6] = 1
        self.hinge_indices = [continuous.columns.get_loc(name) for name in (*BODY_COLUMNS, "Product_Info_4")
                              if name in continuous]
        scaled = self._scale(continuous)
        self.knots = np.quantile(scaled[:, self.hinge_indices], [0.15, 0.35, 0.65, 0.85], axis=0).T
        self.knots = self.knots.astype(np.float32)
        self.spikes = {}
        for name in SPIKE_COLUMNS:
            if name in frame:
                counts = frame[name].value_counts()
                common = counts[counts >= max(8, 0.05 * counts.sum())].head(6)
                self.spikes[name] = common.index.to_numpy()

    def _source_columns(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        coded_columns = [name for name in self.columns
                         if name not in self.continuous_columns and name not in self.keyword_columns]
        coded = frame[coded_columns].copy()
        if "Product_Info_2" in coded:
            product = coded["Product_Info_2"].astype("string")
            coded["product_letter"] = product.str[:1]
            coded["product_number"] = product.str[1:]
        continuous = frame[self.continuous_columns].copy()
        keyword_count = frame[self.keyword_columns].sum(axis=1)
        missing = frame[self.columns].isna()
        continuous["keyword_count"] = np.log1p(keyword_count)
        continuous["missing_count"] = missing.sum(axis=1)
        for prefix in ("Medical_History_", "Family_Hist_"):
            continuous[prefix + "missing_count"] = missing.filter(regex="^" + prefix).sum(axis=1)
        if "BMI" in continuous:
            continuous["bmi_by_keywords"] = continuous["BMI"] * continuous["keyword_count"]
            continuous["bmi_by_medical_missing"] = continuous["BMI"] * continuous["Medical_History_missing_count"]
            if "Ins_Age" in continuous:
                continuous["bmi_by_age"] = continuous["BMI"] * continuous["Ins_Age"]
        return coded, continuous

    def _scale(self, continuous: pd.DataFrame) -> np.ndarray:
        values = (continuous.to_numpy(dtype=np.float32) - self.center) / self.scale
        return np.nan_to_num(np.clip(values, -6, 6), nan=0.0)

    def transform(self, frame: pd.DataFrame, tail_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        coded, continuous = self._source_columns(frame)
        dense = self._scale(continuous)
        hinges = np.maximum(dense[:, self.hinge_indices, None] - self.knots, 0)
        indicators = [coded[name].eq(value).fillna(False).to_numpy(dtype=np.float32)
                      for name, value in self.binary_values.items()]
        spikes = [(frame[name].to_numpy()[:, None] == values).astype(np.float32)
                  for name, values in self.spikes.items()]
        numeric = np.concatenate([
            dense,
            hinges.reshape(len(frame), len(self.hinge_indices) * self.knots.shape[1]),
            frame[self.keyword_columns].fillna(0).to_numpy(dtype=np.float32),
            frame[self.missing_columns].isna().to_numpy(dtype=np.float32),
            *(flag[:, None] for flag in indicators),
            *spikes,
            tail_scores,
        ], axis=1)
        categories = np.empty((len(frame), len(self.vocabularies)), dtype=np.int64)
        for index, (name, vocabulary) in enumerate(self.vocabularies.items()):
            categories[:, index] = coded[name].map(vocabulary).fillna(0).to_numpy(dtype=np.int64)
        return numeric, categories


class OrdinalResidualNet(nn.Module):
    def __init__(self, n_numeric: int, cardinalities: list[int], prior: torch.Tensor):
        super().__init__()
        width = 128
        embedding_dims = [min(16, max(3, round(size ** 0.5))) for size in cardinalities]
        self.embeddings = nn.ModuleList([
            nn.Embedding(size, dim, padding_idx=0) for size, dim in zip(cardinalities, embedding_dims)
        ])
        n_tail_scores = 2
        n_numeric -= n_tail_scores
        self.project = nn.Linear(n_numeric + sum(embedding_dims), width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                          nn.Dropout(0.18), nn.Linear(width, width), nn.Dropout(0.08))
            for _ in range(2)
        ])
        n_outputs = len(prior) + len(RESPONSE_GROUP_SIZES)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_outputs))
        self.main_effects = nn.Linear(n_numeric, n_outputs, bias=False)
        nn.init.zeros_(self.main_effects.weight)
        # Add input columns without changing the initialization of P23's weights.
        self.tail_project = nn.Parameter(torch.zeros(width, n_tail_scores))
        self.tail_main_effects = nn.Parameter(torch.zeros(n_outputs, n_tail_scores))
        with torch.no_grad():
            group_priors = torch.stack([group.sum() for group in prior.split(RESPONSE_GROUP_SIZES)])
            # Within-group log softmax converts the class priors to conditional priors.
            self.head[-1].bias.copy_(torch.cat((group_priors, prior)).log())
            self.head[-1].weight.mul_(0.15)

    def forward(self, numeric: torch.Tensor, categories: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        numeric, tail_scores = numeric.split((self.main_effects.in_features, self.tail_main_effects.shape[1]), dim=1)
        embeddings = [embedding(categories[:, i]) for i, embedding in enumerate(self.embeddings)]
        hidden = self.project(torch.cat([numeric, *embeddings], dim=1)) + F.linear(tail_scores, self.tail_project)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        logits = self.head(hidden) + self.main_effects(numeric) + F.linear(tail_scores, self.tail_main_effects)
        group_logits, *conditional_logits = logits.split((len(RESPONSE_GROUP_SIZES), *RESPONSE_GROUP_SIZES), dim=1)
        group_log_probs = group_logits.log_softmax(dim=1)
        class_log_probs = torch.cat([
            within_group.log_softmax(dim=1) + group_log_probs[:, i:i + 1]
            for i, within_group in enumerate(conditional_logits)
        ], dim=1)
        return class_log_probs, group_log_probs


def _train_member(
    train_df: pd.DataFrame,
    eval_frames: list[pd.DataFrame],
    device: torch.device,
    seed: int,
) -> list[np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = train_df["Response"].to_numpy(dtype=np.int64)
    groups = [rng.permutation(np.flatnonzero(labels == level)) for level in range(1, 9)]
    split = [(group[len(group) // 10:], group[:len(group) // 10]) for group in groups]
    training, holdout = (np.concatenate(indices) for indices in zip(*split))
    fitting_frame = train_df.iloc[training]
    features = ApplicantFeatures(fitting_frame)
    fitting_labels = labels[training]
    tail_targets = np.column_stack((fitting_labels <= 2, fitting_labels >= 7)).astype(np.float64)
    cross_fitted = np.zeros_like(tail_targets)
    n_splits = min(5, len(fitting_frame))
    if n_splits >= 2:
        inner_cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for inner_fit, inner_holdout in inner_cv.split(fitting_frame):
            encoder = MedicalTailEncoder(fitting_frame.iloc[inner_fit], tail_targets[inner_fit])
            cross_fitted[inner_holdout] = encoder.predict(fitting_frame.iloc[inner_holdout])
    tail_encoder = MedicalTailEncoder(fitting_frame, tail_targets)
    tail_center = cross_fitted.mean(axis=0)

    def encode(frame: pd.DataFrame, tail_scores: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        centered_scores = (tail_scores - tail_center).astype(np.float32)
        numeric, categories = features.transform(frame, centered_scores)
        return torch.from_numpy(numeric).to(device), torch.from_numpy(categories).to(device)

    train_inputs = encode(fitting_frame, cross_fitted)
    if len(holdout):
        holdout_frame = train_df.iloc[holdout]
        holdout_inputs = encode(holdout_frame, tail_encoder.predict(holdout_frame))
    else:
        holdout, holdout_inputs = training, train_inputs
    target = torch.as_tensor(fitting_labels - 1, device=device)
    group_lookup = torch.tensor(np.repeat(np.arange(len(RESPONSE_GROUP_SIZES)), RESPONSE_GROUP_SIZES), device=device)
    group_target = group_lookup[target]
    holdout_target = torch.as_tensor(labels[holdout], dtype=torch.float32, device=device)
    ordinal_target = (target[:, None] > torch.arange(7, device=device)).float()
    response_values = torch.arange(1, 9, dtype=torch.float32, device=device)
    class_counts = torch.from_numpy(np.bincount(fitting_labels - 1, minlength=8))
    prior = (class_counts + 0.5) / (len(training) + 4)
    cardinalities = [len(vocab) + 1 for vocab in features.vocabularies.values()]
    model = OrdinalResidualNet(train_inputs[0].shape[1], cardinalities, prior).to(device)
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.65)).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025,
                                  fused=device.type == "cuda")
    max_epochs, batch_size = 64, 512
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=0.00015)
    best_loss, best_epoch = float("inf"), 0
    best_state = None
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(training), device=device)
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            class_log_probs, group_log_probs = model(*(values[batch] for values in train_inputs))
            probabilities = class_log_probs.exp()
            # Each threshold k sums the probability mass of classes k+1 through 8.
            exceedance = probabilities[:, 1:].flip(1).cumsum(dim=1).flip(1)
            ranked_probability_score = F.mse_loss(exceedance, ordinal_target[batch])
            class_loss = F.nll_loss(class_log_probs, target[batch])
            group_loss = F.nll_loss(group_log_probs, group_target[batch])
            loss = class_loss + ranked_probability_score + 0.35 * group_loss
            loss.backward()
            optimizer.step()
        schedule.step()
        averaged.update_parameters(model)
        with torch.no_grad():
            class_log_probs, _ = averaged(*holdout_inputs)
            expected = class_log_probs.exp() @ response_values
            stop_loss = F.mse_loss(expected, holdout_target).item()
        if stop_loss < best_loss:
            best_loss, best_epoch = stop_loss, epoch
            best_state = {name: value.detach().clone() for name, value in averaged.module.state_dict().items()}
        if epoch >= 15 and epoch - best_epoch >= 10:
            break

    model.load_state_dict(best_state)
    model.eval()
    predictions = []
    with torch.inference_mode():
        for frame in eval_frames:
            if not len(frame):
                predictions.append(np.empty((0, 8), dtype=np.float32))
                continue
            numeric, categories = encode(frame, tail_encoder.predict(frame))
            chunks = []
            for start in range(0, len(numeric), 2048):
                class_log_probs, _ = model(numeric[start:start + 2048], categories[start:start + 2048])
                chunks.append(class_log_probs.exp().cpu().numpy())
            predictions.append(np.concatenate(chunks))
    return predictions


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return class probabilities in Response order 1 through 8 for each applicant."""
    torch.set_num_threads(max(1, int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = [val_df] if test_df is None else [val_df, test_df]
    predictions = [_train_member(train_df, frames, device, seed) for seed in (42, 173)]
    averaged = [np.mean(members, axis=0) for members in zip(*predictions)]
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return averaged[0], averaged[1] if test_df is not None else None
