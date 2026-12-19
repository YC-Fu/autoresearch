"""Exposure-weighted landmark completion hazards for Porto taxi trips."""

import math
import os

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F


REMAINING_EDGES = np.array([
    0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 115, 155,
    210, 285, 390, 540, 760, 1100, 1700, 2600,
])
AGE_EDGES = np.array([0, 1, 3, 6, 10, 16, 25, 38, 55, 80, 115, 170, 250, 375, 600, 1000, 1700, 3000])
AGE_CENTERS = np.log1p((AGE_EDGES + np.r_[AGE_EDGES[1:] - 1, 4200]) / 2)
METADATA_WIDTH = 17
ROUTE_WIDTH = 17
PHASE_WIDTH = 9
MAP_GROUPS = 5
MAP_SPACING = 0.25
MAP_SIZE = 193
PICKUP_PRIOR_WIDTH = 6
PROGRESS_AGE_EDGES = np.array([1, 9, 25, 60, 120])
PROGRESS_HORIZONS = (4, 20, 60)
PROGRESS_WIDTH = len(PROGRESS_HORIZONS)
COMPLETION_PRIOR_WIDTH = 2
DIRECTION_MAP_SIZE = 97
DIRECTION_MAP_SPACING = 0.5
DIRECTION_SECTORS = 4
DIRECTION_PRIOR_WIDTH = PROGRESS_WIDTH
CURRENT_PRIOR_WIDTH = COMPLETION_PRIOR_WIDTH + 2 * PROGRESS_WIDTH + DIRECTION_PRIOR_WIDTH
MOTION_END = 4 + ROUTE_WIDTH
PHASE_END = MOTION_END + PHASE_WIDTH
ROUTE_COLUMNS = PHASE_END + 2


def map_cells(xy, spacing=MAP_SPACING, size=MAP_SIZE):
    positions = xy / spacing + size // 2
    valid = np.isfinite(positions).all(axis=1)
    valid &= ((positions >= 0) & (positions <= size - 1)).all(axis=1)
    cells = np.rint(np.where(valid[:, None], positions, 0)).astype(np.int32)
    cells[~valid] = size
    return cells[:, 0], cells[:, 1]


def call_indices(frame):
    return pd.Categorical(frame["CALL_TYPE"], categories=list("ABC")).codes + 1


def progress_age_bands(ages):
    return np.searchsorted(PROGRESS_AGE_EDGES[1:], ages, side="right")


def direction_coordinates(route):
    east, north = route[:, PHASE_END:ROUTE_COLUMNS].T
    angle = np.arctan2(north, east) * (DIRECTION_SECTORS / (2 * np.pi))
    return angle, np.hypot(east, north)


def directional_priors(rows, ages, remaining, weights, route):
    """Estimate the heading's effect relative to other headings at the same location and age."""
    size = DIRECTION_MAP_SIZE
    counts = np.zeros((MAP_GROUPS, len(PROGRESS_AGE_EDGES), DIRECTION_SECTORS,
                       2 + DIRECTION_PRIOR_WIDTH, size, size))
    for first in range(0, len(rows), 65536):
        batch = slice(first, first + 65536)
        x, y = map_cells(route[batch, 2:4], DIRECTION_MAP_SPACING, size)
        angle, strength = direction_coordinates(route[batch])
        valid = (x < size) & (strength > 0)
        sector = np.floor(angle[valid] + 0.5).astype(np.int32) % DIRECTION_SECTORS
        keys = (rows[batch][valid] % MAP_GROUPS, progress_age_bands(ages[batch][valid]),
                sector, x[valid], y[valid])
        exposure = weights[batch][valid] * strength[valid]
        np.add.at(counts[:, :, :, 0], keys, exposure)
        np.add.at(counts[:, :, :, 1], keys, weights[batch][valid] * exposure)
        for index, horizon in enumerate(PROGRESS_HORIZONS):
            np.add.at(counts[:, :, :, index + 2], keys, exposure * (remaining[batch][valid] <= horizon))

    sigma = 1.5
    smooth = gaussian_filter(counts, sigma=(sigma, sigma), axes=(-2, -1), mode="constant")
    pooled = smooth.sum(axis=0)
    maps = np.zeros((MAP_GROUPS + 1, len(PROGRESS_AGE_EDGES), DIRECTION_SECTORS,
                     DIRECTION_PRIOR_WIDTH, size + 1, size + 1), dtype=np.float32)
    for group in range(MAP_GROUPS + 1):
        local = np.maximum(pooled - smooth[group], 0) if group < MAP_GROUPS else pooled
        context = local.sum(axis=1, keepdims=True)
        context_rate = (context[:, :, 2:] + 0.5) / (context[:, :, :1] + 1)
        exposure = local[:, :, :1]
        support = 2 * np.pi * sigma**2 * exposure**2 / np.maximum(local[:, :, 1:2], 1e-12)
        rate = local[:, :, 2:] / np.maximum(exposure, 1e-12)
        estimate = (support * rate + 50 * context_rate) / (support + 50)
        maps[group, ..., :size, :size] = np.log(estimate / context_rate) - np.log(
            (1 - estimate) / (1 - context_rate)
        )
    return maps


def spatial_priors(train, rows, ages, remaining, weights, route):
    """Build pickup and completion maps with held-out groups of whole trips."""
    pickup = np.zeros((MAP_GROUPS, 4, 4, MAP_SIZE + 1, MAP_SIZE + 1))
    completion = np.zeros((MAP_GROUPS, 2, MAP_SIZE + 1, MAP_SIZE + 1))
    progress = np.zeros((MAP_GROUPS, len(PROGRESS_AGE_EDGES), 2 + PROGRESS_WIDTH,
                         MAP_SIZE + 1, MAP_SIZE + 1))
    calls = call_indices(train)
    polylines = train["POLYLINE"].to_numpy()
    for first in range(0, len(rows), 65536):
        batch = slice(first, first + 65536)
        trips = rows[batch]
        groups = trips % MAP_GROUPS
        initial = ages[batch] == 0
        x, y = map_cells(route[batch, :2][initial])
        pickup_keys = (groups[initial], calls[trips[initial]], x, y)
        seconds = 15 * remaining[batch][initial]
        for statistic, values in enumerate((1, np.log1p(seconds), seconds < 300, seconds > 1800)):
            np.add.at(pickup[:, :, statistic], pickup_keys, values)

        x, y = map_cells(route[batch, 2:4][~initial])
        exposure = weights[batch][~initial]
        np.add.at(completion[:, 0], (groups[~initial], x, y), exposure)
        progress_keys = (groups[~initial], progress_age_bands(ages[batch][~initial]), x, y)
        np.add.at(progress[:, :, 0], progress_keys, exposure)
        np.add.at(progress[:, :, 1], progress_keys, exposure.astype(np.float64)**2)
        ahead = remaining[batch][~initial]
        for index, horizon in enumerate(PROGRESS_HORIZONS):
            np.add.at(progress[:, :, index + 2], progress_keys, exposure * (ahead <= horizon))

    for first in range(0, len(train), 65536):
        paths = polylines[first:first + 65536]
        groups = np.arange(first, first + len(paths)) % MAP_GROUPS
        endpoints = np.array([path[-1] if len(path) > 1 else (np.nan, np.nan) for path in paths],
                             dtype=np.float32)
        endpoints -= np.array([-8.61, 41.15], dtype=np.float32)
        endpoints *= np.array([84, 111], dtype=np.float32)
        x, y = map_cells(endpoints)
        np.add.at(completion[:, 1], (groups, x, y), 1)

    def smooth_counts(counts, sigma):
        counts = counts[..., :MAP_SIZE, :MAP_SIZE]
        return gaussian_filter(counts, sigma=(sigma, sigma), axes=(-2, -1), mode="constant")

    pickup_maps = np.empty((MAP_GROUPS + 1, 4, PICKUP_PRIOR_WIDTH, MAP_SIZE + 1, MAP_SIZE + 1),
                           dtype=np.float32)
    current_maps = np.zeros((MAP_GROUPS + 1, COMPLETION_PRIOR_WIDTH, MAP_SIZE + 1, MAP_SIZE + 1),
                            dtype=np.float32)
    progress_maps = np.zeros((MAP_GROUPS + 1, len(PROGRESS_AGE_EDGES), 2 * PROGRESS_WIDTH,
                              MAP_SIZE + 1, MAP_SIZE + 1), dtype=np.float32)
    progress_context = progress.sum(axis=(-2, -1))
    pooled_progress = progress_context.sum(axis=0)
    for scale, sigma in enumerate((1.5, 5.0)):
        local_pickup = smooth_counts(pickup, sigma)
        local_completion = smooth_counts(completion, sigma)
        pickup_totals = local_pickup.sum(axis=0)
        completion_totals = local_completion.sum(axis=0)
        global_pickup = pickup.sum(axis=(0, 3, 4))
        global_completion = completion[:, :, :MAP_SIZE, :MAP_SIZE].sum(axis=(0, 2, 3))
        local_progress = smooth_counts(progress, sigma)
        progress_totals = local_progress.sum(axis=0)
        # Convert smoothed counts per cell into approximate counts in the kernel.
        kernel_area = 2 * np.pi * sigma**2
        for group in range(MAP_GROUPS + 1):
            pickup_counts = pickup_totals
            completion_counts = completion_totals
            pickup_context = global_pickup
            completion_context = global_completion
            if group < MAP_GROUPS:
                pickup_counts = np.maximum(0, pickup_counts - local_pickup[group])
                completion_counts = np.maximum(0, completion_counts - local_completion[group])
                pickup_context = pickup_context - pickup[group].sum(axis=(2, 3))
                completion_context = completion_context - completion[group, :, :MAP_SIZE, :MAP_SIZE].sum(axis=(1, 2))

            context = pickup_context.sum(axis=0)
            global_means = (context[1:] + np.array([6.0, 0.15, 0.05])) / (context[0] + 1)
            pooled = pickup_counts.sum(axis=0) * kernel_area
            pooled_means = (pooled[1:] + 30 * global_means[:, None, None]) / (pooled[:1] + 30)
            by_call = pickup_counts * kernel_area
            means = (by_call[:, 1:] + 25 * pooled_means) / (by_call[:, :1] + 25)
            fallback = (pickup_context[:, 1:] + 25 * global_means) / (pickup_context[:, :1] + 25)
            channels = slice(3 * scale, 3 * (scale + 1))
            center = np.array([6.0, 0.15, 0.05])
            feature_scale = np.array([1, 3, 3])
            pickup_maps[group, :, channels, :, :] = ((fallback - center) * feature_scale)[:, :, None, None]
            pickup_maps[group, :, channels, :MAP_SIZE, :MAP_SIZE] = (
                (means - center[:, None, None]) * feature_scale[:, None, None]
            )

            global_rate = (completion_context[1] + 1) / (completion_context[0] + 40)
            exposure, endings = completion_counts * kernel_area
            rate_ratio = (endings / global_rate + 400) / (exposure + 400)
            current_maps[group, scale, :MAP_SIZE, :MAP_SIZE] = np.log(rate_ratio)

            progress_counts = progress_totals
            age_context = pooled_progress
            if group < MAP_GROUPS:
                progress_counts = np.maximum(0, progress_totals - local_progress[group])
                age_context = pooled_progress - progress_context[group]
            age_rates = (age_context[:, 2:] + 0.5) / (age_context[:, :1] + 1)
            age_rates = age_rates[:, :, None, None]
            exposure = progress_counts[:, :1]
            local_rates = progress_counts[:, 2:] / np.maximum(exposure, 1e-12)
            # A few heavily weighted landmarks should contribute little local evidence.
            support = kernel_area * exposure**2 / np.maximum(progress_counts[:, 1:2], 1e-12)
            rates = (support * local_rates + 40 * age_rates) / (support + 40)
            channels = slice(scale * PROGRESS_WIDTH, (scale + 1) * PROGRESS_WIDTH)
            progress_maps[group, :, channels, :MAP_SIZE, :MAP_SIZE] = (
                np.log(rates / age_rates) - np.log((1 - rates) / (1 - age_rates))
            )
    return pickup_maps, current_maps, progress_maps


def lookup_priors(route, ages, calls, groups, priors):
    pickup, current, progress, directional = priors
    x, y = map_cells(route[:, :2])
    start_context = pickup[groups, calls, :, x, y]
    x, y = map_cells(route[:, 2:4])
    completion_context = current[groups, :, x, y]
    bands = progress_age_bands(ages)
    progress_context = progress[groups, bands, :, x, y]
    x, y = map_cells(route[:, 2:4], DIRECTION_MAP_SPACING, DIRECTION_MAP_SIZE)
    angle, strength = direction_coordinates(route)
    lower = np.floor(angle).astype(np.int32)
    fraction = (angle - lower).astype(np.float32)[:, None]
    lower_context = directional[groups, bands, lower % DIRECTION_SECTORS, :, x, y]
    upper_context = directional[groups, bands, (lower + 1) % DIRECTION_SECTORS, :, x, y]
    direction_context = strength[:, None] * (lower_context + fraction * (upper_context - lower_context))
    completion_context = np.column_stack([completion_context, progress_context, direction_context])
    return start_context, completion_context


def calendar_and_call(frame):
    local = pd.to_datetime(frame["TIMESTAMP"], unit="s", utc=True).dt.tz_convert("Europe/Lisbon")
    hour = (local.dt.hour.to_numpy() + local.dt.minute.to_numpy() / 60) / 24
    weekday = local.dt.dayofweek.to_numpy()
    annual = (local.dt.dayofyear.to_numpy() - 1) / 365.25
    call = frame["CALL_TYPE"]
    columns = [call.eq(kind).fillna(False).to_numpy(dtype=np.float32) for kind in "ABC"]
    columns.extend([weekday >= 5, frame["MISSING_DATA"].fillna(False).to_numpy()])
    for phase in (hour, 2 * hour, 3 * hour, (weekday + hour) / 7, 2 * (weekday + hour) / 7, annual):
        columns.extend([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)])
    return np.column_stack(columns).astype(np.float32)


def category_indices(frame, levels):
    dispatch = frame["CALL_TYPE"]
    stand = frame["ORIGIN_STAND"].where(dispatch.eq("B"))
    caller = frame["ORIGIN_CALL"].where(dispatch.eq("A"))
    return np.column_stack([
        levels[0].get_indexer(stand) + 1,
        levels[1].get_indexer(caller) + 1,
        levels[2].get_indexer(frame["TAXI_ID"]) + 1,
    ]).astype(np.int32)


def category_levels(train):
    stand = train.loc[train["CALL_TYPE"].eq("B"), "ORIGIN_STAND"]
    caller = train.loc[train["CALL_TYPE"].eq("A"), "ORIGIN_CALL"].value_counts()
    return (pd.Index(stand.dropna().unique()), caller.index[caller >= 8],
            pd.Index(train["TAXI_ID"].dropna().unique()))


def landmarks(last_age, rng):
    """Integrate over four disjoint strata of eligible 15-second snapshot ages."""
    early_end = np.minimum(last_age, 8)
    middle = early_end + (last_age - early_end) // 2
    starts = np.column_stack([np.zeros_like(last_age), np.ones_like(last_age), early_end + 1, middle + 1])
    ends = np.column_stack([np.zeros_like(last_age), early_end, middle, last_age])
    weights = (ends - starts + 1).ravel()
    keep = weights > 0
    rows = np.flatnonzero(keep) // starts.shape[1]
    exposure = weights[keep]
    ages = starts.ravel()[keep] + rng.integers(exposure)
    return rows, ages, exposure


def route_features(polylines, lengths, rows, ages):
    """Calculate motion from samples up to each landmark, including that sample."""
    starts = np.cumsum(lengths) - lengths
    xy = np.concatenate(polylines).astype(np.float32)
    xy -= np.array([-8.61, 41.15], dtype=np.float32)
    xy *= np.array([84, 111], dtype=np.float32)
    xy[~np.isfinite(xy).all(axis=1)] = np.nan
    steps = np.diff(xy, axis=0, prepend=np.full((1, 2), np.nan, dtype=np.float32))
    steps[starts[lengths > 0]] = np.nan
    distance = np.hypot(steps[:, 0], steps[:, 1])
    last_nonstop = np.maximum.accumulate(np.where(distance < 0.015, -1, np.arange(len(xy))))
    last_nonstop = np.append(last_nonstop, len(xy))

    # Only compare headings from consecutive, usable moving steps.
    moving = (distance >= 0.025) & (distance <= 0.65)
    turning = np.zeros(len(xy), dtype=bool)
    turning[1:] = moving[1:] & moving[:-1]
    turn_indices = np.flatnonzero(turning)
    previous_turn_indices = turn_indices - 1
    turn_size = np.zeros(len(xy), dtype=np.float32)
    dots = (steps[turn_indices] * steps[previous_turn_indices]).sum(axis=1)
    cosine = dots / (distance[turn_indices] * distance[previous_turn_indices])
    turn_size[turn_indices] = (1 - np.clip(cosine, -1, 1)) / 2
    increments = np.column_stack([
        np.minimum(np.nan_to_num(distance), 1.5), distance < 0.015, distance > 0.65,
        turn_size, turning,
    ])
    cumulative = np.vstack([np.cumsum(increments, axis=0, dtype=np.float64), np.zeros(increments.shape[1])])
    xy = np.vstack([xy, [np.nan, np.nan]]).astype(np.float32)
    n_points = lengths[rows]
    start = np.where(n_points > 0, starts[rows], len(xy) - 1)
    end = start + np.minimum(ages, np.maximum(n_points - 1, 0))
    pickup, current = xy[start], xy[end]
    progress = current - pickup
    pickup_distance = np.hypot(progress[:, 0], progress[:, 1])
    displacement = np.nan_to_num(pickup_distance)
    observed_steps = end - start
    total = cumulative[end] - cumulative[start]
    route = [
        np.log1p(total[:, 0]), np.log1p(displacement),
        displacement / np.maximum(total[:, 0], displacement + 0.01),
        np.log1p(8 * total[:, 0] / np.maximum(observed_steps, 1)),
        total[:, 1] / np.maximum(observed_steps, 1), total[:, 2] / np.maximum(observed_steps, 1),
        np.arcsinh(np.nan_to_num(progress[:, 0]) / 2), np.arcsinh(np.nan_to_num(progress[:, 1]) / 2),
    ]
    for window in (3, 12):
        previous = np.maximum(start, end - window)
        recent = cumulative[end] - cumulative[previous]
        span = np.maximum(end - previous, 1)
        shift = current - xy[previous]
        net = np.nan_to_num(np.hypot(shift[:, 0], shift[:, 1]))
        route.extend([
            np.log1p(8 * recent[:, 0] / span), recent[:, 1] / span,
            np.log1p(8 * net / span), recent[:, 2] / span,
        ])
    route.append(observed_steps > 0)

    recent_start = np.maximum(start, end - 6)
    earlier_start = np.maximum(start, end - 32)
    recent = cumulative[end] - cumulative[recent_start]
    earlier = cumulative[recent_start] - cumulative[earlier_start]
    recent_span = np.maximum(end - recent_start, 1)
    earlier_span = recent_start - earlier_start
    recent_speed = np.log1p(8 * recent[:, 0] / recent_span)
    earlier_speed = np.log1p(8 * earlier[:, 0] / np.maximum(earlier_span, 1))
    prior_shift = xy[earlier_start] - pickup
    prior_displacement = np.hypot(prior_shift[:, 0], prior_shift[:, 1])
    radial_progress = np.nan_to_num(pickup_distance - prior_displacement)
    phase = [
        np.log1p(end - np.maximum(start, last_nonstop[end])),
        recent_speed * (recent_span / 6),
        (recent_speed - earlier_speed) * np.minimum(earlier_span / 6, 1),
        (recent[:, 1] / recent_span - earlier[:, 1] / np.maximum(earlier_span, 1))
        * np.minimum(earlier_span / 6, 1),
        recent[:, 3] / (recent[:, 4] + 2),
        earlier[:, 3] / (earlier[:, 4] + 2),
        total[:, 3] / (total[:, 4] + 2),
        np.log1p(recent[:, 4]) / 2,
        np.arcsinh(radial_progress / 0.5),
    ]
    heading = np.nan_to_num(current - xy[recent_start])
    heading_distance = np.hypot(heading[:, 0], heading[:, 1])
    heading_scale = np.maximum.reduce([recent[:, 0], heading_distance, np.full(len(rows), 0.10)])
    heading *= ((recent[:, 2] == 0) / heading_scale)[:, None]
    return np.column_stack([pickup, current, *route, *phase, heading]).astype(np.float32)


def training_landmarks(train):
    polylines = train["POLYLINE"].to_numpy()
    lengths = np.fromiter(map(len, polylines), dtype=np.int32, count=len(train))
    durations = np.rint(train["TRAVEL_TIME"].to_numpy() / 15).astype(np.int32)
    last_age = np.minimum(np.maximum(lengths - 1, 0), durations)
    count = (len(train) + np.count_nonzero(last_age) + np.count_nonzero(last_age > 8)
             + np.count_nonzero(last_age > 9))
    sample_rows = np.empty(count, dtype=np.int32)
    ages = np.empty(count, dtype=np.int32)
    remaining = np.empty(count, dtype=np.int32)
    weights = np.empty(count, dtype=np.float32)
    route = np.empty((count, ROUTE_COLUMNS + PICKUP_PRIOR_WIDTH + CURRENT_PRIOR_WIDTH), dtype=np.float32)
    rng = np.random.default_rng(17)
    offset = 0
    for first in range(0, len(train), 4096):
        chunk = slice(first, first + 4096)
        rows, age, exposure = landmarks(last_age[chunk], rng)
        stop = offset + len(rows)
        batch = slice(offset, stop)
        route[batch, :ROUTE_COLUMNS] = route_features(polylines[chunk], lengths[chunk], rows, age)
        sample_rows[batch] = rows + first
        ages[batch] = age
        remaining[batch] = durations[rows + first] - age
        weights[batch] = exposure
        offset = stop
    return sample_rows, ages, remaining, weights, route


def baseline_hazards(ages, remaining, weights):
    events = np.searchsorted(REMAINING_EDGES, remaining, side="right") - 1
    bands = np.searchsorted(AGE_EDGES, ages, side="right") - 1
    counts = np.bincount(bands * len(REMAINING_EDGES) + events, weights=weights,
                         minlength=len(AGE_EDGES) * len(REMAINING_EDGES)).reshape(len(AGE_EDGES), -1)
    # Shrink the age-specific completion rates toward the pooled risk-set rates.
    risk = np.cumsum(counts[:, ::-1], axis=1)[:, ::-1]
    pooled_rates = (counts.sum(axis=0) + 0.5) / (risk.sum(axis=0) + 1)
    rate = (counts + 60 * pooled_rates) / (risk + 60)
    rate = np.clip(rate[:, :-1], 0.0002, 0.9998)
    weighted_log = np.bincount(events, weights=weights * np.log1p(15 * remaining), minlength=len(REMAINING_EDGES))
    next_edges = np.r_[REMAINING_EDGES[1:] - 1, 4400]
    prior_log = np.log1p(15 * np.sqrt(REMAINING_EDGES * next_edges))
    representative_seconds = np.expm1((weighted_log + 12 * prior_log) / (counts.sum(axis=0) + 12))
    return events.astype(np.int32), np.log(rate / (1 - rate)), representative_seconds


def expected_log_duration(logits, elapsed, residual_seconds):
    log_survival = F.pad(torch.cumsum(F.logsigmoid(-logits), dim=1), (1, 0))
    mass = torch.cat([log_survival[:, :-1].exp() * logits.sigmoid(),
                      log_survival[:, -1:].exp()], dim=1)
    return (mass * torch.log1p(elapsed[:, None] + residual_seconds)).sum(dim=1)


class GeographicSurface(nn.Module):
    def __init__(self, spacing, size):
        super().__init__()
        self.spacing = spacing
        self.size = size
        self.embedding = nn.Embedding(size * size + 1, 8, padding_idx=0)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, xy):
        valid = torch.isfinite(xy).all(dim=1, keepdim=True)
        position = torch.nan_to_num(xy) / self.spacing + (self.size - 1) / 2
        position = position.clamp(0, self.size - 1.0001)
        corner = position.long()
        x, y = (position - corner).unbind(dim=1)
        cell = corner[:, 0] + self.size * corner[:, 1] + 1
        neighbors = torch.stack([cell, cell + 1, cell + self.size, cell + self.size + 1], dim=1)
        weights = torch.stack([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y], dim=1)
        return (self.embedding(neighbors * valid) * weights.unsqueeze(-1)).sum(dim=1)


class LandmarkHazards(nn.Module):
    def __init__(self, baseline, category_sizes):
        super().__init__()
        self.register_buffer("baseline", torch.as_tensor(baseline, dtype=torch.float32))
        self.register_buffer("age_centers", torch.as_tensor(AGE_CENTERS, dtype=torch.float32))
        knots = np.array([0, 1, 2, 4, 7, 10, 13, 16, 19, 23])
        axis = np.log1p(REMAINING_EDGES[:-1])
        basis = np.stack([np.interp(axis, axis[knots], row) for row in np.eye(len(knots))])
        self.register_buffer("hazard_basis", torch.as_tensor(basis, dtype=torch.float32))
        self.pickup_surface = GeographicSurface(0.55, 33)
        self.current_surface = GeographicSurface(0.85, 29)
        self.categories = nn.ModuleList(nn.Embedding(size + 1, 4, padding_idx=0) for size in category_sizes)
        for embedding in self.categories:
            nn.init.zeros_(embedding.weight)
        self.dropout = nn.Dropout(0.12)
        width = len(knots)
        self.pickup_effect = nn.Sequential(nn.Linear(METADATA_WIDTH + 4 + 3 + 8 + 12 + PICKUP_PRIOR_WIDTH, 48), nn.SiLU(),
                                           nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, width))
        self.motion_input = nn.Linear(ROUTE_WIDTH + 4 + 3 + 16 + 5 + COMPLETION_PRIOR_WIDTH, 64)
        self.motion_effect = nn.Sequential(nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, width))
        for network in (self.pickup_effect, self.motion_effect):
            nn.init.zeros_(network[-1].weight)
            nn.init.zeros_(network[-1].bias)
        self.progress_input = nn.Linear(2 * PROGRESS_WIDTH, 64, bias=False)
        nn.init.zeros_(self.progress_input.weight)
        self.phase_input = nn.Linear(PHASE_WIDTH, 64, bias=False)
        nn.init.zeros_(self.phase_input.weight)
        self.direction_weight = nn.Parameter(torch.zeros(64, DIRECTION_PRIOR_WIDTH + 2))

    def forward(self, age, metadata, categories, route):
        log_age = torch.log1p(age.float())
        upper = torch.searchsorted(self.age_centers, log_age).clamp(1, len(AGE_EDGES) - 1)
        lower = upper - 1
        fraction = ((log_age - self.age_centers[lower]) /
                    (self.age_centers[upper] - self.age_centers[lower])).clamp(0, 1)
        baseline = torch.lerp(self.baseline[lower], self.baseline[upper], fraction[:, None])
        age_features = torch.stack([log_age / 5, age == 0, torch.exp(-age.float() / 4),
                                    torch.tanh((log_age - 4) / 2)], dim=1)
        pickup, current = route[:, :2], route[:, 2:4]
        pickup_xy = torch.asinh(torch.nan_to_num(pickup) / 3)
        current_xy = torch.asinh(torch.nan_to_num(current) / 3)
        pickup_surface = self.dropout(self.pickup_surface(pickup))
        current_surface = self.dropout(self.current_surface(current))
        identifiers = [self.dropout(embedding(categories[:, j])) for j, embedding in enumerate(self.categories)]
        pickup_available = torch.isfinite(pickup).all(dim=1, keepdim=True)
        pickup_prior = route[:, ROUTE_COLUMNS:ROUTE_COLUMNS + PICKUP_PRIOR_WIDTH]
        completion_start = ROUTE_COLUMNS + PICKUP_PRIOR_WIDTH
        progress_start = completion_start + COMPLETION_PRIOR_WIDTH
        completion_prior = route[:, completion_start:progress_start]
        direction_start = progress_start + 2 * PROGRESS_WIDTH
        progress_prior = route[:, progress_start:direction_start]
        route_motion = route[:, 4:MOTION_END]
        route_phase = route[:, MOTION_END:PHASE_END]
        direction = torch.cat([route[:, PHASE_END:ROUTE_COLUMNS], route[:, direction_start:]], dim=1)
        context = torch.cat([metadata, age_features, pickup_xy, pickup_available, pickup_surface,
                             *identifiers, pickup_prior], dim=1)
        motion = torch.cat([route_motion, age_features, current_xy, torch.isfinite(current).all(dim=1, keepdim=True),
                            pickup_surface, current_surface, metadata[:, [0, 1, 2, 5, 6]], completion_prior], dim=1)
        motion_hidden = self.motion_input(motion) + self.progress_input(progress_prior) + self.phase_input(route_phase)
        motion_hidden = motion_hidden + F.linear(direction, self.direction_weight)
        coefficients = self.pickup_effect(context) + self.motion_effect(motion_hidden) * route_motion[:, -1:]
        return baseline + coefficients @ self.hazard_basis


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit the landmark hazards and return their implied log-scale Bayes estimates."""
    if train_df.empty:
        def elapsed(frame):
            return np.maximum(0, frame["POLYLINE"].map(len).to_numpy() - 1) * 15.0
        return elapsed(val_df), elapsed(test_df) if test_df is not None else None

    threads = int(os.environ.get("AUTORESEARCH_NUM_THREADS", "4"))
    torch.set_num_threads(threads)
    torch.manual_seed(19)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    levels = category_levels(train_df)
    rows, ages, remaining, weights, route = training_landmarks(train_df)
    priors = (*spatial_priors(train_df, rows, ages, remaining, weights, route),
              directional_priors(rows, ages, remaining, weights, route))
    calls = call_indices(train_df)
    for first in range(0, len(rows), 65536):
        batch = slice(first, first + 65536)
        trips = rows[batch]
        pickup_prior, current_prior = lookup_priors(route[batch], ages[batch], calls[trips],
                                                   trips % MAP_GROUPS, priors)
        route[batch, ROUTE_COLUMNS:ROUTE_COLUMNS + PICKUP_PRIOR_WIDTH] = pickup_prior
        route[batch, ROUTE_COLUMNS + PICKUP_PRIOR_WIDTH:] = current_prior
    events, baseline, representatives = baseline_hazards(ages, remaining, weights)
    metadata = calendar_and_call(train_df)
    categories = category_indices(train_df, levels)
    total_steps = ages + remaining
    arrays = (rows, ages, weights, route, events, total_steps, metadata, categories)
    storage = device
    if device.type == "cuda" and sum(array.nbytes for array in arrays) + 1_500_000_000 > torch.cuda.mem_get_info()[0]:
        storage = torch.device("cpu")
    rows_t, ages_t, weights_t, route_t, events_t, total_steps_t, metadata_t, categories_t = (
        torch.as_tensor(array, device=storage) for array in arrays
    )
    count = len(rows)
    del arrays, rows, ages, remaining, weights, route, events, total_steps, metadata, categories
    model = LandmarkHazards(baseline, [len(index) for index in levels]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
    batch_size = int(np.clip(2 ** round(math.log2(max(count / 150, 256))), 256, 4096))
    epochs = int(np.clip(1100 / math.ceil(count / batch_size), 5, 20))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0004)
    bins = torch.arange(len(REMAINING_EDGES) - 1, device=device)
    residual_seconds = torch.as_tensor(representatives, dtype=torch.float32, device=device)
    for _ in range(epochs):
        for batch in torch.randperm(count, device=storage).split(batch_size):
            trips = rows_t[batch].long()
            event = events_t[batch].to(device)
            weight = weights_t[batch].to(device)
            age = ages_t[batch].to(device)
            logits = model(age, metadata_t[trips].to(device),
                           categories_t[trips].to(device), route_t[batch].to(device))
            risk = bins <= event[:, None]
            hazard_loss = ((F.softplus(logits) - (bins == event[:, None]) * logits) * risk).sum(dim=1)
            log_total = expected_log_duration(logits, age.float() * 15, residual_seconds)
            target = torch.log1p(total_steps_t[batch].to(device).float() * 15)
            landmark_loss = hazard_loss + 1.5 * (log_total - target).square()
            loss = (landmark_loss * weight).sum() / weight.sum()
            loss = loss + 0.004 * (logits[:, 2:] - 2 * logits[:, 1:-1] + logits[:, :-2]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()

    del optimizer, rows_t, ages_t, weights_t, route_t, events_t, total_steps_t, metadata_t, categories_t
    model.eval()
    residual_seconds = torch.as_tensor(representatives, dtype=torch.float64, device=device)

    @torch.inference_mode()
    def predict(frame):
        polylines = frame["POLYLINE"].to_numpy()
        lengths = np.fromiter(map(len, polylines), dtype=np.int32, count=len(frame))
        age = np.maximum(lengths - 1, 0)
        context = calendar_and_call(frame)
        calls = call_indices(frame)
        identifiers = category_indices(frame, levels)
        predictions = np.empty(len(frame), dtype=np.float64)
        for first in range(0, len(frame), 4096):
            chunk = slice(first, first + 4096)
            feature_rows = np.arange(len(lengths[chunk]))
            route = route_features(polylines[chunk], lengths[chunk], feature_rows, age[chunk])
            route = np.column_stack([route, *lookup_priors(route, age[chunk], calls[chunk],
                                                          np.full(len(route), MAP_GROUPS), priors)])
            age_t = torch.as_tensor(age[chunk], device=device)
            logits = model(age_t, torch.as_tensor(context[chunk], device=device),
                           torch.as_tensor(identifiers[chunk], device=device), torch.as_tensor(route, device=device))
            elapsed = age_t.double() * 15
            log_total = expected_log_duration(logits.double(), elapsed, residual_seconds)
            predictions[chunk] = torch.maximum(log_total.expm1(), elapsed).cpu().numpy()
        return predictions

    result = predict(val_df), predict(test_df) if test_df is not None else None
    del model, residual_seconds, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
