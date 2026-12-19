"""Masked temporal convolutions for snapshot-conditioned taxi durations."""

import math
import os

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


EARLY_STEPS = 12
RECENT_STEPS = 24


def local_minute(timestamps):
    local = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Europe/Lisbon")
    return (local.dayofweek * 1440 + local.hour * 60 + local.minute).to_numpy(np.int32, copy=True)


def category(column, buckets):
    values = column.to_numpy(dtype=np.int64, na_value=-1)
    return np.where(values >= 0, 1 + values % (buckets - 1), 0)


def cumulative_motion(points):
    # Prefix queries subtract two counters from the same trip, so edges between trips cancel.
    totals = torch.zeros((len(points), 3), dtype=torch.int32, device=points.device)
    meters = points.new_tensor([84000, 111000])
    for start in range(1, len(points), 1 << 20):
        end = min(start + (1 << 20), len(points))
        distance = ((points[start:end] - points[start - 1:end - 1]) * meters).norm(dim=1)
        usable = torch.isfinite(distance) & (distance <= 750)
        increments = torch.stack((torch.where(usable, distance.round(), 0), usable & (distance < 15), usable), dim=1)
        torch.cumsum(increments, dim=0, dtype=torch.int32, out=totals[start:end])
        totals[start:end].add_(totals[start - 1])
    # Global int32 wraparound cancels on subtraction for every supported within-trip interval.
    return totals


def motion_rates(counts, steps):
    distance, stops, usable = counts.float().unbind(dim=-1)
    denominator = usable.clamp_min(1)
    return torch.stack((torch.log1p(distance / denominator / 80), stops / denominator,
                        usable / steps.clamp_min(1)), dim=-1)


class Trips:
    def __init__(self, frame, device):
        polylines = frame["POLYLINE"].to_numpy()
        self.lengths = np.fromiter(map(len, polylines), dtype=np.int64, count=len(frame))
        offsets = np.cumsum(self.lengths) - self.lengths + 1
        points = np.empty((int(self.lengths.sum()) + 1, 2), dtype=np.float32)
        points[0] = np.nan
        if len(frame):
            np.concatenate(polylines, axis=0, out=points[1:])
        self.points = torch.as_tensor(points, device=device)
        self.motion_totals = cumulative_motion(self.points)
        self.offsets = torch.as_tensor(offsets, device=device)
        self.length_tensor = torch.as_tensor(self.lengths, device=device)
        self.timestamps = frame["TIMESTAMP"].to_numpy(dtype=np.int64)
        call_type = frame["CALL_TYPE"].map({"A": 1, "B": 2, "C": 3}).fillna(0).to_numpy(np.int64)
        stand = np.where(call_type == 2, category(frame["ORIGIN_STAND"], 64), 0)
        caller = np.where(call_type == 1, category(frame["ORIGIN_CALL"], 4096), 0)
        taxi = category(frame["TAXI_ID"], 1024)
        missing = frame["MISSING_DATA"].fillna(False).to_numpy(dtype=np.int64)
        self.categories = torch.as_tensor(
            np.column_stack((call_type, stand, caller, taxi, missing)), device=device,
        )
        self.departure = torch.as_tensor(local_minute(self.timestamps), device=device)
        self.device = device

    def inputs(self, rows, lengths, observed):
        device = self.device
        age = (lengths - 1).clamp_min(0)
        early = (age - RECENT_STEPS).clamp_min(0)
        bins = early.clamp_max(EARLY_STEPS)
        earlier = torch.arange(EARLY_STEPS, device=device) - EARLY_STEPS
        recent = torch.arange(RECENT_STEPS, device=device) - RECENT_STEPS
        left = ((earlier + bins[:, None]).clamp_min(0) * early[:, None]) // bins[:, None].clamp_min(1)
        right = (((earlier + bins[:, None] + 1).clamp_min(0)) * early[:, None]) // bins[:, None].clamp_min(1)
        recent_left = (age[:, None] + recent).clamp_min(0)
        recent_right = (age[:, None] + recent + 1).clamp_min(0)
        left = torch.cat((left, recent_left), dim=1)
        right = torch.cat((right, recent_right), dim=1)
        step_count = (right - left).clamp_min(1)
        mask = torch.cat((earlier + bins[:, None] >= 0, age[:, None] + recent >= 0), dim=1)

        offset = torch.where(self.length_tensor[rows] > 0, self.offsets[rows], 0)
        indices = torch.cat((left, right, (right - 1).clamp_min(0), age[:, None]), dim=1)
        gps = self.points[offset[:, None] + indices]
        valid = torch.isfinite(gps).all(dim=-1)
        center = gps.new_tensor([-8.6108, 41.1496])
        km = gps.new_tensor([84.0, 111.0])
        gps = torch.where(valid[:, :, None], (gps - center) * km, 0).clamp(-300, 300)
        start, end, previous, current = gps.split([EARLY_STEPS + RECENT_STEPS] * 3 + [1], dim=1)
        start_ok, end_ok, prev_ok, current_ok = valid.split([EARLY_STEPS + RECENT_STEPS] * 3 + [1], dim=1)
        origin = start[:, 0]
        origin_ok = start_ok[:, 0]
        current = current[:, 0]
        current_ok = current_ok[:, 0]
        mask = mask & start_ok & end_ok

        velocity = ((end - start) / step_count[:, :, None]).clamp(-3, 3)
        speed = velocity.norm(dim=-1)
        local_speed = (end - previous).norm(dim=-1).clamp_max(4)
        heading = velocity / speed.clamp_min(0.02)[:, :, None]
        prior = F.pad(heading[:, :-1], (0, 0, 1, 0))
        turn_ok = mask & F.pad(mask[:, :-1], (1, 0))
        cosine = (heading * prior).sum(dim=-1) * turn_ok
        sine = (prior[:, :, 0] * heading[:, :, 1] - prior[:, :, 1] * heading[:, :, 0]) * turn_ok
        relative = (end - current[:, None]).clamp(-30, 30)
        from_origin = (end - origin[:, None]).clamp(-30, 30)
        from_origin = from_origin * origin_ok[:, None, None]
        token_timing = torch.stack((torch.log1p(right.float() / 4),
                                    torch.log1p((age[:, None] - right).float() / 4)), dim=-1)
        recent_start = (age - RECENT_STEPS).clamp_min(0)
        last_four_start = (age - 4).clamp_min(0)
        starts = torch.cat((left, torch.stack((torch.zeros_like(age), recent_start, last_four_start), dim=1)), dim=1)
        ends = torch.cat((right, age[:, None].expand(-1, 3)), dim=1)
        counts = self.motion_totals[offset[:, None] + ends] - self.motion_totals[offset[:, None] + starts]
        rates = motion_rates(counts, ends - starts)
        segment_rates = rates[:, :-3]
        window_rates = rates[:, -3:].flatten(1)
        motion = torch.cat((
            torch.asinh(velocity * 12), torch.log1p(speed * 12)[:, :, None],
            torch.log1p(local_speed * 12 * prev_ok)[:, :, None],
            (speed < 0.015)[:, :, None], cosine[:, :, None], sine[:, :, None],
            torch.asinh(relative), torch.log1p(step_count.float())[:, :, None], segment_rates,
            torch.asinh(end / 2), torch.asinh(from_origin), token_timing,
        ), dim=-1)
        # Trailing windows end at each observed token, including downsampled early tokens.
        window_sizes = right.new_tensor([4, 12])
        trailing_start = (right.unsqueeze(-1) - window_sizes).clamp_min(0)
        trailing_steps = right.unsqueeze(-1) - trailing_start
        trailing_indices = offset[:, None, None] + trailing_start
        trailing_gps = self.points[trailing_indices]
        trailing_ok = torch.isfinite(trailing_gps).all(dim=-1)
        trailing_gps = torch.where(trailing_ok.unsqueeze(-1), (trailing_gps - center) * km, 0).clamp(-300, 300)
        trailing_counts = (self.motion_totals[offset[:, None] + right].unsqueeze(2)
                           - self.motion_totals[trailing_indices])
        path_distance, stops, usable = trailing_counts.float().unbind(dim=-1)
        direct_distance = (end.unsqueeze(2) - trailing_gps).norm(dim=-1)
        end_radius = (end - origin[:, None]).norm(dim=-1)
        start_radius = (trailing_gps - origin[:, None, None]).norm(dim=-1)
        coverage = usable / trailing_steps.clamp_min(1)
        geometry_ok = trailing_ok & (coverage >= 0.75)
        efficiency = (1000 * direct_distance / path_distance.clamp_min(15)).clamp_max(1)
        radial_speed = (end_radius.unsqueeze(-1) - start_radius) / trailing_steps.clamp_min(1)
        progress = torch.stack((efficiency * geometry_ok,
                                torch.asinh(radial_speed * 12) * (geometry_ok & origin_ok[:, None, None]),
                                stops / usable.clamp_min(1) * coverage), dim=-1).flatten(2)
        individual = (step_count == 1) & mask & prev_ok & (local_speed <= 0.75)
        prior_individual = F.pad(individual[:, :-1], (1, 0))
        stopped = local_speed < 0.015
        transition = (stopped.float() - F.pad(stopped[:, :-1].float(), (1, 0))) * (individual & prior_individual)
        motion = torch.cat((motion, progress, transition.unsqueeze(-1)), dim=-1)
        distance = counts[:, -3, 0].float() / 1000
        delta = current - origin
        displacement = delta.norm(dim=1)
        directness = (displacement / distance.clamp_min(0.01)).clamp_max(1) * (origin_ok & current_ok)
        elapsed = age.float() * 15
        numeric = torch.cat((
            torch.asinh(origin / 2), torch.asinh(current / 2), torch.asinh(delta),
            torch.log1p(displacement)[:, None], torch.log1p(distance)[:, None],
            torch.log1p(elapsed / 60)[:, None], origin_ok[:, None], current_ok[:, None],
            (lengths == 1)[:, None], self.categories[rows, 4:5], directness[:, None], window_rates,
        ), dim=1)
        return (motion, mask, end, numeric, origin, current, origin_ok, current_ok,
                self.categories[rows, :4], self.departure[rows], observed, elapsed)


class TemporalModel(nn.Module):
    def __init__(self):
        super().__init__()
        width = 32
        self.readout_heads = 4
        self.motion_in = nn.Conv1d(13, width, 1)
        self.motion_layers = nn.ModuleList(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
            for dilation in (1, 2, 4)
        )
        self.cells = nn.ModuleList(nn.Embedding(4097, 12, padding_idx=0) for _ in range(2))
        self.time = nn.Embedding(7 * 12, 8)
        self.categories = nn.ModuleList(
            nn.Embedding(size, dim, padding_idx=0)
            for size, dim in [(4, 4), (64, 12), (4096, 8), (1024, 8)]
        )
        self.metadata_input = nn.Linear(23 + 48 + 16 + 8 + 32, 96)
        self.metadata = nn.Sequential(nn.SiLU(), nn.Dropout(0.1))
        self.fusion_input = nn.Linear(96 + width * 5, 96)
        self.fusion = nn.Sequential(nn.SiLU(), nn.Dropout(0.1), nn.Linear(96, 1))
        nn.init.zeros_(self.fusion[-1].bias)
        self.route_in = nn.Conv1d(6, width, 1, bias=False)
        self.readout_query = nn.Linear(96, width)
        self.readout_key = nn.Conv1d(width, width, 1)
        self.readout_fusion = nn.Linear(width, 96, bias=False)
        nn.init.zeros_(self.route_in.weight)
        nn.init.zeros_(self.readout_fusion.weight)
        with torch.random.fork_rng(devices=[]):
            self.route_cells = nn.Embedding(4096, 12)
            self.route_place_in = nn.Linear(12, width, bias=False)
            self.context_place_in = nn.Linear(24, 96, bias=False)
            self.progress_in = nn.Conv1d(7, width, 1, bias=False)
        nn.init.zeros_(self.route_place_in.weight)
        nn.init.zeros_(self.context_place_in.weight)
        nn.init.zeros_(self.progress_in.weight)

    def route_place(self, endpoints, origin, current, valid):
        coords = torch.cat((endpoints, origin[:, None], current[:, None]), dim=1)
        # Interpolate the four neighboring one-kilometer grid vertices in metric coordinates.
        base = coords.floor()
        fx, fy = (coords - base).unbind(dim=-1)
        x, y = base.long().unbind(dim=-1)
        x0, x1 = x * 19349663, (x + 1) * 19349663
        y0, y1 = y * 83492791, (y + 1) * 83492791
        codes = torch.stack((x0 ^ y0, x1 ^ y0, x0 ^ y1, x1 ^ y1), dim=-1) % 4096
        weights = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=-1)
        embeddings = self.route_cells(codes)
        return (embeddings * (weights * valid.unsqueeze(-1)).unsqueeze(-1)).sum(dim=-2)

    def place(self, coords, valid):
        features = []
        for size, embedding in zip((0.5, 2.0), self.cells):
            # Hash fixed metric cells and share their embeddings between origin and current position.
            x, y = torch.floor(coords / size).long().unbind(dim=1)
            code = ((x * 19349663) ^ (y * 83492791)) % 4096 + 1
            features.append(embedding(code * valid))
        return torch.cat(features, dim=1)

    def forward(self, motion, mask, endpoints, numeric, origin, current, origin_ok, current_ok,
                categories, departure, observed, elapsed):
        places = self.route_place(
            endpoints, origin, current, torch.cat((mask, origin_ok[:, None], current_ok[:, None]), dim=1),
        )
        mask = mask[:, None]
        base_motion, route, progress = motion.transpose(1, 2).split((13, 6, 7), dim=1)
        route_places = self.route_place_in(places[:, :-2]).transpose(1, 2)
        hidden = F.silu(self.motion_in(base_motion) + self.route_in(route) + route_places
                        + self.progress_in(progress)) * mask
        for layer in self.motion_layers:
            hidden = (hidden + F.silu(layer(hidden))) * mask
        pooled = [hidden[:, :, -1]]
        for region in (slice(None, EARLY_STEPS), slice(EARLY_STEPS, None)):
            part = hidden[:, :, region]
            present = mask[:, :, region]
            pooled.append(part.sum(dim=2) / present.sum(dim=2).clamp_min(1))
            maximum = part.masked_fill(~present, -torch.inf).amax(dim=2)
            pooled.append(torch.where(present.any(dim=2), maximum, 0))

        metadata = [numeric, self.place(origin, origin_ok), self.place(current, current_ok)]
        for field, embedding in zip(categories.unbind(dim=1), self.categories):
            metadata.append(embedding(field))
        times = torch.stack((departure, observed), dim=1)
        clock = times % 1440
        day = times // 1440
        hour_angle = clock.float() * (2 * math.pi / 1440)
        week_angle = day.float() * (2 * math.pi / 7)
        metadata.extend((self.time(day * 12 + clock // 120).flatten(1), torch.cat((
            hour_angle.sin(), hour_angle.cos(), week_angle.sin(), week_angle.cos(),
        ), dim=1)))
        context_places = self.context_place_in(places[:, -2:].flatten(1))
        context = self.metadata(self.metadata_input(torch.cat(metadata, dim=1)) + context_places)
        # Each head pools a group of motion channels using the trip context as its query.
        query = self.readout_query(context).reshape(len(context), self.readout_heads, 1, -1)
        keys = self.readout_key(hidden).unflatten(1, (self.readout_heads, -1))
        scores = (query @ keys).squeeze(2).float() / math.sqrt(query.shape[-1])
        weights = scores.masked_fill(~mask, -1e4).softmax(dim=-1).to(hidden.dtype) * mask
        values = hidden.unflatten(1, (self.readout_heads, -1))
        attended = (values @ weights.unsqueeze(-1)).flatten(1)
        fused = self.fusion_input(torch.cat([context, *pooled], dim=1)) + self.readout_fusion(attended)
        log_remaining = self.fusion(fused).flatten().float().clamp(-12, 6)
        remaining = 450 * torch.exp(log_remaining)
        return torch.log1p(elapsed + remaining)


def draw_prefixes(rng, lengths, probabilities, mixture, weights_by_age, count):
    # Each visible prefix has equal probability under uniform snapshot exposure.
    mode = rng.choice(3, size=count, p=mixture)
    rows = np.empty(count, dtype=np.int64)
    prefixes = np.empty(count, dtype=np.int64)
    for group, (probability, low) in enumerate(zip(probabilities, (1, 1, 2))):
        active = mode == group
        if not active.any():
            continue
        rows[active] = rng.choice(len(lengths), size=int(active.sum()), p=probability)
        high = lengths[rows[active]]
        if group == 1:
            high = np.ones_like(high)
        elif group == 2:
            high = np.minimum(high, 10)
        prefixes[active] = rng.integers(low, high + 1)
    strata = np.where(prefixes == 1, 1, np.where(prefixes <= 10, 2, 0))
    return rows, prefixes, weights_by_age[strata]


def fit_and_predict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit only on completed historical trips and return predictions in seconds."""
    torch.set_num_threads(int(os.environ.get("AUTORESEARCH_NUM_THREADS", "2")))
    torch.manual_seed(8)
    rng = np.random.default_rng(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    history = Trips(train_df, device)
    lengths = history.lengths.clip(min=1)
    targets = torch.as_tensor(np.log1p(train_df["TRAVEL_TIME"].to_numpy(dtype=np.float32)), device=device)
    early_exposure = np.minimum(lengths, 10) - 1
    early_total = early_exposure.sum()
    mixture = (0.76, 0.08, 0.16) if early_total else (0.92, 0.08, 0)
    probabilities = (lengths / lengths.sum(), None, early_exposure / max(1, early_total))
    extra_exposure = np.array([0, mixture[1] * lengths.mean(), mixture[2] * lengths.sum() / max(1, early_total)])
    weights_by_age = (1 / (mixture[0] + extra_exposure)).astype(np.float32)
    model = TemporalModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01, fused=device.type == "cuda")
    batch_size = min(512 if device.type == "cuda" else 256, len(lengths))
    step_limit = 4096 if device.type == "cuda" else 900
    steps = min(step_limit, max(36, math.ceil(11 * len(lengths) / batch_size)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00025)
    snapshots = {steps * fraction // 10 - 1 for fraction in (7, 8, 9, 10)}
    averaged = [torch.zeros_like(parameter) for parameter in model.parameters()]
    for start_step in range(0, steps, 128):
        chunk_steps = min(128, steps - start_step)
        rows, prefixes, weights = draw_prefixes(
            rng, lengths, probabilities, mixture, weights_by_age, chunk_steps * batch_size,
        )
        observed = local_minute(history.timestamps[rows] + (prefixes - 1) * 15)
        blocks = [torch.as_tensor(values.reshape(chunk_steps, batch_size), device=device)
                  for values in (rows, prefixes, weights, observed)]
        for step, (batch_rows, batch_lengths, batch_weights, batch_observed) in enumerate(zip(*blocks), start_step):
            optimizer.zero_grad(set_to_none=True)
            inputs = history.inputs(batch_rows, batch_lengths, batch_observed)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                predicted = model(*inputs)
                loss = ((predicted - targets[batch_rows]).square() * batch_weights).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            if step in snapshots:
                with torch.no_grad():
                    torch._foreach_add_(averaged, list(model.parameters()), alpha=1 / len(snapshots))
    with torch.no_grad():
        for parameter, average in zip(model.parameters(), averaged):
            parameter.copy_(average)
    del history, optimizer, scheduler, averaged
    model.eval()

    @torch.inference_mode()
    def predict(frame):
        if frame.empty:
            return np.empty(0)
        trips = Trips(frame, device)
        elapsed = np.maximum(trips.lengths - 1, 0) * 15
        observed = torch.as_tensor(local_minute(trips.timestamps + elapsed), device=device)
        predictions = []
        for start in range(0, len(frame), batch_size):
            rows = torch.arange(start, min(start + batch_size, len(frame)), device=device)
            inputs = trips.inputs(rows, trips.length_tensor[rows], observed[rows])
            predictions.append(torch.expm1(model(*inputs)).cpu().numpy())
        return np.maximum(elapsed, np.concatenate(predictions))

    return predict(val_df), predict(test_df) if test_df is not None else None
