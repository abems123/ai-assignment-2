"""Build demand-model inputs from released incidents."""

from bisect import bisect_right
from collections.abc import Iterable
from math import isfinite

import torch

DISTRICT_COUNT = 6
DAY_SECONDS = 12 * 60 * 60
INPUT_SIZE = 20


class DataPreprocessor:
    def __init__(self, city_graph: dict, history_size: int = INPUT_SIZE // 2):
        # Match the incident generator's three-column grid of 5,000-unit districts.
        self.district_by_location = {
            node["id"]: int(node["x"] // 5000 + 3 * (node["y"] // 5000))
            for node in city_graph["nodes"]
        }
        self.history_size = history_size
        self.input_size = history_size * 2


    def build_input(self, incidents: Iterable[dict], now: float) -> torch.Tensor | None:
        """Return the latest district/time pairs as a flat float32 tensor.

        Use timestamps in seconds and order the pairs from oldest to newest.
        Return None until there are enough released incidents to fill the history.
        """
        if not isfinite(now) or now < 0:
            raise ValueError("The prediction time must be finite and nonnegative.")

        released = []
        for incident in incidents:
            timestamp = float(incident["timestamp"])
            if timestamp <= now:
                released.append((timestamp, incident["location"]))

        if len(released) < self.history_size:
            return None

        released.sort(key=lambda entry: entry[0])
        features = []
        for timestamp, location in released[-self.history_size:]:
            features.extend((self.district_by_location[location], timestamp))
        return torch.tensor(features, dtype=torch.float32)

    def build_training_data(self, incidents: Iterable[dict],
                            prediction_window: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Make one input and future district-count target per eligible release time."""
        if not isfinite(prediction_window) or not 0 < prediction_window <= DAY_SECONDS:
            raise ValueError("The prediction window must be positive and fit within one day.")

        ordered = sorted(incidents, key=lambda incident: float(incident["timestamp"]))
        timestamps = [float(incident["timestamp"]) for incident in ordered]
        if any(not isfinite(time) or not 0 <= time <= DAY_SECONDS for time in timestamps):
            raise ValueError("Incident timestamps must fall within the 12-hour day.")

        inputs = []
        targets = []
        for history_end in range(self.history_size, len(ordered) + 1):
            now = timestamps[history_end - 1]
            window_end = now + prediction_window
            if window_end > DAY_SECONDS:
                break
            if history_end < len(ordered) and timestamps[history_end] == now:
                continue  # Collect all incidents released at the same time first.

            history = ordered[history_end - self.history_size:history_end]
            features = self.build_input(history, now)
            assert features is not None
            inputs.append(features)

            future_end = bisect_right(timestamps, window_end, lo=history_end)
            counts = [0] * DISTRICT_COUNT
            for incident in ordered[history_end:future_end]:
                counts[self.district_by_location[incident["location"]]] += 1
            targets.append(counts)

        if not inputs:
            return (torch.empty((0, self.input_size), dtype=torch.float32),
                    torch.empty((0, DISTRICT_COUNT), dtype=torch.float32))
        return torch.stack(inputs), torch.tensor(targets, dtype=torch.float32)

    def build_dataset(self, incident_days: Iterable[Iterable[dict]],
                      prediction_window: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Build examples per day, then combine the resulting tensors."""
        days = [self.build_training_data(incidents, prediction_window) for incidents in incident_days]
        if not days:
            raise ValueError("Provide at least one scenario day.")
        inputs, targets = zip(*days)
        return torch.cat(inputs), torch.cat(targets)
