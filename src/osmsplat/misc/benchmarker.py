import json
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import time

import numpy as np
import torch


class Benchmarker:
    def __init__(self):
        self.execution_times = defaultdict(list)
        self.memory_dict = defaultdict(list)
        self.metrics = defaultdict(dict)

    @contextmanager
    def time(self, tag: str, num_calls: int = 1):
        try:
            start_time = time()
            yield
        finally:
            end_time = time()
            for _ in range(num_calls):
                self.execution_times[tag].append((end_time - start_time) / num_calls)

    @contextmanager
    def memory(self, tag: str, num_calls: int = 1):
        try:
            device = torch.device("cuda")
            base_mem = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            yield
        finally:
            torch.cuda.synchronize()
            peak_mem = torch.cuda.max_memory_allocated(device)
            extra_vram = (peak_mem - base_mem) / (10**6)
            for _ in range(num_calls):
                self.memory_dict[tag].append(extra_vram)

    def dump(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("w") as f:
            json.dump(dict(self.execution_times), f)

    def summarize(self, path: Path = None) -> None:
        for tag, times in self.execution_times.items():
            print(f"{tag}: {len(times)} calls, avg. {np.mean(times)} seconds per call")

        for tag, mem in self.memory_dict.items():
            print(f"{tag}: {len(mem)} calls, avg. {np.mean(mem)} mb memory")

        if path is not None:
            path.parent.mkdir(exist_ok=True, parents=True)
            # calculate average metrics
            if self.metrics:
                avg_metrics = self._calculate_average_metrics(self.metrics)
                with path.open("w") as f:
                    json.dump(avg_metrics, f, indent=4)
                print(f"Average metrics saved to {str(path)}")

    def _calculate_average_metrics(self, metrics_dict):
        """Calculate average metrics across all scenes."""
        if not metrics_dict:
            return {}

        # Initialize aggregator for metrics
        aggregated = defaultdict(lambda: defaultdict(list))

        # Collect all metrics by category and name
        for scene_id, scene_data in metrics_dict.items():
            for category in ["nvs", "point", "depth"]:
                if category not in scene_data or not isinstance(scene_data[category], dict):
                    continue
                if category in scene_data:
                    for metric_name, metric_value in scene_data[category].items():
                        aggregated[category][metric_name].append(metric_value)

        # Calculate averages
        averages = {}
        for category, metrics in aggregated.items():
            averages[category] = {}
            for metric_name, values in metrics.items():
                averages[category][metric_name] = float(np.mean(values))

        return averages
