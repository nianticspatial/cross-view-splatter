from dataclasses import asdict, dataclass
from typing import Optional

from tabulate import tabulate


@dataclass
class IndexEntry:
    context: tuple[int, ...]
    target: tuple[int, ...]
    overlap: Optional[str | float] = (
        None  # choose from ["small", "medium", "large"] or a float number indicates the overlap ratio
    )
    camera: str | None = None


@dataclass
class NVSMetrics:
    lpips: float | None = None
    ssim: float | None = None
    psnr: float | None = None

    def dict(self):
        return {k: v if v is not None else None for k, v in asdict(self).items()}

    def __str__(self):
        return f"lpips: {self.lpips:.3f}, ssim: {self.ssim:.3f}, psnr: {self.psnr:.3f}"


@dataclass
class PointMetrics:
    accuracy: float | None = None
    completion: float | None = None
    norm_completion: float | None = None

    def dict(self):
        return {k: v if v is not None else None for k, v in asdict(self).items()}

    def __str__(self):
        return f"acc: {self.accuracy:.3f}, comp: {self.completion:.3f}, norm_comp: {self.norm_completion:.3f}"


@dataclass
class DepthMetrics:
    abs_diff: float | None = None
    rel_diff: float | None = None
    delta_25: float | None = None
    delta_10: float | None = None

    def dict(self):
        return {k: v if v is not None else None for k, v in asdict(self).items()}

    def __str__(self):
        return f"abs_diff: {self.abs_diff:.3f}, rel_diff: {self.rel_diff:.3f}, delta_25: {self.delta_25:.3f}, delta_10: {self.delta_10:.3f}"


@dataclass
class ScenceMetrics:
    scene: str
    context: tuple[int, ...]
    target: tuple[int, ...]
    # choose from ["small", "medium", "large"] or a float number for the overlap ratio
    overlap: Optional[str | float] = None
    method: str | None = None

    nvs: NVSMetrics | None = None
    point: PointMetrics | None = None
    depth: DepthMetrics | None = None

    def dict(self):
        return {
            "method": self.method,
            "scene": self.scene,
            "context": self.context,
            "target": self.target,
            "overlap": self.overlap,
            "nvs": self.nvs.dict() if self.nvs else None,
            "point": self.point.dict() if self.point else None,
            "depth": self.depth.dict() if self.depth else None,
        }


def print_metrics(*metrics: ScenceMetrics):
    table = []
    for metric in metrics:
        row = {
            "method": metric.method,
            "scene": metric.scene,
            "context": metric.context,
            "target": metric.target,
            "overlap": metric.overlap,
        }
        if metric.nvs:
            row.update(metric.nvs.dict())
        if metric.point:
            row.update(metric.point.dict())
        if metric.depth:
            row.update(metric.depth.dict())
        table.append(row)

    print(tabulate(table, headers="keys", tablefmt="grid"))
