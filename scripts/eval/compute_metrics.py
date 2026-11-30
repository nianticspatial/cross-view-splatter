#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

import torch
from einops import reduce
from jaxtyping import Float
from PIL import Image
from torch import Tensor
from torchvision.transforms.functional import to_tensor

from osmsplat.evaluation.metrics import compute_lpips, compute_ssim, masked_ssim


@torch.no_grad()
def compute_psnr(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
    mask: Float[Tensor, "batch height width"] = None,
) -> Float[Tensor, " batch"]:
    ground_truth = ground_truth.clip(min=0, max=1)
    predicted = predicted.clip(min=0, max=1)

    # if mask is not None:
    #     mask = mask.unsqueeze(1)
    #     ground_truth = ground_truth * mask
    #     predicted = predicted * mask

    if mask is None:
        mse = reduce((ground_truth - predicted) ** 2, "b c h w -> b", "mean")
    else:
        mse = ((ground_truth - predicted) ** 2).flatten(1).sum(dim=1) / mask.flatten(1).sum(dim=1)
    return -10 * mse.log10()


MetricDict = Dict[str, float]
CATEGORY_ORDER: Sequence[str] = ("context", "novel", "all")
METRIC_ORDER: Sequence[str] = ("psnr", "ssim", "lpips")
METRIC_FORMATS: Mapping[str, str] = {
    "psnr": "{:.2f}",
    "lpips": "{:.4f}",
    "ssim": "{:.4f}",
}
METRIC_DIRECTIONS: Mapping[str, int] = {
    "psnr": 1,  # higher is better
    "ssim": 1,
    "lpips": -1,  # lower is better
}
METRIC_ARROWS: Mapping[str, str] = {
    "psnr": r"$\uparrow$",
    "ssim": r"$\uparrow$",
    "lpips": r"$\downarrow$",
}
_DATASET_DEFAULT_KEY = "default"
FRAME_INDEX_OFFSETS: Mapping[str, Mapping[str, int]] = {}


@dataclass(frozen=True)
class FrameSample:
    category: str  # "context" or "novel"
    predicted_path: Path
    ground_truth_path: Path
    frame_id: str
    frame_index: Optional[int]
    mask_path: Optional[Path] = None


@dataclass(frozen=True)
class FrameMetrics:
    sample: FrameSample
    metrics: MetricDict


@dataclass
class SceneResult:
    summaries: Dict[str, MetricDict]
    per_category_frames: Dict[str, List[FrameMetrics]]


class MethodAdapter:
    name: str
    root: Path

    def __init__(self, name: str, root: Path) -> None:
        self.name = name
        self.root = root

    def iter_scene_dirs(self) -> Iterator[Path]:
        if not self.root.exists():
            raise FileNotFoundError(f"Missing method root for {self.name}: {self.root}")
        for scene_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            yield scene_dir

    def collect_scene_samples(self, scene_dir: Path) -> List[FrameSample]:
        raise NotImplementedError


class OsmSplatAdapter(MethodAdapter):
    COLOR_RELATIVE = Path("combined/color")

    def collect_scene_samples(self, scene_dir: Path) -> List[FrameSample]:
        color_dir = scene_dir / self.COLOR_RELATIVE
        if not color_dir.exists():
            return []

        samples: List[FrameSample] = []
        samples.extend(self._collect_with_prefix(color_dir, prefix="context_", category="context"))
        samples.extend(self._collect_with_prefix(color_dir, prefix="nvs_", category="novel"))
        return samples

    def _collect_with_prefix(
        self, directory: Path, prefix: str, category: str
    ) -> List[FrameSample]:
        results: List[FrameSample] = []
        for predicted_path in sorted(directory.glob(f"{prefix}*")):
            if predicted_path.is_dir():
                continue
            if predicted_path.stem.endswith("_gt"):
                continue
            if predicted_path.suffix.lower() not in {".jpg", ".png"}:
                continue

            ground_truth_path = predicted_path.with_name(
                f"{predicted_path.stem}_gt{predicted_path.suffix}"
            )
            if not ground_truth_path.exists():
                continue

            frame_id = predicted_path.stem[len(prefix) :]
            frame_index = _parse_frame_index(frame_id)
            results.append(
                FrameSample(
                    category=category,
                    predicted_path=predicted_path,
                    ground_truth_path=ground_truth_path,
                    frame_id=frame_id,
                    frame_index=frame_index,
                )
            )
        return results


class OsmSplatAdapterGround(MethodAdapter):
    COLOR_RELATIVE = Path("ground/color")

    def collect_scene_samples(self, scene_dir: Path) -> List[FrameSample]:
        color_dir = scene_dir / self.COLOR_RELATIVE
        if not color_dir.exists():
            return []

        samples: List[FrameSample] = []
        samples.extend(self._collect_with_prefix(color_dir, prefix="context_", category="context"))
        samples.extend(self._collect_with_prefix(color_dir, prefix="nvs_", category="novel"))
        return samples

    def _collect_with_prefix(
        self, directory: Path, prefix: str, category: str
    ) -> List[FrameSample]:
        results: List[FrameSample] = []
        for predicted_path in sorted(directory.glob(f"{prefix}*")):
            if predicted_path.is_dir():
                continue
            if predicted_path.stem.endswith("_gt"):
                continue
            if predicted_path.suffix.lower() not in {".jpg", ".png"}:
                continue

            ground_truth_path = predicted_path.with_name(
                f"{predicted_path.stem}_gt{predicted_path.suffix}"
            )
            if not ground_truth_path.exists():
                continue

            frame_id = predicted_path.stem[len(prefix) :]
            frame_index = _parse_frame_index(frame_id)
            results.append(
                FrameSample(
                    category=category,
                    predicted_path=predicted_path,
                    ground_truth_path=ground_truth_path,
                    frame_id=frame_id,
                    frame_index=frame_index,
                )
            )
        return results


class OsmSplatAdapterTerrain(MethodAdapter):
    COLOR_RELATIVE = Path("terrain/color")

    def collect_scene_samples(self, scene_dir: Path) -> List[FrameSample]:
        color_dir = scene_dir / self.COLOR_RELATIVE
        if not color_dir.exists():
            return []

        samples: List[FrameSample] = []
        samples.extend(self._collect_with_prefix(color_dir, prefix="context_", category="context"))
        samples.extend(self._collect_with_prefix(color_dir, prefix="nvs_", category="novel"))
        return samples

    def _collect_with_prefix(
        self, directory: Path, prefix: str, category: str
    ) -> List[FrameSample]:
        sky_box_dir = directory.parent / "sky_mask"
        results: List[FrameSample] = []
        for predicted_path in sorted(directory.glob(f"{prefix}*")):
            if predicted_path.is_dir():
                continue
            if predicted_path.stem.endswith("_gt"):
                continue
            if predicted_path.suffix.lower() not in {".jpg", ".png"}:
                continue

            ground_truth_path = predicted_path.with_name(
                f"{predicted_path.stem}_gt{predicted_path.suffix}"
            )
            if not ground_truth_path.exists():
                continue

            sky_box_path = sky_box_dir / f"{predicted_path.stem.replace('nvs_', 'target_')}.jpg"
            frame_id = predicted_path.stem[len(prefix) :]
            frame_index = _parse_frame_index(frame_id)
            results.append(
                FrameSample(
                    category=category,
                    predicted_path=predicted_path,
                    ground_truth_path=ground_truth_path,
                    frame_id=frame_id,
                    frame_index=frame_index,
                    mask_path=sky_box_path,
                )
            )
        return results


def _parse_frame_index(text: str) -> Optional[int]:
    digits = ""
    for ch in text:
        if ch.isdigit():
            digits += ch
    if not digits:
        return None
    return int(digits)


def _get_frame_index_offset(method_name: str, dataset: Optional[str]) -> int:
    method_offsets = FRAME_INDEX_OFFSETS.get(method_name)
    if not method_offsets:
        return 0

    if dataset and dataset in method_offsets:
        return method_offsets[dataset]

    if _DATASET_DEFAULT_KEY in method_offsets:
        return method_offsets[_DATASET_DEFAULT_KEY]

    return 0


def _build_osmsplat_gt_index(gt_root: Path) -> Dict[str, Dict[str, Dict[int, Path]]]:
    """
    Build an index of OsmSplat ground-truth images:
      { scene_name: { 'context': {frame_index: path}, 'novel': {frame_index: path} } }
    """
    if not gt_root.exists():
        raise FileNotFoundError(f"OsmSplat GT root not found: {gt_root}")
    index: Dict[str, Dict[str, Dict[int, Path]]] = {}
    for scene_dir in sorted(p for p in gt_root.iterdir() if p.is_dir()):
        color_dir = scene_dir / OsmSplatAdapter.COLOR_RELATIVE
        if not color_dir.exists():
            raise FileNotFoundError(
                f"Missing OsmSplat color dir for scene '{scene_dir.name}': {color_dir}"
            )
        scene_map: Dict[str, Dict[int, Path]] = {"context": {}, "novel": {}}
        for category, prefix in (("context", "context_"), ("novel", "nvs_")):
            for gt_path in sorted(color_dir.glob(f"{prefix}*gt.jpg")):
                if gt_path.is_dir():
                    continue
                # Corresponding GT lives next to prediction as <stem>_gt.jpg (GTs are always jpg)
                if not gt_path.exists():
                    raise FileNotFoundError(f"Missing OsmSplat GT: {gt_path}")
                frame_id = gt_path.stem[len(prefix) :]
                frame_index = _parse_frame_index(frame_id)
                if frame_index is None:
                    raise ValueError(
                        f"Unable to parse frame index from OsmSplat pred/gt: {gt_path}"
                    )
                if frame_index in scene_map[category]:
                    raise ValueError(
                        f"Duplicate frame index in OsmSplat GT for scene '{scene_dir.name}', {category}, {frame_index}"
                    )
                scene_map[category][frame_index] = gt_path
        index[scene_dir.name] = scene_map
    return index


def _load_image_tensor(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as img:
        img = img.convert("RGB")
        tensor = to_tensor(img).unsqueeze(0).to(device)
    return tensor


def _compute_frame_metrics(frame: FrameSample, device: torch.device) -> MetricDict:
    gt_tensor = _load_image_tensor(frame.ground_truth_path, device=device)
    pred_tensor = _load_image_tensor(frame.predicted_path, device=device)

    if pred_tensor.shape[-2:] != gt_tensor.shape[-2:]:
        pred_tensor = torch.nn.functional.interpolate(
            pred_tensor, size=gt_tensor.shape[-2:], mode="bilinear", align_corners=False
        )

    if frame.mask_path is not None:
        mask_tensor = _load_image_tensor(frame.mask_path, device=device)
        ssim = masked_ssim(gt_tensor, pred_tensor, mask_tensor[:, 0:1])[0].item()
    else:
        mask_tensor = None
        ssim = compute_ssim(gt_tensor, pred_tensor, mask=None).item()

    psnr = compute_psnr(gt_tensor, pred_tensor, mask=mask_tensor).item()
    lpips = compute_lpips(
        gt_tensor, pred_tensor, mask=mask_tensor[:, 0] if mask_tensor is not None else None
    ).item()

    return {"psnr": psnr, "ssim": ssim, "lpips": lpips}


def _average_metrics(entries: Sequence[MetricDict]) -> Optional[MetricDict]:
    if not entries:
        return None

    totals: MutableMapping[str, float] = {metric: 0.0 for metric in METRIC_ORDER}
    for entry in entries:
        for metric in METRIC_ORDER:
            totals[metric] += entry[metric]

    count = float(len(entries))
    return {metric: totals[metric] / count for metric in METRIC_ORDER}


def _summarize_scene(samples: Sequence[FrameSample], device: torch.device) -> SceneResult:
    metric_lists: MutableMapping[str, List[MetricDict]] = defaultdict(list)
    frame_metric_lists: MutableMapping[str, List[FrameMetrics]] = defaultdict(list)

    for frame in samples:
        metrics = _compute_frame_metrics(frame, device=device)
        metric_lists[frame.category].append(metrics)
        frame_metric_lists[frame.category].append(FrameMetrics(sample=frame, metrics=metrics))

    summary: Dict[str, MetricDict] = {}
    for category in ("context", "novel"):
        averaged = _average_metrics(metric_lists.get(category, []))
        if averaged is not None:
            summary[category] = averaged

    # Compute 'all' as the simple mean of category-level scene averages to
    # give equal weight to each bucket within a scene regardless of frame counts.
    context_avg = summary.get("context")
    novel_avg = summary.get("novel")
    if context_avg is not None and novel_avg is not None:
        summary["all"] = {
            metric: (context_avg[metric] + novel_avg[metric]) / 2.0 for metric in METRIC_ORDER
        }
    elif context_avg is not None:
        summary["all"] = dict(context_avg)
    elif novel_avg is not None:
        summary["all"] = dict(novel_avg)

    return SceneResult(
        summaries=summary,
        per_category_frames=dict(frame_metric_lists),
    )


def _aggregate_across_scenes(scene_results: Mapping[str, SceneResult]) -> Dict[str, MetricDict]:
    grouped: MutableMapping[str, List[MetricDict]] = defaultdict(list)
    for result in scene_results.values():
        for category, metrics in result.summaries.items():
            grouped[category].append(metrics)

    aggregated: Dict[str, MetricDict] = {}
    context_agg = _average_metrics(grouped.get("context", []))
    novel_agg = _average_metrics(grouped.get("novel", []))
    if context_agg is not None:
        aggregated["context"] = context_agg
    if novel_agg is not None:
        aggregated["novel"] = novel_agg
    # Compute aggregated 'all' from aggregated context and novel to preserve equal
    # weighting of buckets across scenes.
    if context_agg is not None and novel_agg is not None:
        aggregated["all"] = {
            metric: (context_agg[metric] + novel_agg[metric]) / 2.0 for metric in METRIC_ORDER
        }
    elif context_agg is not None:
        aggregated["all"] = dict(context_agg)
    elif novel_agg is not None:
        aggregated["all"] = dict(novel_agg)
    return aggregated


def _maybe_replace_with_osmsplat_gt(
    method_name: str,
    scene_name: str,
    samples: List[FrameSample],
    osmsplat_gt_index: Optional[Dict[str, Dict[str, Dict[int, Path]]]],
    dataset: Optional[str] = None,
) -> List[FrameSample]:
    if not osmsplat_gt_index:
        return samples
    if scene_name not in osmsplat_gt_index:
        raise KeyError(f"Scene '{scene_name}' {method_name} not found in OsmSplat GT index")
    gt_scene = osmsplat_gt_index[scene_name]
    index_offset = _get_frame_index_offset(method_name, dataset)
    replaced: List[FrameSample] = []
    for s in samples:
        if s.frame_index is None:
            raise ValueError(f"Missing frame index for sample: {s.predicted_path}")
        if s.category not in gt_scene:
            raise KeyError(
                f"Category '{s.category}' missing for scene '{scene_name}' in OsmSplat GT index"
            )
        gt_map = gt_scene[s.category]
        adjusted_index = s.frame_index + index_offset
        if adjusted_index < 0:
            raise ValueError(
                f"Adjusted frame index negative for scene='{scene_name}', category='{s.category}', "
                f"original index={s.frame_index}, offset={index_offset}"
            )
        if adjusted_index not in gt_map:
            raise FileNotFoundError(
                f"Missing OsmSplat GT for scene='{scene_name}', category='{s.category}', index={adjusted_index}, {method_name}"
            )
        gt_path = gt_map[adjusted_index]
        new_frame_id = s.frame_id
        if index_offset != 0 and s.frame_id.isdigit():
            new_frame_id = str(adjusted_index).zfill(len(s.frame_id))
        replaced.append(
            FrameSample(
                category=s.category,
                predicted_path=s.predicted_path,
                ground_truth_path=gt_path,
                frame_id=new_frame_id,
                frame_index=adjusted_index,
            )
        )
    return replaced


def _format_metric_row(metrics: MetricDict) -> str:
    parts = []
    for metric in METRIC_ORDER:
        value = metrics.get(metric)
        if value is None:
            continue
        formatter = METRIC_FORMATS.get(metric, "{:.4f}")
        parts.append(f"{metric.upper()}={formatter.format(value)}")
    return "  ".join(parts)


def _print_results(
    method_name: str,
    scene_results: Dict[str, SceneResult],
    aggregated: Optional[Dict[str, MetricDict]] = None,
) -> None:
    print(f"\nMethod: {method_name}")
    if not scene_results:
        print("  No valid scenes found.")
        return

    # for scene_name in sorted(scene_results):
    #     print(f"  Scene {scene_name}:")
    #     summary = scene_results[scene_name].summaries
    #     for category in CATEGORY_ORDER:
    #         if category not in summary:
    #             continue
    #         label = category.capitalize()
    #         metrics = _format_metric_row(summary[category])
    #         print(f"    {label:<8} {metrics}")

    aggregated_results = (
        aggregated if aggregated is not None else _aggregate_across_scenes(scene_results)
    )
    print("  Average:")
    for category in CATEGORY_ORDER:
        if category not in aggregated_results:
            continue
        label = category.capitalize()
        metrics = _format_metric_row(aggregated_results[category])
        print(f"    {label:<8} {metrics}")


def _metric_is_close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _highlight_methods(
    metric_values: Mapping[str, float], metric: str
) -> Tuple[Set[str], Set[str]]:
    if not metric_values:
        return set(), set()

    direction = METRIC_DIRECTIONS.get(metric, 1)
    unique_values = sorted(set(metric_values.values()), reverse=direction > 0)
    if not unique_values:
        return set(), set()

    best_value = unique_values[0]
    best_methods = {
        method for method, value in metric_values.items() if _metric_is_close(value, best_value)
    }

    second_methods: Set[str] = set()
    for candidate in unique_values[1:]:
        if not _metric_is_close(candidate, best_value):
            second_methods = {
                method
                for method, value in metric_values.items()
                if _metric_is_close(value, candidate)
            }
            break

    return best_methods, second_methods


def _format_metric_for_latex(value: float, metric: str, best: bool, second: bool) -> str:
    formatter = METRIC_FORMATS.get(metric, "{:.4f}")
    text = formatter.format(value)
    if best:
        return rf"\textbf{{{text}}}"
    if second:
        return rf"\textit{{{text}}}"
    return text


def _print_latex_tables(method_aggregates: Mapping[str, Dict[str, MetricDict]]) -> None:
    if not method_aggregates:
        return

    method_order = list(method_aggregates.keys())
    print("\nLaTeX-friendly tables:")
    for category in CATEGORY_ORDER:
        entries: List[Tuple[str, MetricDict]] = []
        for method in method_order:
            metrics = method_aggregates.get(method, {}).get(category)
            if metrics:
                entries.append((method, metrics))
        if not entries:
            continue

        col_spec = "l" + "c" * len(METRIC_ORDER)
        print(f"\n% {category.capitalize()} metrics")
        print(rf"\begin{{tabular}}{{{col_spec}}}")
        print(r"\toprule")
        header_cells = ["Method"]
        for metric in METRIC_ORDER:
            arrow = METRIC_ARROWS.get(metric, "")
            header_cells.append(f"{metric.upper()}{arrow}")
        print(" & ".join(header_cells) + r" \\")
        print(r"\midrule")

        highlight_map: Dict[str, Tuple[Set[str], Set[str]]] = {}
        for metric in METRIC_ORDER:
            metric_values = {
                method: metrics.get(metric)
                for method, metrics in entries
                if metric in metrics and metrics.get(metric) is not None
            }
            highlight_map[metric] = _highlight_methods(metric_values, metric)

        for method, metrics in entries:
            row_cells = [method]
            for metric in METRIC_ORDER:
                value = metrics.get(metric)
                if value is None:
                    row_cells.append("--")
                    continue
                best_methods, second_methods = highlight_map.get(metric, (set(), set()))
                is_best = method in best_methods
                is_second = (not is_best) and method in second_methods
                row_cells.append(_format_metric_for_latex(value, metric, is_best, is_second))
            print(" & ".join(row_cells) + r" \\")
        print(r"\bottomrule")
        print(r"\end{tabular}")


ADAPTER_CLASSES = {
    "osmsplat": OsmSplatAdapter,  # "combined" renders (ground + terrain Gaussians)
    "osmsplat_ground": OsmSplatAdapterGround,
    "osmsplat_terrain": OsmSplatAdapterTerrain,
}


def _build_default_adapters() -> Dict[str, MethodAdapter]:
    """Adapters without a root; roots must be supplied with --method-root."""
    return {name: cls(name, None) for name, cls in ADAPTER_CLASSES.items()}


def _parse_method_root_overrides(values: Optional[Sequence[str]]) -> Dict[str, Path]:
    overrides: Dict[str, Path] = {}
    if not values:
        return overrides
    for item in values:
        if "=" not in item:
            raise ValueError(
                f"Invalid --method-root override '{item}'. Expected format method=/abs/path"
            )
        method, path_str = item.split("=", 1)
        overrides[method.strip()] = Path(path_str.strip())
    return overrides


def _create_adapters(
    selected_methods: Optional[Sequence[str]], overrides: Dict[str, Path]
) -> Dict[str, MethodAdapter]:
    adapters = _build_default_adapters()
    if selected_methods:
        missing = [name for name in selected_methods if name not in adapters]
        if missing:
            raise ValueError(f"Unknown methods requested: {', '.join(missing)}")
        adapters = {name: adapters[name] for name in selected_methods}

    for method_name, root in overrides.items():
        if method_name not in adapters:
            raise ValueError(f"Cannot override root for unknown method '{method_name}'")
        adapter = adapters[method_name]
        adapter.root = root
    adapters = {k: v for k, v in adapters.items() if v.root is not None}
    if not adapters:
        raise ValueError(
            "No method roots given. Pass e.g. --method-root osmsplat=outputs/test/tandt_benchmark_2view"
        )
    return adapters


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute PSNR/SSIM/LPIPS from the renders saved by `python -m osmsplat.eval` "
            "(<output_path>/<scene>/{combined,ground,terrain}/color/*.jpg) and print LaTeX tables. "
            "These are the numbers reported in the paper."
        )
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        help="Subset of method names to evaluate (default: all with a --method-root).",
    )
    parser.add_argument(
        "--method-root",
        action="append",
        help="Root directory of a method's eval outputs, format: method=/path (repeatable). Methods: "
        + ", ".join(ADAPTER_CLASSES),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device to use (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--gt-root",
        type=str,
        default=None,
        help="Root directory of OsmSplat ground-truth scenes. When set, replaces each method's GT with OsmSplat GT.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dl3dv",
        help="Dataset identifier for method-specific conventions (e.g. dl3dv, tandt).",
    )
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    overrides = _parse_method_root_overrides(args.method_root)
    adapters = _create_adapters(args.methods, overrides)

    dataset_key = args.dataset.lower() if args.dataset else None

    osmsplat_gt_index = None
    if args.gt_root:
        osmsplat_root = Path(args.gt_root).expanduser()
        osmsplat_gt_index = _build_osmsplat_gt_index(osmsplat_root)

    print(f"Using device: {device}")
    method_aggregated_results: Dict[str, Dict[str, MetricDict]] = {}
    for name, adapter in adapters.items():
        # Collect samples and optionally swap in the ground truth saved by osmsplat.eval
        scene_results: Dict[str, SceneResult] = {}
        for scene_dir in adapter.iter_scene_dirs():
            samples = adapter.collect_scene_samples(scene_dir)
            samples = _maybe_replace_with_osmsplat_gt(
                name, scene_dir.name, samples, osmsplat_gt_index, dataset_key
            )
            if not samples:
                continue
            scene_result = _summarize_scene(samples, device=device)
            if scene_result.summaries:
                scene_results[scene_dir.name] = scene_result
        aggregated = _aggregate_across_scenes(scene_results)
        method_aggregated_results[name] = aggregated
        _print_results(name, scene_results, aggregated)

    _print_latex_tables(method_aggregated_results)


if __name__ == "__main__":
    main()
