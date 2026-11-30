"""Fetch north-up orthographic satellite tiles for the datasets used by Cross-View Splatter.

Satellite imagery cannot be redistributed with the datasets, so every user fetches it from a
tiled-web-map provider with this script. Images are written in exactly the layout the data
loaders expect (``<provider>_<extent>m_<ppm>ppm`` folders), centred on the scene's reference
latitude/longitude, with north up.

Providers
---------
* ``esri`` (default) -- Esri World Imagery, no API key required. Subject to the Esri terms of use.
  Only ``requests``, ``numpy``, ``opencv`` and ``Pillow`` are needed (all core dependencies).
* ``azure`` -- Azure Maps imagery, requires ``AZURE_MAP_KEY`` in the environment or a ``.env`` file.
* ``google`` -- Google Maps satellite tiles. **Requires a valid Google Maps Platform license**
  (the paper's experiments used Google imagery). You must pass ``--i-accept-google-tos``.

Examples
--------
    python scripts/data/fetch_satellite.py tandt --root $OSMSPLAT_DATA_ROOT/tanks_and_temples_outdoor
    python scripts/data/fetch_satellite.py dl3dv --root $OSMSPLAT_DATA_ROOT/DL3DV-Benchmark
    python scripts/data/fetch_satellite.py vigor --root $OSMSPLAT_DATA_ROOT/VIGOR --cities Chicago
    python scripts/data/fetch_satellite.py mapfree --root $OSMSPLAT_DATA_ROOT/mapfree
    python scripts/data/fetch_satellite.py point --lat 37.3927 --lon -121.9620 --out barn.png
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import tyro
from PIL import Image

ProviderName = Literal["esri", "azure", "google"]

# Web-Mercator ground resolution at the equator for zoom level 0 (meters / pixel, 256 px tiles)
_EQUATOR_M_PER_PX_Z0 = 156543.03392804097


@dataclass(frozen=True)
class Provider:
    name: str
    dirname: str  # prefix of the output folder, must match the data loaders
    url: str
    max_zoom: int
    attribution: str
    env_key: Optional[str] = None
    requires_acceptance: bool = False

    def tile_url(self) -> str:
        if self.env_key is None:
            return self.url
        key = os.environ.get(self.env_key)
        if key is None:
            dotenv = Path(".env")
            if dotenv.exists():
                for line in dotenv.read_text().splitlines():
                    if line.strip().startswith(f"{self.env_key}="):
                        key = line.split("=", 1)[1].strip().strip('"').strip("'")
        if not key:
            raise KeyError(
                f"Provider '{self.name}' needs the {self.env_key} environment variable (or a .env file)."
            )
        return self.url.format(key=key)


PROVIDERS: Dict[str, Provider] = {
    "esri": Provider(
        name="esri",
        dirname="arcgis",
        url="https://server.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}",
        max_zoom=23,
        attribution="Esri World Imagery: Esri, Maxar, Earthstar Geographics, and the GIS User Community",
    ),
    "azure": Provider(
        name="azure",
        dirname="microsoft",
        url=(
            "https://atlas.microsoft.com/map/tile?subscription-key={key}&api-version=2024-04-01"
            "&tilesetId=microsoft.imagery&zoom={{zoom}}&x={{x}}&y={{y}}&tileSize=256"
        ),
        max_zoom=22,
        attribution="Microsoft Azure Maps imagery",
        env_key="AZURE_MAP_KEY",
    ),
    "google": Provider(
        name="google",
        dirname="google",
        url="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={zoom}",
        max_zoom=20,
        attribution="Imagery (c) Google",
        requires_acceptance=True,
    ),
}

GOOGLE_WARNING = """
!!! Google Maps imagery is subject to the Google Maps Platform Terms of Service. Downloading and
!!! storing tiles is only permitted under an appropriate license. You are responsible for
!!! compliance. Re-run with --i-accept-google-tos to confirm you hold such a license.
"""


@dataclass(frozen=True)
class TileSpec:
    """Geometry of a satellite raster: ``px`` x ``px`` pixels at ``ppm`` pixels per metre."""

    ppm: int
    px: int

    @property
    def extent_m(self) -> int:
        return self.px // self.ppm

    def folder(self, provider: Provider, legacy_extent_m: Optional[int] = None) -> str:
        # Some legacy folder names encode the pixel size rather than the metric extent
        # (e.g. ``google_1024m_2ppm`` is a 1024 px = 512 m raster). Keep those names so the
        # loaders keep working.
        extent = legacy_extent_m if legacy_extent_m is not None else self.extent_m
        return f"{provider.dirname}_{extent}m_{self.ppm}ppm"


@dataclass(frozen=True)
class FetchJob:
    lat: float
    lon: float
    out: Path
    spec: TileSpec


def zoom_for(ppm: float, lat: float, max_zoom: int) -> int:
    """Smallest zoom level whose native ground resolution is at least ``ppm`` pixels/metre."""
    target_m_per_px = 1.0 / ppm
    z = 0
    while _EQUATOR_M_PER_PX_Z0 * math.cos(math.radians(lat)) / (2**z) > target_m_per_px:
        z += 1
    return min(z, max_zoom)


def latlon_to_mercator_px(lat: np.ndarray, lon: np.ndarray, zoom: int, tile_size: int = 256):
    """Convert lat/lon (degrees) to global Web-Mercator pixel coordinates at ``zoom``."""
    n = tile_size * (2**zoom)
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    lat_rad = np.radians(np.asarray(lat))
    y = (1.0 - np.log(np.tan(lat_rad) + 1.0 / np.cos(lat_rad)) / math.pi) / 2.0 * n
    return x, y


class TileLoader:
    """Downloads XYZ tiles over HTTP(S) with an optional on-disk cache."""

    def __init__(self, provider: Provider, cache_dir: Optional[Path] = None, tile_size: int = 256):
        import requests

        self.provider = provider
        self.url = provider.tile_url()
        self.cache_dir = cache_dir
        self.tile_size = tile_size
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "cross-view-splatter/1.0 (satellite tile fetcher)"
        self._mem: Dict[Tuple[int, int, int], np.ndarray] = {}

    def tile(self, zoom: int, x: int, y: int) -> np.ndarray:
        key = (zoom, x, y)
        if key in self._mem:
            return self._mem[key]
        cache_file = None
        if self.cache_dir is not None:
            cache_file = self.cache_dir / self.provider.name / str(zoom) / str(x) / f"{y}.png"
            if cache_file.exists():
                img = np.asarray(Image.open(cache_file).convert("RGB"))
                self._mem[key] = img
                return img
        import io

        url = self.url.format(zoom=zoom, x=x, y=y)
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                r = self.session.get(url, timeout=30)
                if r.status_code == 200:
                    img = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
                    break
                last_err = RuntimeError(f"HTTP {r.status_code} for {url}")
            except Exception as e:  # network hiccup, retry
                last_err = e
            time.sleep(1.0 + attempt)
        else:
            raise RuntimeError(
                f"Failed to download tile {key} from {self.provider.name}: {last_err}"
            )
        if img.shape[:2] != (self.tile_size, self.tile_size):
            img = np.asarray(Image.fromarray(img).resize((self.tile_size, self.tile_size)))
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(cache_file)
        if len(self._mem) < 4096:
            self._mem[key] = img
        return img

    def load(self, lat: float, lon: float, spec: "TileSpec", zoom: int) -> np.ndarray:
        """Return a north-up ``spec.px`` x ``spec.px`` raster with ``spec.ppm`` pixels per metre.

        The output grid is metric and locally tangent (east/north offsets from the centre in
        metres), which is the convention the data loaders assume when they shift satellite
        images by camera ENU offsets. Web-Mercator tiles are resampled onto this grid.
        """
        import cv2

        px, ppm = spec.px, spec.ppm
        # metric offsets of output pixel centres from the raster centre (x east, y north)
        offs = (np.arange(px) + 0.5 - px / 2.0) / ppm
        east, north = np.meshgrid(offs, -offs)  # row 0 is the northern edge
        earth_r = 6378137.0
        lats = lat + np.degrees(north / earth_r)
        lons = lon + np.degrees(east / (earth_r * math.cos(math.radians(lat))))
        gx, gy = latlon_to_mercator_px(lats, lons, zoom, self.tile_size)

        x0, x1 = int(np.floor(gx.min() / self.tile_size)), int(np.floor(gx.max() / self.tile_size))
        y0, y1 = int(np.floor(gy.min() / self.tile_size)), int(np.floor(gy.max() / self.tile_size))
        n_tiles = 2**zoom
        mosaic = np.zeros(
            ((y1 - y0 + 1) * self.tile_size, (x1 - x0 + 1) * self.tile_size, 3), np.uint8
        )
        for ty in range(y0, y1 + 1):
            for tx in range(x0, x1 + 1):
                if not (0 <= ty < n_tiles):
                    continue
                t = self.tile(zoom, tx % n_tiles, ty)
                r, c = (ty - y0) * self.tile_size, (tx - x0) * self.tile_size
                mosaic[r : r + self.tile_size, c : c + self.tile_size] = t
        map_x = (gx - x0 * self.tile_size).astype(np.float32)
        map_y = (gy - y0 * self.tile_size).astype(np.float32)
        return cv2.remap(mosaic, map_x, map_y, interpolation=cv2.INTER_LINEAR)


def make_tile_loader(provider: Provider, cache_dir: Optional[Path] = None) -> TileLoader:
    return TileLoader(provider, cache_dir)


def fetch_tile(
    lat: float,
    lon: float,
    spec: TileSpec,
    provider: Provider,
    loader: Optional[TileLoader] = None,
    zoom: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Fetch a north-up raster centred at (lat, lon).

    Args:
        lat: Latitude of the raster centre (degrees).
        lon: Longitude of the raster centre (degrees).
        spec: Pixel size and resolution.
        provider: Imagery provider.
        loader: Optional pre-built loader (for tests / reuse).
        zoom: Optional fixed tile zoom level (default: finest level that reaches ``spec.ppm``).

    Returns:
        ``(image_hw3_uint8, zoom)``.
    """
    if loader is None:
        loader = make_tile_loader(provider)
    if zoom is None:
        # one level finer than strictly needed: tiles are then downsampled (anti-aliased) onto
        # the metric grid instead of being upsampled
        zoom = min(zoom_for(spec.ppm, lat, provider.max_zoom) + 1, provider.max_zoom)
    image = loader.load(lat, lon, spec, zoom)
    return np.ascontiguousarray(image[..., :3]).astype(np.uint8), zoom


def run_jobs(
    jobs: Sequence[FetchJob],
    provider: Provider,
    dry_run: bool = False,
    overwrite: bool = False,
    sleep: float = 0.0,
    cache_dir: Optional[Path] = None,
    fetch: Optional[Callable] = None,
) -> List[Path]:
    """Execute fetch jobs, skipping outputs that already exist.

    Returns:
        The list of written (or, in dry-run mode, planned) files.
    """
    written: List[Path] = []
    todo = [j for j in jobs if overwrite or not j.out.exists()]
    print(
        f"{len(jobs)} rasters requested, {len(jobs) - len(todo)} already present, {len(todo)} to fetch"
    )
    if dry_run:
        for j in todo[:20]:
            print(f"  [dry-run] ({j.lat:.6f}, {j.lon:.6f}) -> {j.out}")
        if len(todo) > 20:
            print(f"  ... {len(todo) - 20} more")
        return [j.out for j in todo]

    loader = make_tile_loader(provider, cache_dir) if fetch is None else None
    fetch = fetch or (lambda job: fetch_tile(job.lat, job.lon, job.spec, provider, loader=loader))
    for i, job in enumerate(todo):
        image, zoom = fetch(job)
        job.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).convert("RGB").save(job.out)
        job.out.with_suffix(job.out.suffix + ".json").write_text(
            json.dumps(
                {
                    "provider": provider.name,
                    "attribution": provider.attribution,
                    "lat": job.lat,
                    "lon": job.lon,
                    "pixels_per_meter": job.spec.ppm,
                    "size_px": job.spec.px,
                    "zoom": zoom,
                    "north_up": True,
                    "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
                indent=2,
            )
        )
        written.append(job.out)
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            print(f"  {i + 1}/{len(todo)} {job.out}")
        if sleep > 0:
            time.sleep(sleep)
    return written


# --------------------------------------------------------------------------------------------
# Per-dataset job builders
# --------------------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
TANDT_GEO_JSON = REPO_ROOT / "data" / "tanks_and_temples_outdoor_point_cloud_transform_enu.json"
DL3DV_GEO_JSON = REPO_ROOT / "data" / "dl3dv_point_cloud_transform_enu.json"

TANDT_SPEC = TileSpec(ppm=2, px=1024)  # folder: <provider>_1024m_2ppm (legacy naming)
DL3DV_SPEC = TileSpec(ppm=2, px=1024)  # folder: <provider>_1024m_2ppm (legacy naming)
VIGOR_SPEC = TileSpec(ppm=2, px=512)  # folder: <provider>_256m_2ppm
MAPFREE_SPEC = TileSpec(ppm=8, px=512)  # file:   <provider>_64m_8ppm.png


def load_geo_json(path: Path) -> List[Tuple[str, float, float]]:
    """Read ``(name, lat, lon)`` from the public geo-alignment JSON (Django dumpdata format)."""
    entries = json.loads(Path(path).read_text())
    out = []
    for e in entries:
        f = e["fields"] if "fields" in e else e
        out.append((str(f["name"]), float(f["latitude"]), float(f["longitude"])))
    return out


def tandt_jobs(root: Path, provider: Provider, geo_json: Path = TANDT_GEO_JSON) -> List[FetchJob]:
    folder = root / "zenith_data" / TANDT_SPEC.folder(provider, legacy_extent_m=1024)
    return [
        FetchJob(lat, lon, folder / f"{name.lower()}.png", TANDT_SPEC)
        for name, lat, lon in load_geo_json(geo_json)
    ]


def dl3dv_jobs(root: Path, provider: Provider, geo_json: Path = DL3DV_GEO_JSON) -> List[FetchJob]:
    folder_name = DL3DV_SPEC.folder(provider, legacy_extent_m=1024)
    return [
        FetchJob(
            lat,
            lon,
            root / "zenith" / folder_name / name.lower() / f"{folder_name}.png",
            DL3DV_SPEC,
        )
        for name, lat, lon in load_geo_json(geo_json)
    ]


VIGOR_SPLIT_FILES = (
    "same_area_balanced_train__corrected.txt",
    "same_area_balanced_test__corrected.txt",
    "pano_label_balanced__corrected.txt",
)


def vigor_panorama_latlon(pano_name: str) -> Tuple[float, float]:
    """VIGOR panoramas are named ``<id>,<lat>,<lon>,.jpg``."""
    lat, lon = pano_name.split(",")[-3:-1]
    return float(lat), float(lon)


def vigor_jobs(
    root: Path, provider: Provider, cities: Sequence[str], splits: Sequence[str] = VIGOR_SPLIT_FILES
) -> List[FetchJob]:
    jobs: Dict[Path, FetchJob] = {}
    for city in cities:
        folder = root / "zenith_data" / city / VIGOR_SPEC.folder(provider)
        names: List[str] = []
        for split in splits:
            split_path = root / "splits_corrected" / city / split
            if not split_path.exists():
                continue
            names += [
                line.split()[0] for line in split_path.read_text().splitlines() if line.strip()
            ]
        if not names:  # fall back to whatever panoramas are on disk
            names = sorted(p.name for p in (root / city / "panorama").glob("*.jpg"))
        for name in dict.fromkeys(names):
            lat, lon = vigor_panorama_latlon(name)
            out = folder / Path(name).with_suffix(".png").name
            jobs[out] = FetchJob(lat, lon, out, VIGOR_SPEC)
    return list(jobs.values())


def mapfree_jobs(
    root: Path, provider: Provider, specs: Sequence[TileSpec] = (MAPFREE_SPEC,)
) -> List[FetchJob]:
    jobs = []
    for meta_path in sorted((root / "geoloc").glob("*/osm/frame_metadata.json")):
        scene_dir = meta_path.parents[1]
        meta = json.loads(meta_path.read_text())
        first = meta[sorted(meta.keys())[0]]
        lat, lon = first["latlon"]
        for spec in specs:
            out = scene_dir / "satellite" / f"{spec.folder(provider)}.png"
            jobs.append(FetchJob(float(lat), float(lon), out, spec))
    return jobs


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


@dataclass
class Common:
    provider: ProviderName = "esri"
    """Imagery provider. Folder prefix: esri->arcgis, azure->microsoft, google->google."""
    dry_run: bool = False
    """Only list what would be fetched."""
    overwrite: bool = False
    """Re-fetch rasters that already exist."""
    sleep: float = 0.0
    """Seconds to wait between rasters (be nice to the tile servers)."""
    cache_dir: Optional[Path] = None
    """Optional on-disk tile cache directory."""
    i_accept_google_tos: bool = False
    """Confirm that you hold a license permitting download of Google Maps tiles."""

    def resolve_provider(self) -> Provider:
        p = PROVIDERS[self.provider]
        if p.requires_acceptance and not self.i_accept_google_tos and not self.dry_run:
            print(GOOGLE_WARNING, file=sys.stderr)
            sys.exit(2)
        return p


@dataclass
class Tandt(Common):
    """Tanks and Temples outdoor scenes (10 scenes, one 1024x1024 @ 2 px/m raster each)."""

    root: Path = (
        Path(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets")) / "tanks_and_temples_outdoor"
    )
    geo_json: Path = TANDT_GEO_JSON

    def jobs(self, provider: Provider) -> List[FetchJob]:
        return tandt_jobs(self.root, provider, self.geo_json)


@dataclass
class Dl3dv(Common):
    """DL3DV-Benchmark outdoor scenes (40 scenes, one 1024x1024 @ 2 px/m raster each)."""

    root: Path = Path(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets")) / "DL3DV-Benchmark"
    geo_json: Path = DL3DV_GEO_JSON

    def jobs(self, provider: Provider) -> List[FetchJob]:
        return dl3dv_jobs(self.root, provider, self.geo_json)


@dataclass
class Vigor(Common):
    """VIGOR panoramas (one 512x512 @ 2 px/m raster per panorama, ~25k per city)."""

    root: Path = Path(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets")) / "VIGOR"
    cities: Tuple[str, ...] = ("Chicago", "NewYork", "SanFrancisco", "Seattle")

    def jobs(self, provider: Provider) -> List[FetchJob]:
        return vigor_jobs(self.root, provider, self.cities)


@dataclass
class Mapfree(Common):
    """MapFree scenes with geo-localisation metadata (one 512x512 @ 8 px/m raster per scene)."""

    root: Path = Path(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets")) / "mapfree"

    def jobs(self, provider: Provider) -> List[FetchJob]:
        return mapfree_jobs(self.root, provider)


@dataclass
class Point(Common):
    """Fetch a single raster centred at a latitude/longitude."""

    lat: float = 37.392664142633386
    lon: float = -121.96199094611531
    out: Path = Path("satellite.png")
    ppm: int = 2
    px: int = 1024

    def jobs(self, provider: Provider) -> List[FetchJob]:
        return [FetchJob(self.lat, self.lon, self.out, TileSpec(self.ppm, self.px))]


def main(cmd) -> None:
    provider = cmd.resolve_provider()
    jobs = cmd.jobs(provider)
    print(f"Provider: {provider.name} ({provider.attribution})")
    run_jobs(
        jobs,
        provider,
        dry_run=cmd.dry_run,
        overwrite=cmd.overwrite,
        sleep=cmd.sleep,
        cache_dir=cmd.cache_dir,
    )


if __name__ == "__main__":
    main(tyro.cli(tyro.conf.OmitSubcommandPrefixes[Union[Tandt, Dl3dv, Vigor, Mapfree, Point]]))
