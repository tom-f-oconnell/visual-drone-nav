"""FastAPI backend for the flight planner.

Run with:  uvicorn planner.app:app --reload   (from the ground/ directory)

Environment variables:
  NAIPNAV_DATA     data directory (default ./data): cache, missions, bundles
  NAIPNAV_GSD      NAIP cache resolution in metres (default 0.6)
  NAIPNAV_SOURCE   "pc" (Planetary Computer, default) or a path to local NAIP GeoTIFFs
  NAIPNAV_S2_SOURCE  the same for Sentinel-2
  NAIPNAV_YEARS    optional comma separated NAIP years to allow, e.g. "2021,2022"
  NAIPNAV_FETCH_THREADS  cells downloaded in parallel (default 6)
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
import rasterio
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from shapely.geometry import mapping

from .mission import Mission, build_bundle
from .imagery import Cell, CellCache, Library, LocalSentinel2Source, LocalSource, Sentinel2Source, StacSource, cells_for_bbox
from .simruns import ACTIVE_STATES, CLOUD_BASE_M, SimRequest, SimRuns, TooManyRuns, simulator_available

DATA = Path(os.environ.get("NAIPNAV_DATA", "data")).resolve()
GSD = float(os.environ.get("NAIPNAV_GSD", "0.6"))
SOURCE = os.environ.get("NAIPNAV_SOURCE", "pc")
S2_SOURCE = os.environ.get("NAIPNAV_S2_SOURCE", "pc")
S2_GSD = 10.0
YEARS = [int(y) for y in os.environ.get("NAIPNAV_YEARS", "").split(",") if y.strip()]
FETCH_THREADS = int(os.environ.get("NAIPNAV_FETCH_THREADS", "6"))

log = logging.getLogger(__name__)
Imagery = Literal["naip", "sentinel2"]
Date = Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")]
STATIC = Path(__file__).parent / "static"
MISSIONS = DATA / "missions"
BUNDLES = DATA / "bundles"
for d in (MISSIONS, BUNDLES):
    d.mkdir(parents=True, exist_ok=True)


def _source(years: list[int] | None = None):
    return StacSource(years=years) if SOURCE == "pc" else LocalSource(SOURCE, years=years)


library = Library(DATA, _source, Sentinel2Source() if S2_SOURCE == "pc" else LocalSentinel2Source(S2_SOURCE), YEARS or None, GSD, S2_GSD)
cache = library.default_naip
source = cache.source
sim_runs = SimRuns(DATA / "sim", library, FETCH_THREADS)


def _viewed_cache(imagery: str, date: str | None = None) -> CellCache:
    return library.clear(date) if imagery == "sentinel2" else cache


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    yield
    sim_runs.stop_all()


# Without this, browsers may go on using an old copy for days, even when the page is reloaded.
REVALIDATE = {"Cache-Control": "no-cache"}


class PageFiles(StaticFiles):
    """Static files that the browser checks for a newer version each time it uses them."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(REVALIDATE)
        return response


app = FastAPI(title="NAIP flight planner", lifespan=_lifespan)
app.mount("/static", PageFiles(directory=STATIC), name="static")

_pool = ThreadPoolExecutor(max_workers=4)
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers=REVALIDATE)


@app.get("/api/config")
def config():
    return {"gsd": GSD, "source": source.name, "s2_gsd": S2_GSD, "s2_source": library.sentinel2.name,
            "data_dir": str(DATA), "simulator": simulator_available(), "cloud_base_m": CLOUD_BASE_M}


# Missions -----------------------------------------------------------------
@app.get("/api/missions")
def list_missions():
    return sorted(p.stem for p in MISSIONS.glob("*.json"))


@app.get("/api/missions/{name}")
def get_mission(name: str) -> Mission:
    p = MISSIONS / f"{Mission(name=name).name}.json"
    if not p.exists():
        raise HTTPException(404, "no such mission")
    return Mission.model_validate_json(p.read_text())


@app.put("/api/missions/{name}")
def save_mission(name: str, mission: Mission):
    mission.name = Mission(name=name).name
    (MISSIONS / f"{mission.name}.json").write_text(mission.model_dump_json(indent=2))
    return {"saved": mission.name}


@app.delete("/api/missions/{name}")
def delete_mission(name: str):
    (MISSIONS / f"{Mission(name=name).name}.json").unlink(missing_ok=True)
    return {"deleted": name}


@app.post("/api/plan/check")
def check_plan(mission: Mission):
    """Stats, warnings and the corridor polygon for the current plan."""
    if not mission.waypoints:
        return {"warnings": ["Click the map to add waypoints."], "cells": 0, "cached": 0}
    _, poly_ll = mission.corridor()
    cells = mission.required_cells()
    plan_cache = sim_runs.plan_cache(mission)
    cached = sum(plan_cache.has(c) for c in cells)
    return {
        "length_m": round(mission.length_m(), 1),
        "est_time_s": round(mission.length_m() / mission.speed),
        "footprint_m": round(mission.footprint_m(), 1),
        "cells": len(cells),
        "cell_keys": [c.key for c in cells],
        "cached": cached,
        "est_download_mb": max(round((len(cells) - cached) * 1.1 * 0.85e6 / plan_cache.gsd**2 * 3 / 1e6 * 0.5, 1), 0.1),
        "corridor": mapping(poly_ll),
        "warnings": mission.warnings(plan_cache.gsd),
    }


def _cached_years(cells: list[Cell]) -> set[int]:
    return {s["year"] for c in cells for s in (cache.meta(c) or {"scenes": []})["scenes"] if s["year"]}


def _naip_label(years) -> str:
    return "NAIP " + (", ".join(str(y) for y in sorted(years, reverse=True)) or "year unknown")


def _s2_label(mission: Mission, cells: list[Cell]) -> str:
    """Sentinel-2 is a mosaic of several passes, so say which months it spans."""
    s2 = library.clear(mission.imagery_date)
    dates = sorted(s["date"] for c in cells for s in (s2.meta(c) or {"scenes": []})["scenes"] if s.get("date"))
    if not dates:
        return f"Clear Sentinel-2 as of {mission.imagery_date}" if mission.imagery_date else "Newest clear Sentinel-2"
    months = sorted({time.strftime("%b %Y", time.strptime(d[:7], "%Y-%m")) for d in (dates[0], dates[-1])},
                    key=lambda m: time.strptime(m, "%b %Y"))
    return "Sentinel-2 " + " to ".join(months)


@app.post("/api/plan/imagery")
def plan_imagery(mission: Mission):
    """Short label for what the plan's imagery is, or would be, from, and whether NAIP covers the route.

    Only asks the imagery source if some NAIP cells are not cached. Cells are
    filled newest first, so its answer for those is the newest year near the route.
    naip_here is None if that could not be found out.
    """
    default = _naip_label(YEARS) if YEARS else "Newest NAIP available"
    if not mission.waypoints:
        return {"label": default if mission.imagery == "naip" else "Newest clear Sentinel-2", "naip_here": None}
    cells = mission.required_cells()
    cached = _cached_years(cells)
    years = None
    if all(cache.has(c) for c in cells):
        label, naip_here = _naip_label(cached), True
    else:
        try:
            years = [scene.year for scene in source.scenes(mission.corridor()[1].bounds)]
        except Exception:  # noqa: BLE001  e.g. offline: say what is known
            years = None
        newest = max(years or [0])
        naip_here = None if years is None else bool(years) or bool(cached)
        if not newest:
            label = f"{_naip_label(cached)} cached" if cached else "No NAIP here" if years == [] else default
        elif cached - {newest}:
            label = f"{_naip_label(cached)} cached, {newest} for the rest"
        else:
            label = _naip_label({newest})
    return {"label": label if mission.imagery == "naip" else _s2_label(mission, cells), "naip_here": naip_here}


@app.post("/api/sentinel2/passes")
def sentinel2_passes(mission: Mission, year: int | None = None):
    """Passes over the route, cloudy or not, in a year or the last 12 months, and what is stored for it already."""
    if not mission.waypoints:
        return {"passes": [], "years": [], "stored": {"clear": [], "passes": []}}
    bbox = mission.corridor()[1].bounds
    stored = library.stored(mission.required_cells())
    try:
        s2 = library.sentinel2
        if year:
            passes = s2.passes(bbox, f"{year}-01-01", f"{year}-12-31")
        else:
            passes = s2.passes(bbox, time.strftime("%Y-%m-%d", time.gmtime(time.time() - 365 * 86400)))
        first = s2.first_year(bbox)
        years = list(range(int(time.strftime("%Y")), first - 1, -1)) if first else []
    except Exception as exc:  # noqa: BLE001  e.g. offline: what is stored can still be used
        log.warning("cannot list Sentinel-2 passes: %s", exc)
        passes, years = [{"date": d, "cloud_pct": None} for d in stored["passes"]], []
    return {"passes": passes, "years": years, "stored": stored}


@app.get("/api/missions/{name}/mission.waypoints", response_class=PlainTextResponse)
def export_wpl(name: str):
    return get_mission(name).to_wpl()


@app.post("/api/export")
def export_bundle(mission: Mission):
    if len(mission.waypoints) < 2:
        raise HTTPException(400, "need at least two waypoints")
    plan_cache = sim_runs.plan_cache(mission)
    missing = [c.key for c in mission.required_cells() if not plan_cache.has(c)]
    if missing:
        raise HTTPException(409, f"{len(missing)} imagery cells not cached yet; run 'Cache' first")
    data = build_bundle(mission, plan_cache, BUNDLES / mission.name)
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{mission.name}.zip"'})


# Imagery cache ---------------------------------------------------------------
def _counts(cells: list[Cell]) -> dict:
    return {"total": len(cells), "done": 0, "errors": [], "no_coverage": []}


def _fetch_cell(job: dict, counts: dict, cell_cache: CellCache, cell: Cell):
    if job["cancel"]:
        return
    try:
        path = cell_cache.fetch(cell)
        with _jobs_lock:
            counts["done"] += 1
            if path is None:
                counts["no_coverage"].append(cell.key)
    except Exception as exc:  # noqa: BLE001  keep going, report per cell
        log.warning("could not download %s to %s: %s", cell.key, cell_cache.dir.name, exc)
        with _jobs_lock:
            counts["done"] += 1
            counts["errors"].append(f"{cell.key}: {exc}")


def _keep_last_pass(job: dict, mission: Mission, route_cells: list[Cell], pool: ThreadPoolExecutor):
    """Maps are clear of clouds, but simulated flights are not: keep the last pass as it was."""
    try:
        passes = library.sentinel2.passes(mission.corridor()[1].bounds, end=mission.imagery_date, limit=1)
        if passes:
            kept = library.on_date(passes[0]["date"])
            list(pool.map(kept.fetch, [c for c in route_cells if not kept.has(c)]))
            job["kept_pass"] = passes[0]["date"]
    except Exception as exc:  # noqa: BLE001  the map is what was asked for, and flights can fetch this later
        log.warning("could not keep the last Sentinel-2 pass: %s", exc)


def _run_job(job_id: str, cell_cache: CellCache, cells: list[Cell], clear_cells: list[Cell], mission: Mission, route_cells: list[Cell]):
    job = _jobs[job_id]
    # Fetches are latency bound (NAIP on Planetary Computer is stored in West
    # Europe), so several cells in flight at once is much faster.
    with ThreadPoolExecutor(max_workers=FETCH_THREADS) as pool:
        list(pool.map(lambda c: _fetch_cell(job, job, cell_cache, c), cells))
        list(pool.map(lambda c: _fetch_cell(job, job["clear"], library.clear(), c), clear_cells))
        if not job["cancel"]:
            _keep_last_pass(job, mission, route_cells, pool)
    job["state"] = "cancelled" if job["cancel"] else "finished"


@app.post("/api/cache/jobs")
def start_cache_job(mission: Mission):
    """Download the plan's imagery for its route and, for a NAIP plan, then clear Sentinel-2 for the map to show.

    The Sentinel-2 has its own counts, under "clear", as the plan does not need it.
    """
    if not mission.waypoints:
        raise HTTPException(400, "no waypoints")
    plan_cache = sim_runs.plan_cache(mission)
    route_cells = mission.required_cells()
    cells = [c for c in route_cells if not plan_cache.has(c)]
    clear_cells = [] if mission.imagery == "sentinel2" else [c for c in route_cells if not library.clear().has(c)]
    job_id = uuid.uuid4().hex[:8]
    _jobs[job_id] = {"id": job_id, "state": "running", "route_cells": len(route_cells), **_counts(cells),
                     "clear": _counts(clear_cells), "cancel": False, "kept_pass": None}
    _pool.submit(_run_job, job_id, plan_cache, cells, clear_cells, mission, route_cells)
    return _jobs[job_id]


@app.get("/api/cache/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404)
    return _jobs[job_id]


@app.delete("/api/cache/jobs/{job_id}")
def cancel_job(job_id: str):
    if job_id in _jobs:
        _jobs[job_id]["cancel"] = True
    return {"cancelled": job_id}


@app.get("/api/cache/cells")
def cached_cells(imagery: Imagery = "naip", date: Date = None):
    feats = []
    for meta in _viewed_cache(imagery, date).cached_cells():
        w, s, e, n = meta["bbox"]
        feats.append({
            "type": "Feature",
            "properties": {"key": meta["cell"], "years": sorted({x["year"] for x in meta["scenes"]}),
                           "coverage": meta["coverage"]},
            "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        })
    return {"type": "FeatureCollection", "features": feats}


@app.get("/api/cache/regions")
def cached_regions(date: Date = None):
    """Where any imagery is cached, the most recently downloaded first."""
    return library.regions(date)


# Simulation -----------------------------------------------------------------
def _run_dir(run_id: str) -> Path:
    d = sim_runs.dir(run_id)
    if d is None:
        raise HTTPException(404, "no such simulation")
    return d


@app.post("/api/sim/years")
def sim_years(mission: Mission):
    """NAIP years over the corridor that are not in the map, to render the camera from."""
    if not mission.waypoints:
        return {"years": []}
    _, poly_ll = mission.corridor()
    all_years = {scene.year for scene in library.naip_source(None).scenes(poly_ll.bounds) if scene.year}
    # With a Sentinel-2 map every NAIP year is another imagery; with a NAIP map, its own year is not.
    used = _cached_years(mission.required_cells()) if mission.imagery == "naip" else set()
    return {"years": sorted(all_years - used, reverse=True)}


@app.get("/api/sim/appearance/random")
def random_sim_appearance():
    """One realistic stand-in for lighting, season and sensor differences."""
    if not simulator_available():
        raise HTTPException(503, "the simulator is not installed: pip install -e onboard --no-deps")
    from dataclasses import asdict

    import numpy as np
    from visnav.appearance import Appearance

    return asdict(Appearance.random(np.random.default_rng()))


@app.get("/api/sim/runs")
def list_sim_runs():
    return sim_runs.list()


def _check_can_simulate(req: SimRequest):
    if not simulator_available():
        raise HTTPException(503, "the simulator is not installed: pip install -e onboard --no-deps")
    if len(req.mission.waypoints) < 2:
        raise HTTPException(400, "need at least two waypoints")
    from visnav.appearance import Appearance
    from visnav.fog import Fog

    try:
        Appearance.from_dict(req.options.appearance)
    except ValueError as exc:
        raise HTTPException(422, f"camera appearance: {exc}") from exc
    try:
        Fog.from_dict(req.options.fog)
    except ValueError as exc:
        raise HTTPException(422, f"fog: {exc}") from exc
    plan_cache = sim_runs.plan_cache(req.mission)
    missing = [c.key for c in req.mission.required_cells() if not plan_cache.has(c)]
    if missing:
        raise HTTPException(409, f"{len(missing)} imagery cells not cached yet; run 'Cache' first")


@app.post("/api/sim/runs")
def start_sim_run(req: SimRequest):
    _check_can_simulate(req)
    try:
        return sim_runs.start(req.mission, req.options)
    except TooManyRuns as exc:
        raise HTTPException(429, str(exc)) from exc


@app.post("/api/sim/compare")
def start_sim_compare(req: SimRequest):
    """Fly the route twice with the same options: with map matching and on odometry alone."""
    _check_can_simulate(req)
    try:
        return sim_runs.compare(req.mission, req.options)
    except TooManyRuns as exc:
        raise HTTPException(429, str(exc)) from exc


def _check_comparable(a: str, b: str):
    _run_dir(a)
    _run_dir(b)
    routes = [sim_runs.info(run_id)["route"] for run_id in (a, b)]
    if all(routes) and routes[0] != routes[1]:
        raise HTTPException(409, "these two flights did not fly the same waypoints")


@app.get("/api/sim/compare/{a}/{b}")
def sim_compare(a: str, b: str):
    """Any two flights of the same waypoints, from what is stored of them."""
    _check_comparable(a, b)
    return sim_runs.comparison(a, b)


@app.post("/api/sim/compare/{a}/{b}/rerun")
def rerun_sim_compare(a: str, b: str, new_seed: bool = False):
    """Fly both again as they were asked for, as a new comparison, optionally both with one new seed."""
    _check_comparable(a, b)
    requests = sim_runs.rerun_requests(a, b, new_seed)
    if requests is None:
        raise HTTPException(409, "a flight from before plans were kept with each run cannot be flown again")
    for req in requests:
        _check_can_simulate(req)
    try:
        return sim_runs.start_pair(*requests)
    except TooManyRuns as exc:
        raise HTTPException(429, str(exc)) from exc


@app.get("/api/sim/runs/{run_id}")
def sim_run_info(run_id: str):
    _run_dir(run_id)
    return sim_runs.info(run_id)


@app.post("/api/sim/runs/{run_id}/stop")
def stop_sim_run(run_id: str):
    _run_dir(run_id)
    sim_runs.stop(run_id)
    return {"stopped": run_id}


@app.delete("/api/sim/runs/{run_id}")
def delete_sim_run(run_id: str):
    _run_dir(run_id)
    sim_runs.delete(run_id)
    return {"deleted": run_id}


# The 3D viewer of `visnav sim3d`, whose page uses relative URLs, so each run has its own copy of the routes.
@app.get("/sim/{run_id}/")
def sim_viewer(run_id: str):
    _run_dir(run_id)
    if not simulator_available():
        raise HTTPException(503, "the simulator is not installed: pip install -e onboard --no-deps")
    from visnav.viewer import viewer_html

    return Response(viewer_html("three.min.js"), media_type="text/html; charset=utf-8")


@app.get("/sim/{run_id}/three.min.js")
def sim_viewer_three(run_id: str):
    _run_dir(run_id)
    from visnav.viewer import STATIC as VIEWER_STATIC

    return FileResponse(VIEWER_STATIC / "three.min.js", media_type="application/javascript")


def _run_file(run_id: str, name: str) -> Path:
    path = _run_dir(run_id) / name
    if not path.exists():  # the simulator writes these once it is up
        raise HTTPException(404, f"no {name} yet")
    return path


@app.get("/sim/{run_id}/scene.json")
def sim_scene(run_id: str):
    return FileResponse(_run_file(run_id, "scene.json"), media_type="application/json")


@app.get("/sim/{run_id}/map.jpg")
def sim_map(run_id: str):
    return FileResponse(_run_file(run_id, "map.jpg"), media_type="image/jpeg")


@app.get("/sim/{run_id}/events")
async def sim_events(run_id: str):
    """Server-sent events: every record so far, then new ones as the simulator appends them."""
    path = _run_dir(run_id) / "records.jsonl"

    async def stream():
        pos, partial = 0, b""
        while True:
            # Checked before reading, so nothing written just before the run ended is missed.
            over = sim_runs.state(run_id) not in ACTIVE_STATES
            if path.exists():
                with open(path, "rb") as f:
                    f.seek(pos)
                    chunk = f.read(1 << 20)
                pos += len(chunk)
                *lines, partial = (partial + chunk).split(b"\n")
                for line in lines:
                    yield b"data: " + line + b"\n\n"
                if len(chunk) == 1 << 20:
                    continue
            if over:
                yield b"event: done\ndata: {}\n\n"
                return
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# Tiles of cached imagery, so the planner can show exactly what the drone will match against.
_EMPTY_PNG = cv2.imencode(".png", np.zeros((1, 1, 4), np.uint8))[1].tobytes()
_R = 6378137.0


def _tile_bounds_3857(z: int, x: int, y: int):
    size = 2 * math.pi * _R / 2**z
    left = -math.pi * _R + x * size
    top = math.pi * _R - y * size
    return left, top - size, left + size, top


def _tile_bounds_ll(z: int, x: int, y: int):
    n = 2**z
    lon = lambda i: i / n * 360 - 180  # noqa: E731
    lat = lambda j: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * j / n))))  # noqa: E731
    return lon(x), lat(y + 1), lon(x + 1), lat(y)


@app.get("/api/tiles/{z}/{x}/{y}.png")
def tile(z: int, x: int, y: int, imagery: Imagery = "naip", date: Date = None):
    if z < 12:
        return Response(_EMPTY_PNG, media_type="image/png", headers={"Cache-Control": "no-store"})
    cache = _viewed_cache(imagery, date)
    cells = [c for c in cells_for_bbox(*_tile_bounds_ll(z, x, y)) if cache.has(c)]
    if not cells:
        return Response(_EMPTY_PNG, media_type="image/png", headers={"Cache-Control": "no-store"})
    transform = from_bounds(*_tile_bounds_3857(z, x, y), 256, 256)
    rgba = np.zeros((256, 256, 4), np.uint8)
    for cell in cells:
        with rasterio.open(cache.path(cell)) as src, WarpedVRT(
            src, crs="EPSG:3857", transform=transform, width=256, height=256,
            resampling=Resampling.bilinear, nodata=0,
        ) as vrt:
            data = vrt.read([1, 2, 3])
        valid = data.any(axis=0)
        rgba[valid, :3] = data[:, valid].T
        rgba[valid, 3] = 255
    bgra = rgba[:, :, [2, 1, 0, 3]]
    return Response(cv2.imencode(".png", bgra)[1].tobytes(), media_type="image/png",
                    headers={"Cache-Control": "max-age=60"})


@app.get("/api/cache/cells/{key}")
def cell_meta(key: str, imagery: Imagery = "naip", date: Date = None):
    iy, ix = (int(v) for v in key.split("_"))
    meta = _viewed_cache(imagery, date).meta(Cell(iy, ix))
    if meta is None:
        raise HTTPException(404)
    return meta
