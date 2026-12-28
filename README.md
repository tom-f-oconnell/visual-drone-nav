# naipnav: NAIP flight planner and image-based navigation for ArduPilot

Two separate parts:

* **`ground/`** is a web flight planner (FastAPI + Leaflet). It downloads and
  caches NAIP or Sentinel-2 imagery, lets you click waypoints on a map, and exports a
  *mission bundle*: the ArduPilot mission plus a mosaic of that imagery along the route.
* **`onboard/`** runs on an NVIDIA Jetson next to the flight controller. It
  orthorectifies frames from a downward camera using the autopilot's attitude
  and height, matches them to the bundle's mosaic, filters the fixes, and
  sends the result to ArduPilot as a MAVLink `GPS_INPUT`, so the EKF flies the
  mission on vision instead of satellites.

See the system diagram artifact for hardware wiring and data flow.

## Ground planner

```bash
cd ground
pip install -r requirements.txt
pip install -e ../onboard --no-deps      # for the Simulate panel
uvicorn planner.app:app --port 8347      # open http://localhost:8347
```

Hover over any field for what it means. The map opens where imagery was last
downloaded, and **Cached imagery** lists every area on disk: one entry per group of
touching cells, saying whether it has NAIP, Sentinel-2 or both. Click one to go there.

1. Click the map to add waypoints (drag to move, set per-waypoint altitude if needed).
2. **Cache for route** downloads every 0.01 degree cell (about 1 km) that the
   corridor touches: the band extending the corridor half-width to each side of the route.
   Reads are windowed range requests against the Planetary Computer COGs, so only
   the needed pixels are fetched. Cells are kept in `data/naip/` and `data/sentinel2/`
   and reused across missions. The button names the imagery's date. A NAIP plan also
   gets the newest clear Sentinel-2 of its route, so the map can show both.
3. **Run simulation** flies the route GPS-denied and shows the flight live in 3D,
   then the error statistics. Choose another NAIP year as the camera imagery for a
   realistic result: with the map's own imagery the matching is too easy. That
   year is downloaded once and cached. Runs stay in `data/sim/` to replay.
   The camera shows the imagery as it is, unless you press **Randomize** next to
   *Camera appearance* or set values under *Adjust*: gamma, colour gains, blur and
   noise for the whole flight, and how far they wander during it.
   **Compare with and without map matching** flies the route twice with the same
   settings, the second time on visual odometry alone from the first waypoint's
   coordinates, and shows the two side by side under the *Comparison* tab.
   **Compare with** does this for any flight you open and any other of the same
   waypoints, whatever else differed (imagery, altitude, camera, wind, clouds), from
   results stored with each flight, so nothing flies again unless you press **Rerun
   both**. Flights from before plans were stored with each run compare but cannot rerun.
4. **Export mission bundle** gives a zip with `mission.waypoints` (QGC WPL 110),
   `mission.json` and `map.tif` (UTM, RGB, 0.6 m).

**Map imagery** chooses what the plan navigates by, and the buttons on the map
choose what you see, without changing the plan:

* **NAIP**: 0.6 m aerial imagery, US only, a year or more old. Matches from about
  60 m up with a 90° lens.
* **Sentinel-2**: 10 m satellite imagery, worldwide, from the last few weeks, and
  about 200 times smaller to store. Its pixels are so coarse that it only matches
  from about 200 to 300 m up, above the 120 m US limit. Lower down there are no map
  fixes, and the flight loses its position after about 1.2 km. Where there is no
  NAIP, plans use Sentinel-2 automatically.

With Sentinel-2, **Imagery as of** makes the map from the newest clear imagery as of
a date, leaving clouds out using earlier passes. Each date is stored separately, so you
can keep several. Caching also keeps that date's last pass as it was, clouds and all,
for simulated flights.

Simulations can include weather:

* **Clouds**, next to the cruise altitude. By default a flight below 750 m has none,
  as it is under them, and one going higher sees them only while above 750 m. The
  text there says which applies as you change altitude, and the control beside it can
  override it. Clouds and their shadows come from a real Sentinel-2 pass, laid over
  whatever the camera sees, including NAIP. Choosing a year uses a pass the random
  seed picks from all of that year's, however cloudy, or you can pick one.
* **Fog**, at any altitude: none, a preset, or your own visibility, layer height,
  patchiness, patch size and brightness.

Settings (environment variables): `NAIPNAV_DATA` (data dir), `NAIPNAV_GSD`
(NAIP cache resolution, default 0.6 m), `NAIPNAV_SOURCE` (`pc` for Planetary Computer,
or a directory of NAIP GeoTIFFs you downloaded, e.g. from USGS EarthExplorer),
`NAIPNAV_S2_SOURCE` (the same for Sentinel-2),
`NAIPNAV_YEARS` (limit to NAIP years, e.g. `2022,2023`; cached separately from
the default newest-first cache), `NAIPNAV_FETCH_THREADS` (cells downloaded in
parallel, default 6). Caching takes roughly 5 to 10 s per cell from Planetary
Computer (the imagery is stored in West Europe).

The planner warns when the camera footprint is too small for reliable matching.
Rule of thumb: the footprint should be at least ~150 m on NAIP, which means a wide
lens (about 90° HFOV) at 100 to 120 m AGL, and ~600 m on Sentinel-2.

## Onboard (Jetson)

JetPack 6 on an Orin Nano / Orin NX. Use JetPack's OpenCV (it has GStreamer
for CSI cameras), then:

```bash
cd onboard
sudo apt install python3-rasterio python3-pyproj   # or pip install rasterio pyproj
pip install pymavlink
pip install -e . --no-deps
```

Copy the unzipped bundle to the Jetson, then:

```bash
visnav upload --bundle ~/missions/mission1 --mavlink /dev/ttyTHS1        # mission to FC
visnav run    --bundle ~/missions/mission1 --mavlink /dev/ttyTHS1 --camera csi --calib camera.json
visnav sim    --bundle ~/missions/mission1        # bench test: synthetic flight, prints error stats
```

Place the vehicle at the mission home (the first waypoint) before power on:
the navigator starts there (`--start lat,lon` and `--start-sigma` otherwise), so
ArduPilot has a position to arm with and no GNSS is needed at any point. On the
ground it holds that position; from about 1 m up, frame-to-frame visual
odometry from the same camera tracks the vehicle through takeoff, landing and
gaps between map fixes; from about 60 m up (with a 90° lens, about 200 m on a
Sentinel-2 map) frames are also matched to the map. `--matcher` selects how: `corr` (the default), `orb`,
`akaze`, `sift`, or several joined by `+` to try in that order. Set `--home-alt`
to the launch site's elevation (m AMSL) so the EKF origin has the right height.

`run` writes `visnav_<time>.csv` in the bundle with every fix, the FC position
and the real GPS (if fitted as GPS2), so flights can be scored afterwards.

Calibrate the camera with OpenCV's chessboard calibration and write the
intrinsics in the format of `camera.example.json`. Without `--calib` the
navigator assumes an ideal lens with the mission's HFOV. Mount the camera
square to the flight controller and measure any tilt: at 120 m each degree of
attitude or camera mount error moves map fixes by about 2 m. Frames and
attitude must be time-matched within a few ms (`--latency`).

### ArduPilot setup

Load `docs/ardupilot_visnav.parm` (checked against ArduCopter 4.7.2). In short:
Jetson on TELEM2 at 921600, `GPS1_TYPE=14` (MAVLink GPS), EKF3 horizontal
position only from that GPS (velocity from the IMU), height from baro, yaw from
compass, a long-range downward lidar, and a real GPS on GPS2 for comparison
only. [design.md](design.md) explains each choice.

## Flight simulator and 3D viewer

The planner's Simulate panel is the easiest way to run this. From the command line:

```bash
visnav sim3d --bundle ~/missions/mission1              # open http://127.0.0.1:27351/
visnav sim3d --bundle ~/missions/mission1 --realtime 1 # pace at real time
visnav sim3d --bundle ~/missions/mission1 --port 0 --export flight.html --exit
```

`sim3d` flies the mission in a closed loop with GPS denied for the whole flight:

* A multirotor model (tilt-to-accelerate, attitude lag, drag, wind with gusts)
  flies takeoff, every waypoint and the RTL or land at the end.
* Camera frames are rendered from the bundle's NAIP map at the true pose and
  passed, with attitude, heading and height errors, through the real visnav
  navigator. Those errors drift slowly, as an autopilot's do, rather than
  jumping every frame. Below NAIP's resolution a procedural ground texture,
  fixed to the ground, stands in for what a real camera sees low down.
* Its output feeds a stand-in for ArduPilot's EKF (per-axis position, velocity
  and accelerometer bias, driven by a noisy, biased IMU). **The controller only
  sees that estimate**, so navigation error moves the real vehicle, as in flight.

The viewer (three.js, served by the stdlib, no extra Python dependencies) shows
the NAIP map as the ground, the vehicle with its attitude, the true path, the
autopilot's estimate, every vision fix, the camera footprint and frustum, the
mission plan, the live camera frame, an error trace with the dead-reckoning
stretches shaded, and the wind: an arrow on the vehicle and a dial for the wind now
and the steady wind (the gap between them is the gust), plus a trace of wind speed
over the flight. `visnav view` has no wind to show, nor do flights saved before it
was recorded. Orbit, chase and top views; drag to rotate, right-drag or
shift-drag to pan, wheel or pinch to zoom, double-click to follow again, or **Jump
to drone** to centre on it from wherever you have got to. During a
live flight, pausing, scrubbing or picking a speed leaves the newest data until
playback catches up with it again.
`--export` writes one self-contained HTML file that replays the flight anywhere.

By default camera frames are rendered from the same imagery the navigator
matches against, which is optimistic. For a more honest test, export the same
mission a second time from a different NAIP year and render the camera from it
with `--world` (`sim` takes it too):

```bash
NAIPNAV_YEARS=2023 NAIPNAV_GSD=0.3 uvicorn planner.app:app --port 8348   # export the mission again
visnav sim3d --bundle ~/missions/mission1 --world ~/missions/mission1_2023/map.tif
```

Frames show that imagery unchanged unless `--appearance` (on `sim3d`, `sim` and
`run --camera sitl`) says otherwise. It takes `random` (realistic values from
`--seed`, printed in the summary) or any of these:

```bash
visnav sim3d --bundle ~/missions/mission1 --appearance gamma=1.1,red=1.05,blur=0.8,noise=0.01
visnav sim3d --bundle ~/missions/mission1 --appearance brightness_drift=0.05,color_drift=0.02,drift_tau_s=120
```

| Name | Default | `random` draws from | Meaning |
|---|---|---|---|
| `gamma` | 1 | 0.75 to 1.3 | tone curve exponent, held all flight |
| `red`, `green`, `blue` | 1 | 0.85 to 1.15 | channel gains (exposure, white balance), held all flight |
| `blur` | 0 | 0.5 to 1.5 | softness, sigma in pixels |
| `noise` | 0 | 0.005 to 0.02 | sensor noise, fraction of full scale, new each frame |
| `brightness_drift` | 0 | 0 to 0.08 | slow wander of all channels together (standard deviation, as a fraction) |
| `color_drift` | 0 | 0 to 0.03 | slow wander of each channel separately (same) |
| `gamma_drift` | 0 | 0 to 0.05 | slow wander of gamma (same) |
| `drift_tau_s` | 120 | 30 to 300 | seconds the wander takes (correlation time) |

`--fog` adds fog at any height, `on` for the defaults or any of `visibility=400` (m),
`top=200` (m), `patchiness=0.4` (0 to 1), `patch=300` (m), `brightness=0.8` (0 to 1).
Without some sensor noise (`--appearance noise=0.01`) fog is easier than it should be,
as contrast can be recovered perfectly. `--clear-world` and `--cloud-base` give
imagery to see below a height instead of `--world`, for the planner's clouds.

To see what the saved imagery is worth, fly the same mission without it.
`--matcher none` runs on visual odometry alone from the mission's first waypoint
and never looks at the map's pixels. `compare` flies each seed both ways and prints
the difference. Odometry alone looks too good unless it has a lasting error to
accumulate, so set `--compass-bias` (degrees) or `--height-bias` (percent):

```bash
visnav sim3d   --bundle ~/missions/mission1 --matcher none
visnav compare --bundle ~/missions/mission1 --world OTHER_YEAR/map.tif --seeds 3 --compass-bias 2
```

`--matcher none` is for the simulators; `visnav run` refuses it, as nothing would
correct the drift on a real vehicle.

To watch ArduPilot SITL (or a real vehicle) instead of the built-in model:

```bash
sim_vehicle.py -v ArduCopter --custom-location=<lat>,<lon>,<alt>,0 --out=udp:127.0.0.1:14551
visnav view --bundle ~/missions/mission1 --mavlink udpin:0.0.0.0:14551
```

With SITL, the white path is the simulator's truth (SIMSTATE) and the blue path
is ArduPilot's EKF. On a real vehicle the reference is the GNSS on GPS2, if fitted.

The built-in model is a simplified stand-in, not ArduPilot: no motor or
battery model, no ArduPilot control code, and a simple per-axis Kalman filter
instead of EKF3. Use it to tune matching and see failure modes quickly; use SITL
to check the autopilot integration.

## Development

```bash
python3 -m venv venv && . venv/bin/activate
pip install -r ground/requirements.txt pymavlink pytest
pip install -e ground -e onboard --no-deps
```

[design.md](design.md) covers how the navigation works, why ArduPilot is set
up as it is, how far the simulators can be trusted, measured results and known
limits.

Fly a bundle in ArduCopter SITL, GNSS-denied from power on, with the prebuilt
SITL binary from `firmware.ardupilot.org/Copter/stable/SITL_x86_64_linux_gnu/`
and the matching `Tools/autotest/default_params/copter.parm`:

```bash
python tools/sitl_flight.py --bundle ~/missions/mission1 --arducopter ./arducopter \
    --defaults copter.parm --out sitl_out          # prints errors against SITL truth
```

Add `--visnav-args "--world OTHER_YEAR/map.tif"` to render the camera from another
NAIP year.

Compare map matchers across NAIP years on 12 sites (`pip install torch kornia`
for the LightGlue matchers):

```bash
python bench/fetch_sites.py DATA
python bench/match_bench.py DATA OUT --matchers orb corr lg:features=aliked
python bench/report.py OUT
```

Add `--appearance random` to `match_bench.py` to draw a different camera
appearance for each site.

Tests:

```bash
pytest tests
```

* `test_end_to_end.py` runs the planner API (cache job, tiles, export), unzips
  the bundle, and flies a synthetic mission through the onboard navigator.
* `test_end_to_end.py` also flies a short closed-loop mission in the simulator
  and exports the 3D replay.
* `test_mavlink.py` uploads a mission and sends GPS_INPUT to a fake flight
  controller over UDP, and checks the 3D viewer can follow it.
* `test_matcher.py` covers the correlation matcher, matcher chains and the
  re-lock rule.
* `test_compare.py` checks odometry alone never uses the map's pixels, and that a
  lasting compass error hurts it but not map matching.
* `test_fog.py` checks fog against its definition of visibility, in and above the
  layer, and that its patches stay on the ground and drift with the wind.
* `test_appearance.py` checks simulated frames are untouched by default, that
  offsets hold from frame to frame and drift stays slow, and that a look changes
  nothing else in a flight.
* `test_sim_web.py` runs, stops, replays and deletes simulations through the
  planner's API, including a camera from another NAIP year and camera appearance.
  It also compares flights that differ in any setting, from stored results and
  older run formats, and reruns them.
* `test_sentinel2.py` checks clouds are kept out of cached cells, that each imagery
  and date has its own cache, tiles and bundles, that caching NAIP adds clear
  Sentinel-2 without needing it, that a coarse map only matches from
  high enough, how clouds follow altitude, and flies a Sentinel-2 map with a camera
  seeing NAIP and under clouds.
* `test_regions.py` checks how cached cells group into regions, which imagery each
  reports, and that the newest comes first.
* `test_naip.py` checks cached cells land exactly on the UTM grid, including
  when read from a COG overview.
* `test_odometry.py` checks odometry against known moves from 2 to 120 m, the
  navigator's position on the ground before any fix, the fix-bias model, and
  that uncertainty keeps up with the distance flown without fixes.

The tests use a procedurally generated stand-in for NAIP, so they run offline.
To run the same test on real imagery, download NAIP GeoTIFFs and set
`NAIPNAV_TEST_NAIP=<dir> NAIPNAV_TEST_LAT=<lat> NAIPNAV_TEST_LON=<lon>`.
