# Cornerstone — Architecture Guide

This document explains *how the system is put together*, *which file does what*, and
*what to improve next*. It is written so that you can work on this repo with only
basic ROS 2 knowledge.

---

## 1. The 60-second ROS 2 mental model

ROS 2 is a message bus for processes ("nodes") that talk over named channels ("topics").

| Concept | Meaning | Example in this repo |
|---|---|---|
| **Node** | One Python process | `safe_land`, `takeoff_hold` |
| **Topic** | Named channel you publish/subscribe to | `/fmu/in/trajectory_setpoint` |
| **Message** | Typed data structure on a topic | `TrajectorySetpoint`, `sensor_msgs/Image` |
| **Publisher / Subscriber** | Write / read a topic | `self.setpoint_pub`, `self.create_subscription(...)` |
| **Callback** | Function called when a message arrives | `depth_image_cb`, `pos_cb` |
| **Timer** | Function called on a fixed interval | `create_timer(0.1, self.timer_callback)` → 10 Hz |
| **QoS** | Delivery settings (reliability, queue depth) | `BEST_EFFORT` for sensor data, `TRANSIENT_LOCAL` for PX4 |
| **Package** | Build/install unit | `px4_offboard` |
| **Launch file** | Starts several nodes/processes together | `launch/simulator.launch.py` |

Two facts that explain most of the code you will read:

1. **Nothing "runs" continuously.** Everything that moves the drone happens inside
   `timer_callback`, which fires 10 times per second. If the callback raises an
   exception, the drone stops receiving setpoints and PX4 fails safe.
2. **ROS 2 is asynchronous.** A depth image, a position update, and a status update
   arrive at different times in different callbacks. The node never "waits" for data;
   it checks `if self.latest_image is not None:` on each tick. This is why stale data
   is the number-one source of bugs in this repo (see the backlog in §8).

### PX4 offboard in one paragraph

PX4 flies the drone; our node only *suggests* where to go. To take control we must
(a) publish `OffboardControlMode` **and** a `TrajectorySetpoint` at ≥ 2 Hz, (b) after
~10 heartbeats send `VEHICLE_CMD_DO_SET_MODE` with `param1=1` (custom) `param2=6`
(offboard), then (c) arm. If we stop publishing heartbeats for ~1 s, PX4 drops out of
offboard mode. That is why every branch of `timer_callback` publishes a heartbeat first.

**Gotcha:** PX4 rejects *position* setpoints that contain zeros as the "first"
setpoint (it reads them as "not initialised"). Because this repo publishes the vehicle's
*current* position in `IDLE`, it works — but that initialisation assumption is fragile
and is on the backlog.

---

## 2. System architecture

```
                    ┌─────────────────────────────────────────────┐
                    │  launch/simulator.launch.py                  │
                    │  (staggered by TimerAction: 10s/30s/50s)     │
                    └───────┬───────────────┬──────────────┬───────┘
                            │               │              │
                 ┌──────────▼──────┐ ┌──────▼───────┐ ┌────▼─────────────┐
                 │ PX4 SITL +      │ │ micro-ROS    │ │ ros_gz_bridge    │
                 │ Gazebo (mars)   │ │ DDS agent    │ │ gz ↔ ROS topics  │
                 │ make px4_sitl   │ │ udp :8888    │ │                  │
                 └──────────┬──────┘ └──────┬───────┘ └────┬─────────────┘
                            │               │              │
              /fmu/out/*    │   /fmu/in/*   │   /depth_camera (Image)
              (state)       │  (commands)   │   /depth_camera/points
                            └───────┬───────┘              │
                                    │                      │
                        ┌───────────▼──────────────────────▼──────────┐
                        │            px4_offboard/safe_land.py        │
                        │  ┌────────────────────┐  ┌────────────────┐ │
                        │  │  Motion FSM        │  │ Vision pipeline│ │
                        │  │  IDLE → TAKEOFF →  │  │ depth → score  │ │
                        │  │  FLY_TO_COORD →    │  │ → safe (x,y)   │ │
                        │  │  SWEEP → SAFE →    │  │ → TerrainMap   │ │
                        │  │  DESCEND → LANDED  │  │                │ │
                        │  └────────────────────┘  └────────────────┘ │
                        └───────┬──────────────────────────┬──────────┘
                                │                          │
                   /safe_land/debug_image          /safe_land/occupancy_map
                   /safe_land/occupancy_map        /safe_land/map_cloud
                                │                          │
                            rqt_image_view                  RViz
```

### Vision data flow (inside `safe_land.py`)

```
/depth_camera (32FC1)
      │
      ├──► depth_image_cb ──► self.latest_depth / self.latest_image   (just stores it)
      │
      ├──► analyze_frame()  [left lane — DECISION]
      │       decode float32 → 640×480
      │       → 20×15 grid of 32×32 patches
      │       → score = max(0, 1 − std(depth)/0.035)      (flat = safe)
      │       → accumulate over all frames at all waypoints
      │       → argmax patch → best pixel → pixel_to_world() → NED (x, y)
      │
      └──► TerrainMap.capture_snapshot()  [right lane — VISUALISATION]
              one frame per waypoint, back-projected to a top-down canvas
              → /tmp/terrain_map_stitched.png + OccupancyGrid + PointCloud2
```

**Only the left lane decides where to land.** The right lane is for the human
watching. Keep that separation in mind when you debug: a wrong landing spot is a
left-lane bug, a wrong-looking map is a right-lane bug.

---

## 3. File-by-file map

### Entry points (`px4_offboard/`)

| File | Role | Read it when… |
|---|---|---|
| `safe_land.py` | **The main mission.** Motion FSM + scoring + mapping glue. ~700 lines, everything important is here. | you want to change *behaviour* |
| `autonomous_land.py` | Smaller exercise: fly to a fixed (x, y), descend. No vision. | you want a minimal reference for offboard control |
| `takeoff_hold.py` | Smallest possible node: arm, offboard, climb to 8 m, hold. | you are verifying the sim/sensors work |
| `__init__.py` | Empty (marks a Python package). | — |

### Vision (`vision/`)

| File | Role | Used by `safe_land`? |
|---|---|---|
| `terrain_map.py` | `TerrainMap`: one depth snapshot per waypoint → back-project → stitched top-down map, `OccupancyGrid`, `PointCloud2`. | **yes** |
| `patch_scorer.py` | `PatchScorer`: image-based *texture/edge/shadow* scoring on an RGB frame. | **no** (imported, unused) |
| `obstacle_detection.py` | `ObstacleDetection`: YOLOv11n → pixel mask of obstacle classes. | **partially** (boxes are only drawn on the debug image; the mask never vetoes a patch) |
| `visualizer.py` | `Visualizer`: score heat-map + safe-zone contour drawing. | **no** (imported, unused) |
| `stereo_depth.py` | `StereoDepth`: SGBM + WLS stereo depth for the *real* stereo camera pair. | **no** (simulation provides depth) |
| `terrain.py` | `Terrain`: TFLite 5-class terrain classifier (grassy/sandy/rocky/…). Imports TensorFlow at module load. | **no** |
| `config.yaml` | All tunable numbers, including **dead sections** (`camera`, `fsm`, `battery`, `health_monitor`, commented) that the code never reads. | provides thresholds |
| `config.py` | *(added)* single place that finds + parses `config.yaml` and resolves model paths. | **yes** |
| `yolo11n.pt`, `terrain_cls_int8.tflite` | Model weights. | — |

### Infrastructure

| File | Role |
|---|---|
| `launch/simulator.launch.py` | PX4 SITL + Gazebo (mars world), micro-ROS agent, gz→ROS bridge (depth only), QGroundControl |
| `launch/sim.launch.py`, `launch/test.launch.py` | Variants that also bridge the RGB camera and open `rqt_image_view` |
| `setup.py` | Declares the three `ros2 run` executables and the installed data files |
| `package.xml` | Package metadata + dependencies (`rclpy`, `px4_msgs`) |
| `resource/` | Mars Gazebo world + terrain meshes |
| `DRONE.md` | Physical drone BOM and hardware notes |
| `test/` | Stock `ament_*` linter tests only (no behaviour tests) |

### TL;DR of what the FSM does (`safe_land.py`)

```
IDLE          10 heartbeats, then arm + offboard          (→ TAKEOFF)
TAKEOFF       climb to -5 m, hold XY                     (→ FLY_TO_COORD)
FLY_TO_COORD  fly to random (±100 m) point at -3 m scan alt
SWEEP         visit 3×3 grid (4 m spacing); at each stop:
                1 depth snapshot → TerrainMap
                10 frames → analyze_frame → world coords
              then stitch map, score-weight the results
FLY_TO_SAFE   fly to the weighted-mean best patch
DESCEND       vz = +0.5 m/s until VehicleLandDetected
LANDED        disarm
               (if no safe frames anywhere: SPIRAL → RTL after 5 tries)
```

Key helpers: `_sweep_waypoints()`, `_spiral_offsets()`, `pixel_to_world()`,
`_commit_safe_zone()`, `_run_sweep_step()`, `_render_topdown()`.

---

## 4. Build & run

```bash
# workspace layout: <ws>/src/px4_offboard/   (this folder goes in src/)
cd ~/drone_ws
rosdep install --from-paths src --ignore-src -r -y     # once
colcon build --packages-select px4_offboard --symlink-install
source install/setup.bash
```

`px4_msgs` is **not** in this repo — clone it into the same `src/` and build the
workspace once:

```bash
cd ~/drone_ws/src
git clone https://github.com/PX4/px4_msgs.git
cd .. && colcon build          # builds px4_msgs + px4_offboard
```

> **Version matching matters.** `px4_msgs` must match your PX4-Autopilot branch
> (the `_v1` / `_v4` topic suffixes in the code are version-specific). If a topic
> never arrives, run `ros2 topic list | grep fmu` and compare the suffix.

Run order:

```bash
ros2 launch px4_offboard simulator.launch.py     # ~50 s to settle
ros2 run px4_offboard takeoff_hold               # smoke test: arm + hover
ros2 run px4_offboard safe_land                  # the mission
```

Debug cheatsheet:

```bash
ros2 node list                                  # is the node alive?
ros2 topic list | grep -E "fmu|depth|safe_land"
ros2 topic hz /depth_camera                     # should be ~30 Hz
ros2 topic echo /fmu/out/vehicle_local_position_v1 --once
ros2 topic echo /fmu/out/vehicle_status_v4 --once | grep nav_state
ros2 run rqt_image_view rqt_image_view           # /safe_land/debug_image
ls -l /tmp/safe_land_frame_*.png /tmp/terrain_map_stitched.png
```

---

## 5. Robustness backlog (work through this in order)

Each item is self-contained and testable. Do **not** jump to item 6 before item 2 —
the mission-level logic is worthless if the drone drops out of offboard mode.

| # | Area | Problem today | Fix |
|---|---|---|---|
| **1** | Foundation | Config path duplicated in 4 modules; `config.yaml` hard-codes `/home/thedarklord/...` model paths, so YOLO silently disables. | *(done)* `vision/config.py` + portable relative paths |
| **2** | Offboard safety | No check that PX4 is still in offboard mode; no watchdog; no preflight (EKF, battery, arming state). A dropped mode means PX4 falls back to whatever it was doing, silently. | monitor `vehicle_status.nav_state`, re-engage or RTL; verify `arming_state`; abort on stale (`>0.5 s`) position |
| **3** | Descent safety | `DESCEND` publishes a blind constant `vz=0.5` forever. No touchdown timeout, no re-check that the spot is still flat, no abort. | time-based descent, re-scan at ~1.5 m, abort & re-sweep if std jumps, hard timeout → `VEHICLE_CMD_NAV_LAND` |
| **4** | Vision data hygiene | A frame is used regardless of age, roll/pitch, or valid-pixel fraction; frames are counted, not time-sampled. | reject frames older than N ms / tilted > 5° / < 30 % valid; sample by time not by count |
| **5** | Decision quality | `_commit_safe_zone()` takes a **score-weighted mean**, which can land in a gully *between* two flat patches. YOLO never vetoes anything. | cluster patches, require a contiguous region of min area, veto obstacle overlap |
| **6** | Configurability | Mission params (`takeoff_alt`, `sweep_spacing`, `frames_per_waypoint`, …) are hard-coded in `__init__`. | declare ROS parameters, load from a yaml, `ros2 run ... --ros-args -p ...` |
| **7** | Launch robustness | `TimerAction` sleeps (50 s, 70 s) instead of waiting for readiness; absolute paths to PX4/QGC. | event-driven launch (`RegisterEventHandler`, `OnProcessExit`), env-var/arg paths |
| **8** | Testing | No behaviour tests. | unit-test `_sweep_waypoints`, `_spiral_offsets`, `pixel_to_world` round-trip — all pure functions, no ROS needed |
| **9** | Dead code | `PatchScorer`, `Visualizer`, `Terrain`, `StereoDepth` are unused by the mission; `analyze_frame` re-implements scoring inline. | pick one scorer, delete or wire the other |
| **10** | Docs/UX | `README` targets Humble but hosts may run Jazzy; `setuptools` `TODO` metadata. | pin versions, finish metadata |

---

## 6. Things that are easy to get wrong

- **NED frame**: `z` is *negative up*. Altitude 3 m ⇒ `z = −3`. `vz = +0.5` means *down*.
- **`pixel_to_world` assumes a level camera.** Any roll/pitch skews the mapping —
  the README even lists this as a known issue. Item 4 addresses it.
- **Camera intrinsics are hard-coded** (`fx=fy=777.59`) in *two* places
  (`safe_land.py`, `terrain_map.py`). Simulation values; wrong for the real OV9281 pair.
  If they drift apart, the map and the decision disagree.
- **Depth saturates ~3 m.** `scan_alt = −3.0` is a hardware limit, not a preference.
- **`terrain_map.py` flips geometry twice.** It computes `z_vert` to correct ray
  length but then uses raw `z` for XY. Harmless for flat ground, wrong on slopes.
