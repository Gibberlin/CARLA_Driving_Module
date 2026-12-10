# CARLA Driving Module — User Manual

This manual explains how to run Node 1, the vehicle-side module in the CARLA
simulation. The project is for simulation and research; it is not a certified
real-vehicle driving system.

## What you need

- A running CARLA simulator with the Town04 map available.
- Python with the packages listed in `requirements.txt`.
- The CARLA Python API installed for the Python version in use.
- The repository's model and map-cache files for the features you plan to use.
- Optionally, a running Node 2 Edge Navigation Server on a reachable machine.

Node 1 connects to CARLA at `localhost:2000` by default. If CARLA is on another
host or port, use `--host` and `--port`.

## Start a connected drive

1. Start CARLA and load Town04.
2. If using distributed navigation, start Node 2 first. From the Node 2
   project, its documented launch command is:

   ```powershell
   uvicorn edge_server:app --host 0.0.0.0 --port 8000
   ```

   Use the Node 2 project's own environment and requirements. Confirm that its
   `/health` endpoint is reachable from the Node 1 machine.
3. From this repository, start Node 1:

   ```powershell
   python live_demo.py --edge-nav-url http://127.0.0.1:8000 --start-model
   ```

   Replace `127.0.0.1` with the Node 2 machine's address when the server is
   remote. `--start-model` selects the local KITTI steering controller instead
   of starting in CARLA autopilot mode. When Node 2's dashboard is enabled,
   select a destination there; alternatively pass `--destination X Y` to Node 1.

By default, the demo uses CARLA's autopilot at startup. To run without Node 2,
omit `--edge-nav-url`; the local Town04 road cache and local route follower
provide navigation.

## Common options

| Option | Purpose |
| --- | --- |
| `--host`, `--port` | CARLA server host and port (defaults: `localhost`, `2000`). |
| `--edge-nav-url URL` | Node 2 base URL. |
| `--edge-timeout SECONDS` | Per-step Node 2 timeout before local navigation fallback (default: `0.06`). |
| `--edge-step-stride N` | Ask Node 2 for a step every N simulation ticks (default: `1`). |
| `--edge-steer-mode blend\|nav_only\|model_only` | Choose how Node 1 combines local model and navigation steering (default: `blend`). |
| `--start-model` | Start with the KITTI steering controller instead of autopilot. |
| `--fusion-weights PATH` | Use the optional multimodal RGB/depth/semantic/LiDAR/radar steering checkpoint. |
| `--no-yolo` | Disable local object detection. |
| `--destination X Y` | Set a destination in CARLA world coordinates. |
| `--no-display` | Run without an OpenCV display window. |
| `--max-seconds N` | End the simulation after N seconds (`0` means no time limit). |

Use `python live_demo.py --help` for the complete current option list.

## Safety and fallback behavior

- Local obstacle detection can apply emergency braking when an obstacle enters
  the configured front safety zone. The stop threshold is 5 m, with a 6 m
  release threshold to avoid rapid brake toggling.
- Red and yellow traffic lights, stop signs, and CARLA speed limits are handled
  by local driving logic.
- If a Node 2 navigation step times out or fails, Node 1 switches to its cached
  local route follower. A local obstacle failsafe still commands a full stop.
- Use this software only in a controlled CARLA simulation. Model outputs and
  simulated safety checks are not a substitute for real-vehicle safety systems.

## Run the offline tests

From the repository root:

```powershell
python -m unittest discover -s tests -v
```

The Node 1 suite uses local fixtures and does not require a live CARLA or Node 2
process.

## Troubleshooting

- **Cannot connect to CARLA:** Check that CARLA is running, the selected map is
  loaded, and `--host`/`--port` match the simulator.
- **Node 2 shows offline or Node 1 falls back:** Check the Node 2 URL, firewall,
  server status, and `/health` endpoint. Fallback is expected if Node 2 is
  unavailable.
- **Town04 route data missing:** Confirm that the `config` road-cache files are
  present in the checkout.
- **Model/checkpoint load error:** Check the path passed to `--weights` or
  `--fusion-weights`, and use a Python environment containing the required
  PyTorch/OpenCV packages.
- **Window/display problems:** Try `--no-display` when running headless.

