# CARLA Driving Module — Node 1 (Vehicle Onboard AI)

**Node 1** is the vehicle-onboard autonomous driving module of a **Distributed Edge AI Autonomous Vehicle System** for **CARLA Simulator**.  
It runs real-time perception, steering inference, and collision-avoidance braking locally on the simulation machine while receiving global routes, turn-by-turn navigation guidance, and live destination updates from **Node 2 (Edge Navigation Server)**.

---

## Distributed Edge Architecture

```text
┌─────────────────────────────────────────────┐         HTTP Keep-Alive         ┌─────────────────────────────────────────────┐
│        NODE 1: Vehicle Onboard AI           │ ◄─────────────────────────────► │       NODE 2: Edge Navigation Server        │
│   (CARLA + PyTorch + YOLOv8 + Failsafe)     │    (LAN / Wi-Fi / Localhost)    │     (FastAPI + NetworkX + /dashboard)       │
├─────────────────────────────────────────────┤                                 ├─────────────────────────────────────────────┤
│ • Reads current standing (x, y, yaw)        │  POST /plan_route               │ • Lazy-loads road graph (1 map in RAM)      │
│ • YOLOv8 obstacle detection & E-Brake       │ ──────────────────────────────► │ • Shortest-path routing from car's origin   │
│ • Neural steering (KITTI / PilotNet / Fused)│  POST /navigation/step (20 Hz)  │ • Pure Pursuit + Stanley guidance           │
│ • Hybrid local RouteFollower failsafe       │ ◄────────────────────────────── │ • Tap-anywhere /dashboard rerouting         │
└─────────────────────────────────────────────┘                                 └─────────────────────────────────────────────┘
```

### Key Features
* **Safety-First Edge Split:** YOLOv8 obstacle emergency braking (`< 5.0 m`) and neural steering run 100% locally at full CARLA FPS—never waiting on network round-trips to prevent collisions.
* **Hybrid Edge Streaming with Local Failsafe (`EdgeNavClient`):** Streams per-tick navigation instructions over persistent HTTP keep-alive with a strict timeout (`--edge-timeout`, default `60 ms`). If Node 2 disconnects or lags, Node 1 seamlessly switches to its locally cached route (`FALLBACK`) without stalling CARLA.
* **Dynamic Standing Origin:** Automatically uses wherever the ego vehicle is currently standing in CARLA as the route origin.
* **Live Mid-Drive Rerouting:** Receives updated waypoints and destination markers pushed by Node 2 when a user taps a new road on the `/dashboard`.

---

## Tech Stack

* **Simulator:** CARLA Simulator (`0.9.13+`)
* **Deep Learning:** PyTorch (`AVControlModel`, `PilotNet`, `FusedControlModel`)
* **Object Detection:** Ultralytics YOLOv8 (`yolov8n.pt`)
* **Edge Client:** HTTPX (persistent connection pooling) with Python `urllib` fallback
* **Visualization:** OpenCV (`Minimap` + real-time telemetry HUD)

---

## Project Structure

```text
Node1/
├── live_demo.py                  # Main CARLA + Edge AI driving entry point
├── our_model_demo.py             # Fixed-route Town03 demo
├── kritty_motion_controller.py   # KITTI MLP steering model (AVControlModel)
├── pilotnet.py                   # NVIDIA PilotNet CNN architecture
├── fused_control_model.py        # Multimodal RGB/Depth/Semantic/LiDAR/Radar model
├── fused_carla_sensors.py        # Synchronous CARLA sensor rig
├── navigation/
│   ├── edge_client.py            # Hybrid EdgeNavClient + local RouteFollower failsafe
│   ├── route_follower.py         # Pure Pursuit + Stanley controller
│   ├── router.py                 # CARLA OpenDRIVE RoadRouter
│   ├── arrival_manager.py        # Destination approach & stop FSM
│   ├── gps_tracker.py            # Odometry, GPS & progress tracker
│   ├── fixed_route.py            # Steering blender & Town03 route helpers
│   └── checkpoints.py            # Town03 checkpoint definitions (P1–P10)
├── visualization/
│   ├── minimap.py                # Live 2D road map + route overlay
│   └── hud.py                    # Telemetry & safety HUD
├── config/                       # Road geometry caches (Town01–Town10HD, OpenDriveMap)
├── tests/                        # Unit & live subprocess Edge integration tests
├── steer_model.pth               # Pretrained KITTI steering weights
├── steer_fusion.pth              # Pretrained multimodal weights
├── yolov8n.pt                    # YOLOv8 Nano weights
└── requirements.txt
```

---

## Installation

1. Activate your CARLA Python environment (with `carla` installed).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install httpx
   ```

---

## Quick Start (Connected to Node 2)

1. Start **CARLA Simulator** (`CarlaUE4.exe`) on this machine:
   ```powershell
   .\CarlaUE4.exe -quality-level=Low -windowed -ResX=800 -ResY=600
   ```
2. Run **Node 1** pointing to your **Node 2** server IP (e.g., `192.168.1.50` on LAN, or `127.0.0.1` on the same PC):
   ```bash
   python live_demo.py --edge-nav-url http://<NODE2_IP>:8000
   ```

### Useful CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--edge-nav-url` | `None` | URL of Node 2 Edge Navigation Server (`http://<IP>:8000`) |
| `--edge-steer-mode` | `blend` | `blend` (PilotNet + Node 2), `nav_only`, or `model_only` |
| `--edge-timeout` | `0.06` | Per-tick network timeout (seconds) before local fallback activates |
| `--edge-step-stride` | `1` | Query Node 2 every `N` ticks |
| `--destination X Y` | `None` | Optional initial destination coordinates |
| `--town` | `Town03` | CARLA map (`Town01`–`Town05`, `Town10HD`) |

### Keyboard Controls (OpenCV Window)
* **`m`** — Model + Edge Navigation control
* **`a`** — CARLA built-in autopilot
* **`d`** — Pick a new destination
* **`q` / `Esc`** — Quit and save run telemetry to `results/`

---

## Running Tests

Verify Node 1 offline logic and live `Node 1 ↔ Node 2` subprocess communication (requires `Node2` at `C:\Users\hijbu\Desktop\Node2`):
```bash
python -m unittest tests.test_edge_client tests.test_router_and_follower tests.test_minimap_offline tests.test_minimap_map_selection tests.test_model_navigation tests.test_live_demo_safety -v
```
