# CARLA Driving Module — Technical Manual

## Scope and system layout

This repository implements Node 1, the vehicle-side CARLA controller. Node 2 is
a separately deployed edge navigation service; its documented REST interface
is consumed by `navigation/edge_client.py`.

```text
CARLA sensors and vehicle state
              |
              v
Node 1: perception, steering, local safety, cached route follower
              |  HTTP /plan_route and /navigation/step
              v
Node 2: road graph, Dynamic Physarum routing, mission dashboard
```

Node 1 remains responsible for time-sensitive perception and vehicle control.
Node 2 provides road-network planning, route-step guidance, telemetry, dynamic
destination updates, and obstacle-driven replanning. If the edge service cannot
provide a navigation step, Node 1 continues with its local route follower.

## Recent advancements

### Distributed navigation with local fallback

`EdgeNavClient` uses HTTP to request a route and stream per-tick navigation
instructions. It supports a short configurable step timeout (60 ms by default),
optional step throttling, and blended, navigation-only, or model-only steering.
The client also builds a local route follower from the returned waypoints; a
failed edge request switches to that follower rather than making navigation
depend on a live server.

The local `RoadRouter` uses the road-cache `OfflineCacheRouter` and
`DynamicPhysarumSolver`, avoiding reliance on CARLA's legacy A* route planner in
the offline routing path.

### Adaptive, obstacle-aware road routing

The supplied Node 2 project description documents a Dynamic Physarum Solver
that adapts route conductivities as the origin, destination, or obstacle field
changes. It contracts degree-2 road chains while preserving their geometry,
warm-starts replanning, and accepts live destination and obstacle changes.
Node 2 also provides a dashboard for telemetry and tap-to-set destinations.

The Node 2 documentation reports a Town04 reduction from 15,349 road-graph
nodes to 411 terminal nodes and 714 macro-edges, with solve times around
17–36 ms. These are reported figures from the supplied Node 2 project
documentation, not a benchmark rerun in this Node 1 checkout.

### Multimodal perception and local safety

The optional `FusionSensorRig` synchronously collects depth, semantic camera,
LiDAR, and radar measurements. `FusedControlModel` combines the five image
channels (RGB plus depth and semantic data), LiDAR, radar, and vehicle-state
features to predict steering, throttle, and brake controls. Fusion is opt-in via
`--fusion-weights`; the existing KITTI steering checkpoint remains available.

Local safety and traffic behavior includes front-zone obstacle braking with
5 m activation and 6 m release thresholds, stop-sign dwell handling, red/yellow
traffic-light stopping, and CARLA speed-limit awareness. These local checks
remain in Node 1 rather than relying on a navigation-server round trip.

## Improvements over earlier iterations

| Earlier approach | Current design | Practical improvement |
| --- | --- | --- |
| Route planning tied to the local CARLA process and static shortest-path behavior. | Dynamic Physarum routing over cached road topology, with warm-start and obstacle-aware updates on Node 2 and a local offline route path. | Replanning can respond to destination and obstacle changes, and route planning can be separated from vehicle control. |
| Navigation depended on the remote route service being available. | A local `RouteFollower` is initialized from the edge route and takes over after a step failure or timeout. | A transient network/service failure need not immediately end local route following. |
| Steering/perception used the KITTI model path. | Optional RGB/depth/semantic/LiDAR/radar fusion and local YOLO-based obstacle checks are available. | More sensor modalities can inform control while immediate braking remains local. |
| Route interaction required a fixed destination flow. | Node 2 documents dashboard-based destination selection and live route updates. | Operators can monitor and change destinations during a simulation run. |

These are architectural improvements, not a claim that every route is shorter or
every drive is safer. No before/after driving-accuracy or end-to-end latency
benchmark is included in this repository. Compare metrics only under the same
CARLA map, traffic, weather, hardware, and route conditions.

## Node 1 module map

- `live_demo.py`: CLI, CARLA lifecycle, controller selection, local safety, and
  driving loop.
- `kritty_motion_controller.py`: KITTI steering model and normalization.
- `fused_control_model.py`: multimodal model, dataset reader, and inference
  controller.
- `fused_carla_sensors.py`: synchronized sensor rig and depth/semantic/radar
  decoders.
- `navigation/edge_client.py`: Node 2 API client, steering blend, and fallback
  handoff.
- `navigation/route_follower.py`: local Pure Pursuit/Stanley-style route
  tracking, speed control, arrival behavior, and departure detection.
- `navigation/offline_router.py`, `navigation/physarum_solver.py`, and
  `navigation/router.py`: cache-backed local planning and solver.
- `visualization/minimap.py`: local road-cache minimap and route overlay.
- `config/`: Town04 road-cache data.
- `tests/`: offline model, safety, routing, minimap, and edge-client tests.

## Test infrastructure

Run the Node 1 tests with:

```powershell
python -m unittest discover -s tests -v
```

The edge-client test starts an ephemeral HTTP server on loopback. It exercises
the Node 2-compatible `/health`, `/plan_route`, and `/navigation/step` response
shapes, then returns an HTTP error to verify local fallback and blocked-state
braking. It replaces the former subprocess launch from a machine-specific
Node 2 directory. This makes the Node 1 integration contract test repeatable
without a CARLA simulator or a separate Node 2 checkout; it does not replace
Node 2's own FastAPI endpoint tests or prove a deployment is reachable.

## Operational notes

- The current local road-cache router supports Town04 and expects its cache in
  `config`.
- Node 2 should be deployed separately with its own dependencies and service
  configuration. Bind it to a reachable interface only on a trusted network
  and configure host firewall rules intentionally.
- Keep CARLA's simulation time step and sensor timing aligned. The default
  fixed delta is 0.05 s.
- Review runtime logs and generated `results` output when evaluating a drive.
  Do not treat solver runtime or route-progress telemetry as a safety
  certification.
