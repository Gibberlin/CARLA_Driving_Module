# Scientific Report: CARLA Distributed Driving Module

**Typeset LaTeX version:** [PDF](Scientific_Report.pdf)  
**LaTeX source:** [Scientific_Report.tex](Scientific_Report.tex)

## Abstract

This report describes the computational structure of the CARLA driving system:
Node 1 performs vehicle-side sensing, learned control, and immediate safety
checks; Node 2 (a separately deployed service) plans routes over a cached road
graph and streams navigation instructions. It gives mathematical models,
asymptotic costs, and best-/worst-case operating conditions.

Complexity bounds below describe the checked-in Python implementations, not
wall-clock guarantees. Runtime depends on hardware, graph topology, sensor load,
solver convergence, and network conditions. The Node 2 graph-size and timing
figures are identified as externally reported values, not measurements
reproduced in this Node 1 repository.

## 1. System model

Represent the system at simulation time `t` as:

```text
S_t = (I_t, P_t, N_t, C_t)
```

`I_t` is the local sensor/state input, `P_t` is the current route plan, `N_t`
is edge-server availability, and `C_t` is the controller/safety state. The
principal control output is:

```text
u_t = [steer_t, throttle_t, brake_t]
```

The implemented control values are bounded before application. The system is a
simulator controller, not a validated real-vehicle controller.

## 2. Node responsibilities

### Node 1 — vehicle-side perception and control

Node 1 is implemented in this checkout. It runs the CARLA loop, reads vehicle
state and sensors, produces local model controls, checks nearby actors and
traffic rules, and communicates with Node 2 through `EdgeNavClient`. Its local
`RouteFollower` can continue following a route received from Node 2 when
subsequent edge requests fail.

The local obstacle rule is hysteretic. If `d_t` is the nearest eligible
front-zone clearance and `brake_(t-1)` is the previous brake state, the
threshold is:

```text
if no eligible obstacle:
    brake_t = 0
elif brake_(t-1) == 0:
    brake_t = 1 when d_t <= 5 m, otherwise 0
else:
    brake_t = 1 when d_t <= 6 m, otherwise 0
```

The wider release threshold reduces
rapid on/off transitions around the activation boundary. Stop-sign dwell,
red/yellow-light stopping, and CARLA speed-limit capping are additional local
rules.

### Node 2 — edge navigation service

Node 2 is not part of this repository; its architecture is described by the
Node 2 materials supplied with the request. It owns the mission/session state,
road-graph routing, dynamic obstacle updates, route-step guidance, telemetry,
and browser dashboard. Node 1 sends `/plan_route` and `/navigation/step`
requests. A live deployment must implement the same request/response contract
as the client expects.

If a navigation step does not complete successfully, Node 1 uses the cached
local follower. This reduces dependence on continuous network availability,
but does not guarantee that a route exists, that sensors are valid, or that
vehicle control remains safe under every simulator condition.

## 3. Learned control models

### 3.1 KITTI-feature MLP

`AVControlModel` receives a 14-dimensional normalized feature vector
`x`, including vehicle dynamics and object-detection counts. Its
fully connected layer widths are

```text
14 -> 64 -> 32 -> 16 -> 3
```

Each hidden layer `l` computes:

```text
h_(l+1) = ReLU(W_l * h_l + b_l)
```

with dropout present in the module definition and disabled by evaluation mode.
The final layer is linear. The model emits three values;
`KrittySteeringController` currently consumes the first as its steering
prediction. It converts that output in degrees to the CARLA convention:

```text
steer_CARLA = clamp(-steer_degrees / 30, -1, 1)
```

For one example, the dense-layer forward pass takes approximately

```text
14*64 + 64*32 + 32*16 + 16*3 = 3,504 MACs
```

multiply-accumulate operations, so its arithmetic cost is
`O(sum_l(d_l * d_(l+1)))` and its parameter storage is
`O(sum_l(d_l * d_(l+1)))`. This excludes feature extraction,
normalization, and framework overhead.

### 3.2 Optional multimodal fusion model

`FusedControlModel` combines a five-channel image, LiDAR, radar, and an
eight-feature state vector. For a batch of size `B`, its shape-level compute
can be written as:

```text
T_fusion = O(B * [
    sum_conv(H_l * W_l * k_l^2 * C_in_l * C_out_l)
    + N_lidar * P + N_radar * P
    + 960*128 + 8*32 + 32*32 + 288*128 + 128*3
])
```

Here `H_l` and `W_l` are convolution output dimensions, `k_l` is the
kernel width, `N_lidar=2048` and `N_radar=128` are the padded point counts, and
`P = 4*32 + 32*64 + 64*64 = 6,272` is the per-point encoder cost in
multiply-accumulate operations. Each point encoder maps 4→32→64→64 and uses
masked max pooling. The state encoder maps 8→32→32. The output head maps
288→128→3.

At the implemented single-example shape (image 5 x 90 x 160, fixed
point counts), the linear/convolutional layers require approximately
28.55 million multiply-accumulate operations. This is a shape-based operation
count, not a measured latency. The cost scales linearly with batch size and,
for variable point counts before padding, with the number of encoded points.
Activation memory is
`O(B * (sum_l(H_l * W_l * C_l) + N_lidar + N_radar))`;
weights are fixed for a given checkpoint.

The output is clipped to valid steering/throttle/brake ranges. When predicted
brake exceeds 0.15, the implementation forces throttle to zero. This output
constraint is not a proof of learned-policy safety.

### 3.3 Object detection

The optional YOLO worker invokes the configured detector at image size 320 and
filters a configured set of object classes. Its detections contribute to the
KITTI feature counts; the local geometric obstacle check remains a separate
safety path. Since the detector architecture and hardware execution are
provided by the installed Ultralytics package and checkpoint, this repository
does not establish a portable asymptotic operation count or worst-case
inference time for YOLO. Denote that cost by `T_Y`; it depends on model,
input, device, and inference backend.

## 4. Sensor ingestion and model data flow

The fusion sensor rig is spawned when `--fusion-weights` is selected. Node 1
uses the RGB camera frame plus depth, semantic segmentation, LiDAR, radar, and
vehicle state. The rig reads each sensor from a queue using the current CARLA
frame number: older frames are discarded, a future frame is an error, and a
missing frame raises a timeout. This keeps the modalities aligned rather than
combining readings from different simulation ticks.

The configured sensors include a 32-channel LiDAR at 56,000 points/second with
a 50 m range, and radar with 35-degree horizontal and 20-degree vertical field
of view and an 80 m range. Their measurements are handled as follows:

- **LiDAR:** CARLA's raw float32 buffer is reshaped to rows
  `[x, y, z, intensity]`. At inference/data loading, non-finite rows are
  removed, point count is capped at 2,048, and shorter clouds are zero-padded.
  XYZ coordinates are divided by 50; intensity is left unchanged.
- **Radar:** Each detection's depth, azimuth, altitude, and radial velocity is
  converted to `[x, y, z, radial_velocity]`:

  ```text
  x = depth * cos(altitude) * cos(azimuth)
  y = depth * cos(altitude) * sin(azimuth)
  z = depth * sin(altitude)
  ```

  The model input is capped/padded to 128 points. XYZ are divided by 80 and
  velocity by 30.
- **RGB, depth, and semantic image:** RGB is converted from BGR to RGB and
  resized from the live 640 x 480 camera frame to 160 x 90, then scaled to
  `[0, 1]`. Depth is decoded from CARLA's packed camera bytes to metres and
  scaled by 1,000 m. Semantic class IDs are taken from the semantic sensor and
  scaled by 22. These form one `[5, 90, 160]` tensor: three RGB channels, one
  depth channel, and one semantic channel.
- **Vehicle state:** Eight values are used: speed, forward speed, heading,
  yaw rate, forward/lateral acceleration, traffic-light state, and speed
  limit. Each is standardized with the checkpoint's state mean and standard
  deviation.

The fusion model applies a convolutional encoder to the image, independent
4-to-32-to-64-to-64 pointwise MLP encoders to LiDAR and radar, and an
8-to-32-to-32 MLP to state. Each point encoder max-pools valid point features;
all-zero padded rows are masked. The four feature vectors are concatenated and
the dense control head predicts `[steer, throttle, brake]`. Runtime clips the
outputs to control ranges and suppresses throttle when brake exceeds 0.15.
When route following is active, navigation supplies throttle/brake and may be
blended with model steering; the local obstacle/traffic failsafe can override
the final control with full braking.

The KITTI-feature MLP takes 14 normalized scalar inputs: vehicle dynamics,
road-relative heading/curvature, and YOLO class/detection counts. It emits
three numbers, but the current `KrittySteeringController` consumes the first
as steering. The YOLO detector itself is a separate pretrained perception
model; its detections are counted and also used by the local obstacle pipeline.

## 5. Data storage and training status

`FusedControlDataset` expects a JSON Lines manifest, one record per aligned
training sample, with modality paths relative to the manifest directory and
control targets:

```json
{
  "rgb": "rgb/frame_0001.jpg",
  "depth": "depth/frame_0001.npy",
  "semantic": "semantic/frame_0001.npy",
  "lidar": "lidar/frame_0001.npy",
  "radar": "radar/frame_0001.npy",
  "speed_kmh": 12.0,
  "forward_speed_mps": 3.3,
  "heading_deg": 1.0,
  "yaw_rate_rad_s": 0.02,
  "forward_acceleration_mps2": 0.1,
  "lateral_acceleration_mps2": 0.0,
  "traffic_light_state": 0.0,
  "speed_limit_kmh": 30.0,
  "steer": 0.05,
  "throttle": 0.3,
  "brake": 0.0
}
```

RGB is read as an image; depth, semantic, LiDAR, and radar arrays are read from
NumPy `.npy` files. The loader returns the four model inputs and a target vector
`[steer, throttle, brake]`, so the data interface is suitable for supervised
control regression. The `.gitignore` reserves `fusion_data/` for local data,
but this checkout does not include a sensor-to-manifest recording tool.
`live_demo.py` writes scalar runtime telemetry to `results/live_*.csv`; it does
not save the synchronized raw sensor tensors as training examples.

`episode_split_indices` can hold out complete episodes when the caller provides
multiple episode IDs (using the last sorted IDs for validation). With one
episode, it splits rows by index instead. Grouping by episode helps keep
neighboring frames from the same drive out of both training and validation,
which makes validation less optimistic. The `FusedControlDataset` applies a
fixed seed per sample for reproducible LiDAR/radar subsampling and loads files
on demand rather than loading every tensor into memory at initialization.

The repository contains model definitions, dataset loading, normalization
support, and trained checkpoints, but no training loop, optimizer, loss
function, epoch/batch configuration, learning-rate schedule, or checkpoint
creation script. Therefore, the exact training algorithm and any measured
training-speed or accuracy improvement cannot be established from this
checkout. Fixed image/point shapes cap model work and make batches uniform;
episode-level validation improves evaluation integrity. These are useful
pipeline properties, not evidence that training time or model accuracy has
already improved. Training efficiency should be measured with fixed dataset,
hardware, and validation splits.

## 6. Algorithms used

- **Learned control:** a dense KITTI-feature MLP and an optional multimodal CNN
  plus pointwise MLP fusion network. The latter is a regression model, not a
  route planner.
- **Object detection:** pretrained YOLOv8 Nano through Ultralytics, run in a
  worker thread with a one-frame input queue.
- **Emergency obstacle distance:** ego-relative geometry and oriented
  bounding-box extents produce a 3D clearance estimate for front/front-side
  actors; actors wholly behind the ego vehicle are ignored for this failsafe.
- **Navigation:** Dynamic Physarum conductivity adaptation on a road graph,
  with Kirchhoff pressure/flux updates and degree-2 chain contraction.
- **Route tracking:** a speed-dependent lookahead controller combining
  Pure-Pursuit-style target selection and Stanley-style heading/cross-track
  correction, plus longitudinal speed regulation and off-route checks.
- **Sensor alignment:** synchronous CARLA frame matching through per-sensor
  queues; it is a synchronization strategy, not a learned algorithm.

## 7. Stopping-distance analysis

The implemented emergency rule uses fixed clearance thresholds: brake
activation at 5 m and release at 6 m. It does **not** calculate stopping
distance from current speed or measured deceleration. Its nearest-obstacle
distance is a geometric clearance based on ego-frame forward/lateral
separation and vehicle bounding-box extents.

For comparison, a simplified constant-deceleration stopping model is:

```text
d_brake = v^2 / (2*a)
d_total = v*tau + v^2 / (2*a)
```

Here `v` is speed in m/s, `a` is positive braking deceleration in m/s^2, and
`tau` is perception/control/actuation delay in seconds. On a level surface, an
idealized friction-limited model might use `a = mu*g`; actual CARLA braking
depends on vehicle physics, tires, road, and control response.

Illustration only, with assumed `a = 4 m/s^2` and `tau = 0.1 s`:

| Speed | Idealized total stopping distance |
| --- | ---: |
| 15 km/h | 2.59 m |
| 25 km/h | 6.72 m |
| 50 km/h | 25.50 m |

Thus a 5 m trigger is not by itself a stopping-distance guarantee at the
default 25 km/h target under these illustrative assumptions. The local rule is
a reactive failsafe, not a validated braking envelope. The route follower
separately begins a destination speed ramp inside 20 m and applies full brake
in its arrival zone; stop signs invoke a 2 s hold after detection within 12 m.

## 8. Route following and edge steering

When both local-model and navigation steering are active in blend mode, the
client computes:

```text
steer_t = clamp(0.25*steer_model_t + 0.75*steer_nav_t, -1, 1)
```

The local follower's target lookahead is:

```text
lookahead_m = clamp(0.35 * speed_kmh, 3.5, 8.5)
```

The speed is in km/h and the coefficient is the implementation's
configured empirical mapping. Steering uses
heading and cross-track error, then smooths the command:

```text
steer_target = clamp(heading_error_degrees / 30
                     - 0.07 * cross_track_error_meters, -1, 1)
steer_t = clamp(0.70 * steer_(t-1) + 0.30 * steer_target, -1, 1)
```

The follower searches at most 25 points to update the closest waypoint, but
its subsequent forward lookahead scan can inspect the rest of the route. For
a route with `R` waypoints, one step is `O(R)` in the worst case and
`O(25 + q)` when the lookahead scan examines only `q` points. It uses
`O(1)` additional state beyond its stored route, which is `O(R)`.

## 9. Dynamic Physarum route solver

Let `G=(V,E)` be the road graph. Degree-2 chains are contracted into a
topological graph `G'=(V',E')`, retaining each chain's geometry and physical
length. Let `D_e` be edge conductivity, `L_e` physical chain length, and
`P_e >= 1` an obstacle penalty. Effective length and conductance are:

```text
L_eff_e = L_e * P_e
C_e = D_e / L_eff_e
```

For node pressures `p`, the grounded Kirchhoff system is:

```text
For each node u:
    sum over incident edges (u,v): C_(u,v) * (p_u - p_v) = b_u
```

Here `b` injects flow at the start and removes it at the destination. Edge
flux and iterative conductivity update are:

```text
Q_e = C_e * (p_u - p_v)
D_e_next = max(D_min,
               max(0, 1 - gamma*dt) * D_e_current
               + dt * abs(Q_e)^mu)
```

The implementation defaults to `mu=1.15`, `gamma=1`,
`dt=0.5`, and `D_min=1e-7`. It allows 45 cold-start
iterations and normally 25 warm-start iterations; an environment change can
restore the cold-start iteration ceiling. It may stop earlier after at least
eight iterations when the maximum conductivity change is below `1e-4`.
Warm starts blend the prior conductivity state with an exploration floor and
the initial conductivity.

### 9.1 Complexity

Let `n=|V'|`, `m=|E'|`, `T` be the number of solver iterations,
`O_b` the number of obstacles, and `|E|` the number of original road
segments.

- Graph loading and degree-2 chain contraction take `O(|V| + |E|)` time and
  `O(|V| + |E|)` graph/chain storage.
- Coordinate snapping and nearest reachable destination selection scan nodes,
  costing `O(|V|)` each. Connected-component traversal costs
  `O(|V| + |E|)`.
- Obstacle penalty checks are `O(O_b * |E|)` in the worst case before
  bounding-box pruning; a large number of intersecting obstacles can dominate
  preprocessing.
- Each Physarum iteration builds and solves a grounded Laplacian system and
  updates edge flux/conductivity. Dense solve mode is `O(n^3)` time and
  `O(n^2)` memory per iteration. The implementation uses dense NumPy solves
  for small reduced systems and SciPy sparse direct solves when there are more
  than 48 free pressure unknowns. Sparse direct cost depends on matrix fill-in;
  its worst case can approach dense complexity.
- Thus a conservative dense upper bound for the iterative core is
  `O(T*n^3 + T*m)` time and `O(n^2 + m)` working memory. In sparse mode, replace
  `n^3` with the factorization cost `F(n,m)`, which depends on topology and
  ordering; do not assume it is linear.
- Flux-guided path extraction and geometry reconstruction add graph/route
  traversal cost, plus neighbor sorting. With high-degree nodes and list
  operations, the implementation's path extraction can exceed a simple
  `O(n + m)` traversal in the worst case.

Degree-2 contraction reduces solver dimension when long road chains dominate
the raw graph. It does not guarantee a particular speedup: maps with many
intersections have a larger `V'`, and sparse factorization fill-in can be
substantial.

The Node 2 material supplied with the request reports Town04 shrinking from
15,349 road nodes to 411 terminal nodes and 714 macro-edges, and solve times
of approximately 17–36 ms. Treat these numbers as reported reference results:
they have not been independently measured under this Node 1 checkout,
specified hardware, or a controlled benchmark.

## 10. End-to-end best and worst cases

### Favorable / best case

The favorable path has a valid Town04 cache, origin and destination in the
same connected component, a previously initialized graph, few obstacles,
stable sensor frames, a warm solver state, early numerical convergence, and a
reachable low-latency Node 2. In that case:

1. Node 1 extracts fixed-size feature tensors and runs a bounded-shape model.
2. Node 2 solves on the reduced graph and returns route-step values.
3. Node 1 blends guidance and local steering and continues local safety checks.

At the solver level, an identical start and destination takes the constant-time
success branch. For a nontrivial route, low iteration count and a small reduced
graph are the favorable numerical case.

Complexity is still that of the active operators above; warm starts and chain
contraction reduce likely work but do not change worst-case bounds.

### Adverse / worst case

The adverse path includes a cold start or changed obstacle field, failure to
converge before the iteration ceiling, a large/dense reduced graph, many
obstacles intersecting many chains, and poor sparse-matrix fill-in. The solver
then approaches its maximum iteration count and dense worst-case solve cost.
No finite wall-time bound follows from the iteration cap alone.

At the system level, Node 2 unavailability or latency beyond the configured
step timeout triggers Node 1's local follower. This preserves a control path
only when Node 1 has a usable active route. A missing cache, disconnected
origin/destination, invalid route response, sensor-frame timeout, model-load
failure, or CARLA failure can still prevent normal operation. In particular,
the sensor rig raises a timeout when a synchronized sensor frame does not
arrive; the report does not treat stale or absent sensor data as a valid
best-effort substitute.

The worst compute cost for Node 1 also includes object detection `T_Y`, local
actor clearance evaluation `O(A)` for `A` candidate actors, sensor decoding
`O(H*W + N_lidar + N_radar)`, and rendering/logging if enabled. Network delay
is not asymptotically bounded by the local code; the step timeout bounds how
long the client waits before choosing the local fallback, subject to runtime
scheduling.

## 11. Summary and limits

The architecture separates learned vehicle control and immediate safety
checks from road-level route planning. The two learned models have fixed input
shapes and predictable arithmetic counts, while route-planning cost is
dominated by the reduced graph's Kirchhoff solves and their factorization.
Contraction and warm starts improve expected solver work; local route following
limits reliance on continuous connectivity.

These are structural properties, not evidence of collision avoidance,
generalization, route optimality, or hard real-time operation. Scientifically
valid performance claims require repeatable CARLA scenarios, stated hardware
and versions, raw run logs, and baseline comparisons using identical
conditions.

## Implementation references

- [KITTI-feature model](../kritty_motion_controller.py)
- [Multimodal model](../fused_control_model.py)
- [Synchronized sensor rig](../fused_carla_sensors.py)
- [Runtime sensor/model integration and local safety](../live_demo.py)
- [Dynamic Physarum solver](../navigation/physarum_solver.py)
- [Road-cache router](../navigation/offline_router.py)
- [Local route follower](../navigation/route_follower.py)
- [Node 1 edge client](../navigation/edge_client.py)
- [Fusion dataset and model tests](../tests/test_fused_control_model.py)
