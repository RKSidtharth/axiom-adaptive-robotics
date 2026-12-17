# Operator guide

## Install and reproduce

Use the README commands on a machine with Python 3.12. The dependency lock targets Linux x86-64 and the CPU PyTorch index. For the tested two-stage alternative install torch==2.8.0+cpu from https://download.pytorch.org/whl/cpu first, then install the remaining pinned packages from PyPI. The clean environment passed pip check, doctor and 23 tests. Two third-party deprecation warnings appear in the test log. Docker and hosted CI files are supplied but untested. Compose assumes Linux host networking.

Use the project root as working directory. CLI --robot accepts 2–7 and --seed selects a simulated trial. Training defaults are defined in train.py and ppo.py. Reproduce the data in dependency order with the Makefile. Numerical timing and optimization trajectories may differ by platform. Use fresh output directories by extracting another copy. Check file integrity with sha256sum -c SHA256SUMS.

The browser test requires Playwright and a local Chromium executable. Run the API via python -m uvicorn axiom.api:app --port 8090 and set CHROME to the binary path before running python tests/browser.py. This test starts and stops a disposable training process. The main dashboard normally uses 8080. If a view reports no connection, check the port and run from the repository root. For headless rendering set MUJOCO_GL=egl before Python starts. A missing graphics driver affects the camera demo. Low-dimensional training requires no rendered frames.

## Data and model cards

* datasets/ik_v1_N.npz contains x and y observations (before and after), actions a, integer episode seeds, zero-based step t and per-step success. The sample time is t × 0.08 s. Counts for 2/3/4 hinges are 2,073/2,240/2,134. The source is simulated DLS demonstrations, no human data. Test episodes are excluded. Never mix observations from a different action schema.
* push_v1.npz stores state-action pairs for incremental push waypoints. gantry_v1.npz contains 14 sequences of 137 state-action pairs at 60 ms intervals. Its tokens use a four-way slide identity, position, velocity, scaled tracking error, stage and eight zeros. Images are rendered during evaluation and are not part of that training dataset.
* Policy loader version 1 supports shared, flat, single (only n=3), PPO and push (use the push module for its task context). Other weights have dedicated constructors in cell, instruction, sequence, planning and baselines. These models are simulation research artifacts. Do not deploy them to machines or use them to infer actuator ratings. Updating the task or solver changes the data distribution.
* reports contains JSONL optimization records, CSV rows, JSON summaries and recorded traces. episode_N contains world points, angles, goal, normalized action, time and tip error. Dashboard images and the GIF are recordings. The browser streams fresh state.
* Local morphology inspection accepts a YAML mapping with lengths in metres and optional payload in kg, or a trusted MJCF or expanded URDF file via axiom inspect --file PATH. The URDF reader needs a serial revolute chain, explicit unit axes and finite limit pairs. Only metadata inspection is supported for imported XML. Missing fields may be null. MuJoCo may derive model properties from geometry. The importer does not guarantee hardware suitability.

## Local API

FastAPI serves interactive HTTP docs at /docs. Under /api/v1 use GET /robots/{n}/morphology, /training/jobs, /benchmarks and /export/{name}. POST /training/start and /training/stop require X-Axiom set to local. The allowlisted subprocess only fits the shared imitation architecture. Only one training job per server process. Stop it before closing the server. No authentication or remote use is intended. Never expose the port externally.

The WebSocket /api/v1/stream accepts n, seed, mode (direct, plan, adaptive or live) and fault (none, noise, delay, dropout, weak or payload). Each connection starts its own trial. Closing it stops that trial. The frame includes projected points, q, commands, elapsed simulated time, error, measured compute, attention, termination state and optional candidate predictions. Delay and dropout deliberately inject a stop event. They do not emulate a transport stack.

## Read-only hardware boundary

Run axiom shadow for a mock MuJoCo input. The guard latches stops on malformed values, stale or nonmonotonic time, watchdog expiry, excessive velocity, out-of-range actions and unsafe position proposals. It does not control power. The simulated thresholds are not validated hardware limits.

The optional Python entry point axiom.shadow.ros subscribes to /joint_states and logs proposed targets only. It requires rclpy and sensor_msgs, which were unavailable here. Test first in a separate ROS domain with recorded messages. Expect j0, j1, j2 in order, SI radians, synchronized timestamps and valid velocity fields. The observer assumes the generated three-link geometry and a fixed synthetic goal. Restart after investigating any latch. No actuator publisher, ros2_control driver, ONNX export or physical commissioning is provided.

Before considering real integration, independently measure link frames, zero offsets, axis signs, sensor units, timestamp drift and end-effector geometry. Compare predicted poses against independent measurements over the workspace. Validate rated travel, load and speed envelopes from manufacturer data. Require independent hardware safety engineering, physical interlocks, emergency stopping and qualified commissioning. Software tests cannot establish safe hardware operation.
