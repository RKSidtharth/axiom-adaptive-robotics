# Phase acceptance ledger

This simulation research prototype runs on CPU. Each row describes what was exercised and where more validation is needed.

|Phase|Measured scope|Remaining work|
|---|---|---|
|0|Repository, CPU inspection, locked build, CLI, tests, logs|GPU profile and CI runner validation|
|1|MuJoCo reaching and visual replay, 2–7 hinges|Spatial benchmark added in docs/studio.md|
|2|Variable serial graphs and local import, dashboard inspector|Arbitrary trees, richer inertial and sensor metadata, editing|
|3|BC, MLP, PPO and SAC trained and scored|Long-horizon RL tuning and independent replications|
|4|One graph policy across three training arms|Temporal policy memory beyond last action and calibration|
|5|Held-out pairs, ten-episode updates, scratch and ablation|Full sample efficiency curves and stronger controls|
|6|Push, tip avoidance, visual gantry grasp and placement|Separate checkpoints, scripted task decomposition, fixed scene assumptions|
|7|Learned one-step candidate ranking and three-step GRU forecast|Long-horizon closed-loop model planning, uncertainty calibration|
|8|Payload and command attenuation experiments, bounded feedback|No reliable recovery gain from the simple estimator|
|9|Eight local browser panels, trial stream, job controls and CSV|3D studio supplied separately, limited job control, no browser robot uploads|
|10|Mock feed and shadow observer tested, optional ROS 2 subscriber written|ROS runtime, hardware calibration and all physical validation outstanding|
|11|Optional mobile arm, gait search, recurrent dynamics, command parsing and replay gate exercised|No general VLA, end-to-end mobile manipulation or broad cross-task transfer|

Do not connect this software to actuator drivers. The next engineering milestone is testing the read-only adapter on recorded ROS 2 JointState streams and validating timing, ordering and disconnect behavior. Research priority is a held-out validation family with multiple lengths per joint count before choosing any new adaptation algorithm.

## Integrated simulation update

The Adaptive lab adds active planar identification, isolated drive seizure and replanning with a learned ensemble. See docs/adaptive.md, reports/integrated.csv, reports/verification.md and reports/adaptive-browser.txt. These tests are separate from the older planar and spatial benchmarks. Hardware remains outside scope.
