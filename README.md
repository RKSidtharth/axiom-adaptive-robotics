# AXIOM | Adaptive Robotics

**Can a robot learn how its own arm moves, then keep working when a joint seizes?** AXIOM investigates that question in MuJoCo. It probes unfamiliar arms, estimates their mechanical properties and compares future motions before choosing each command.

[Quick start](#quick-start) · [Adaptive experiment](docs/adaptive.md) · [Trial data](reports/integrated.csv) · [Technical design](docs/design.md) · [Project status](PROJECT_STATUS.md)

![Recorded simulation of a seven-joint arm probing its links, isolating a seized joint and replanning toward the amber target](reports/adaptive-demo.gif)

*Recorded simulation, seed 1000. Joint 3 locks after the first reaching command. Cyan shows the predicted pose chosen by the planner. Purple shows alternatives. The red disk marks a region the tool should avoid.*

## Quick start

**Watch without installing Python.** Download [AXIOM-Replay.html](reports/AXIOM-Replay.html) using GitHub’s download button. Open it locally in a WebGL-capable browser to explore nine recorded scenes. Drag to orbit, scroll to zoom and scrub the timeline.

**Run live simulations.** On Linux x86-64, install Python 3.12 with venv support or use [uv](https://docs.astral.sh/uv/). From the repository root, run the launcher.

```bash
bash Launch-AXIOM.sh
```

The launcher sets up a virtual environment, installs CPU dependencies and opens the [3D studio](http://127.0.0.1:8080/studio). If port 8080 is occupied, use the URL printed in the terminal. Initial installation requires internet access. No robot, GPU or camera is required. Stop the server with Ctrl+C.

In **Adaptive lab**, run the default seven-joint arm. Set **Lock joint** to **None** and run the same seed again. Compare the two paths and the predicted work. Change the seed to generate a new body and target.

## How the arm adapts

1. **Discover the body.** The arm tests each joint and then moves several together. It estimates link lengths, masses, damping and servo gains from simulated motion, torque and tool position.
2. **Isolate damage.** The controller compares measured and predicted torque. Two consecutive discrepancies with negligible motion trigger a fault. The planner holds the affected joint fixed in future predictions.
3. **Plan the next move.** A graph policy proposes actions. Three dynamics models evaluate 96 candidate sequences over a 480 ms horizon. The controller executes one 80 ms command, reads the sensors and plans again.

![Adaptive Lab showing predicted arm poses and the estimated mechanical properties of each joint](reports/adaptive.png)

## What changed when a joint failed?

The study used **30 matched body and target pairs** across 3-, 5- and 7-joint planar arms. Each pair ran under four conditions. Success required reaching within 35 mm of the goal in 60 decisions without entering the exclusion disk.

| Controller | Reached | Zone entries | Mean next-step tool error |
|---|---:|---:|---:|
| Healthy arm with planning | 30/30 | 0 | 1.62 mm |
| Seized joint, neural proposal with masking | 6/30 | 17 | — |
| Seized joint, planner ignores diagnosis | 26/30 | 0 | 14.70 mm |
| Seized joint, planner uses diagnosis | **27/30** | **0** | **3.98 mm** |

The integrated controller identified the correct joint in all 30 damaged trials. Accounting for the seized joint reduced mean prediction error by about 73%. The two planners differed by only one successful reach. A larger study is needed to establish how consistently diagnosis improves completion.

[Experiment protocol](docs/adaptive.md) · [Raw trials](reports/integrated.csv) · [Summary](reports/integrated.json)

## Other experiments

- **Cross-embodiment transfer.** A separate spatial policy trained on 3- and 4-joint arms reached 49/50, 46/50 and 45/50 fresh targets on 5-, 6- and 7-joint arms. These trials used gravity compensation. [Spatial study](docs/studio.md)
- **Learning and control.** Compare behavior cloning, PPO, SAC and a damped Jacobian expert. The planar study includes a graph ablation and a ten-demonstration adaptation experiment. [Research report](docs/research.md)
- **Contact and locomotion.** Explore pushing, tool-tip obstacle avoidance, a rover-mounted arm and an optimized quadruped gait. In the gantry demonstration, a scripted sequence supplies stage goals and a trained network generates servo commands.

![Recorded friction grasp, lift and placement in MuJoCo](reports/gantry.gif)

## Reproduce the results

After the launcher has installed the environment, run these commands from the project root. The experiment command rewrites the integrated results files.

```bash
source .venv/bin/activate
python -m pytest -q
python -m axiom.integration_study
```

The [operator guide](docs/operations.md) covers checkpoints, datasets and local APIs. See the [Makefile](Makefile) for the longer training runs. Use a separate working copy when regenerating checkpoints. [Local verification](reports/verification.md) records the tests performed.

## Scope and limitations

AXIOM is a **simulation-only research prototype**. Adaptive lab assumes a known serial chain, parallel hinge axes, near-ideal sensors and a single seized drive. Its exclusion check covers the tool tip. Full-link collision safety, real motor behavior and physical deployment remain unvalidated. The neural reaching policies use inverse-kinematics demonstrations during training and run without an explicit inverse solver during inference.

## License

[Apache License 2.0](LICENSE). The bundled Three.js renderer is distributed under its [MIT license](axiom/THREE-LICENSE.txt).
