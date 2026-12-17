# Simulation release • experiment notes

## Spatial reaching

The standard dashboard runs the original planar experiment. The studio uses a separate gravity-compensated arm with alternating Z/Y hinge axes and a 0.55 m base height. The solver uses the simulated end-effector position, joint positions, velocities, joint axes and target. The gravity compensation is a simulator feature, so changing gravity on that arm may have little effect. Only the tip has physical contact. First hit within 35 mm by 60 actions counts as success. Holding, self-collision and full-body clearance are outside this benchmark.

The original spatial model trained on 160 expert episodes per 3- and 4-joint arm, reaching 3/20, 6/20 and 3/20 goals for 3, 4 and 5 joints on seeds 4200–4219. See spatial.csv. The revised model uses per-joint tangential, radial and axial target projections derived from forward geometry. It includes a Jacobian-transpose-like feature. It calls no inverse solver during inference. Training uses an IK expert both for initial labels and corrective examples on learner trajectories. The 250 initial episodes per training body use seeds 0–249 and 250 corrective episodes use seeds 500–749. Samples within 90 mm of the goal receive triple weight. A six-step collection cycle executes five student actions and one expert action. The projected checkpoint requires refine.encode and is loaded by worlds.simulate, not the ordinary planar CLI evaluation.

On seeds 6100–6129 the new model reached 30/30 goals for each of 3, 4 and 5 joints. IK reached 30, 30 and 29. See projected.csv. An additional rollout through the studio generator used 50 fresh targets per design (7200–7249). See audit.json.

|Hinges|Training exposure|First hits|
|---|---|---|
|3|Trained|50/50|
|4|Trained|50/50|
|5|Held out|49/50|
|6|Held out|46/50|
|7|Held out|45/50|

These are limited simulation results from one trained model with overlapping target seeds across bodies. All designs share the same generator. The change in target samples, input features and training data prevents attributing improvements to a single cause. The results establish neither universal transfer nor superiority over IK.

## Recovery and contact

The studio fault experiment activates the fault after two decisions. A low response to recent commands triggers the one-step ensemble planner on the three-hinge arm. In 20 trials each on seeds 5100–5119, direct versus adaptive success was 18/18 nominal, 5/16 for drive attenuation, 13/13 for friction and 8/8 for a heavily damped first joint with zero commanded increment. Each number is a count out of 20. There is no reliable recovery from a blocked joint. Dropout injects a synthetic expired timestamp and halts the trial. See faults.json. The earlier planning.csv experiment used an always-on planner with attenuation throughout the episode.

The push controller uses a separate fine-tuned network. Avoidance uses geometric waypoints. The gantry uses a scripted stage sequence and learned actuator commands. The rover has a prescribed base speed with a learned arm. Quadruped motion uses a fixed gait selected by cross-entropy search. Neither locomotion probe demonstrates general autonomous navigation. The studio has no hardware control mode.

## Reproduction

Run `make studio-experiments` in an activated environment from a disposable copy to rerun spatial training, evaluation, recovery and the recorded viewer export. It uses the packaged planar, gantry, dynamics and pushing checkpoints. The exported HTML includes Three.js r160 under its bundled MIT license. HTTP GET /studio loads the live viewer. WebSocket /api/v1/physics accepts allowlisted task and environment parameters. Each step message advances one decision. State packets contain MuJoCo geometry poses, target, commands and measured state. Wall time depends on server and browser speed.

The browser checks in tests/studio_browser.py require the server on port 8090, Playwright and Chromium. The supplied run used headless Chromium with software rendering. The simulation was tested in an isolated Linux CPU workspace, not on the recipient's laptop. Live launch, CPU tests and browser logs are in reports.
