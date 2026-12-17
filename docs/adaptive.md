# Adaptive lab • probe, detect, replan

The default demo is a seven-joint virtual arm, seed 1000. Watch the identification sweep, then the third drive seizes on the second reaching decision. The torque discrepancy triggers an alarm. The controller stops commanding J3 and tries to reach the amber target with the remaining six drives. Pause or scrub the timeline to inspect the three future configurations. Cyan is the selected predicted pose. Lavender shows two alternatives. A short amber line traces the selected tool forecast. Red is a virtual tool exclusion disk.

Open the live studio via Launch-AXIOM.sh to change the joint count (2–7), trial seed or seized joint. Select None to compare against healthy operation. Changing the seed changes geometry, actuator characteristics, start and target. The standalone HTML recording only replays the captured run. All operation is simulation-only.

## What the controller knows

The joint count, order, parallel vertical axes, base frame, SI units, tool mass, capsule radius, rotor inertia, common travel and command limits, and position servo family are given. The controller receives encoder position, velocity, acceleration, torque, target commands and noisy tip observations. The simulator alone knows actual lengths, masses, damping, servo gains and the injected fault. Actual geometry is sent to the renderer. The controller uses its own estimate. This is parameter identification for a known family and does not infer arbitrary topology.

## Discovery

The simulator randomizes lengths within 76–124% of 650/N mm, individual masses, damping and proportional gains. The probe sequence uses positive and negative pulses on each axis followed by mixed excitation, totaling 4N+10 actions at 80 ms. A linear fit recovers lengths from cumulative joint angles and measured XY position. Tip noise is Gaussian with 0.01 mm standard deviation per axis. The other virtual sensors are ideal. Repeated inverse dynamics calculations on surrogate models give an inertial regressor for capsule masses and viscous damping. A separate servo regression estimates proportional and velocity gains. The torque calculations include known rotor inertia. Singular geometry, excessive fit residual or nonpositive mass or gain can stop the trial. Results depend heavily on ideal sensing and the assumed mechanical model.

## Damage and prediction

The selected motor is disconnected after one reach action and the joint receives extremely high damping to simulate seizure. A monitor checks commanded versus measured torque and movement. Two consecutive discrepancies above 0.18 Nm with motion under 0.0005 rad latch that joint out. The fault label shown on screen is for evaluation only. No detector is guaranteed to diagnose a joint when it receives no excitation. A disabled joint is held fixed in forecasts and receives zero normalized increment thereafter.

The previous shared neural checkpoint supplies an action proposal using the identified geometry. Three regularized linear models learned from different subsets of the probe data predict joint increments and velocities. At every planning step two rounds of 48 six-action sequences are scored. Each round retains seven elites. The score weighs progress, final distance, model disagreement, smoothness, approximate absolute servo work, joint travel and proximity to the tool exclusion disk. The controller executes only the first action and replans. The horizon is 480 ms. Predictions are approximate. Estimated work is a mechanical proxy and excludes electrical losses. The disk is checked along the chord between tool samples, without full-link collision testing. A trial stops when the tool enters the disk, comes within 35 mm of its goal or exhausts 60 reaching decisions. A goal reachable before damage may become unreachable after a seizure.

## Paired simulation experiment

Run `python -m axiom.integration_study` from the repository root with the installed environment. See reports/integrated.csv for all 120 trials and reports/integrated.json for summaries. For 3, 5 and 7 joints we used seeds 8600–8609. Within each design and seed all variants have matching mechanics, probes and goals. The damaged joint rotates across trials. The healthy and damaged variants share goals, so the 120 trials represent 30 body/goal pairs.

|Condition|Reached|Zone entries|Mean one-step tool error|
|---|---:|---:|---:|
|Healthy with planning|30/30|0|1.62 mm|
|Damage, neural proposal plus joint masking|6/30|17|No forecast|
|Damage, planner ignoring diagnosis|26/30|0|14.70 mm|
|Damage, planner using diagnosis|27/30|0|3.98 mm|

The full system identified the correct joint in 30/30 damaged trials, on average 2.07 commanded samples after onset including the first affected sample. No false alarms appeared in healthy trials. Three full-system trials timed out. Across the 30 distinct bodies, average absolute length error was 0.022 mm and capsule mass error was 0.94 g. Error averages weight trials equally. The comparison against the neural proposal also changes obstacle awareness. The two planners differ by one success, insufficient to establish a general recovery advantage. The measured forecast error fell by about 73%. Results do not establish physical safety or robustness to different failure modes.
