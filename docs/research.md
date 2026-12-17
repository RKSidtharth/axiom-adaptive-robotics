# Transfer of planar reaching across serial manipulators

## Abstract

A small graph policy trained on 2, 3 and 4 hinges reached 70% of targets on each of two unseen joint counts. It outperformed a graph-free pooled network in this run. The conventional Jacobian controller had higher aggregate success and lower compute time. A ten-episode fine-tuning treatment reduced success relative to frozen inference.

## Motivation and related work

Variable action counts complicate reuse of a fixed-output controller. We ask whether shared token decoding plus serial connectivity can transfer arm control to a new number of joints. We use attention [1] for interaction between joints, PPO [2] as an on-policy control comparison, and SAC [3] as an exploratory off-policy baseline. These experiments do not replicate the papers' benchmark suites.

## Protocol

Each planar arm spans 650 mm at extension. The generator assigns increasing lengths from 0.87 to 1.13 times the mean. The goal is the tip of a random configuration drawn uniformly per hinge from ±1.25 radians. Initial angles are independent draws within ±0.9 radians. A trial stops at the first post-step tip error below 35 mm or after 60 decisions at 80 ms each. There is no hold-time requirement. The same seed produces the same trial across controllers on one arm. Seeds do not guarantee identical spatial targets between arms.

The expert collected 180 episodes per trained design, seeds 0–179, with a 40-decision collection horizon. All transitions, including unsuccessful ones, were retained. The shared policy sampled designs in rotation for 1,800 AdamW updates of 96 examples each. The flat ablation retains joint tokenization, pooling and parameter sharing but drops message passing and attention together. It cannot identify their separate causal effects. The independent 3-joint MLP used only that body's data. Model seed 42. For each new body the adaptation and scratch groups used the same ten expert episodes (500–509), 120 updates and identical minibatch draws. The pretrained group has substantial extra prior experience.

## Main trial counts

Each entry is the count of successes out of 30 trials on seeds 1000–1029. A dash denotes an untested combination. Per-trial errors, times and Wilson intervals appear in reports/benchmark.csv and benchmark.json. Error is the final error over all trials. Latency is the median of within-trial median decision times, excluding physics. This is a host measurement, not a real-time guarantee.

|Hinges|Shared|IK|Random|Flat|Single|Adapt|Scratch|
|---|---:|---:|---:|---:|---:|---:|---:|
|2|30|30|5|15|–|–|–|
|3|27|30|6|18|15|–|–|
|4|23|28|3|17|–|–|–|
|5|21|28|2|12|–|14|7|
|6|21|29|6|9|–|17|8|

The trained aggregate reached the 90% aspiration, with the four-joint arm below it. The inference function calls no inverse solver. Position geometry and privileged simulated joint state remain available. The ablation supports further study of topology, but widths alone do not equalize compute. No independent test of decoder sharing alone was performed. The few-shot comparison supports an advantage over scratch at one budget. It cannot establish a 50% experience reduction. Overfitting and optimizer drift are possible explanations for the observed loss against zero-shot control.

## Secondary studies

* PPO used no demonstrations. Its 7,680 training transitions yielded 16, 10 and 4 successes on the three trained arms. A separate 3,000-step SAC run reached 13/30 on three hinges. Deterministic three-action chunk prediction with first-action replanning produced 12, 12 and 10 successes. These budgets differ and do not support an algorithm ranking.
* On three hinges the direct, compensated and predictive controllers respectively reached 27/23/29 goals at nominal settings, 25/24/29 with 0.8 kg additional tip load and 9/9/26 under a 0.24 command multiplier. The latter simulates command attenuation, not a broken motor. Planning helped on this fixed sample. The scalar response estimator showed no consistent gain. Disagreement is an uncalibrated penalty.
* A separate GRU trained on three-joint expert windows predicted cumulative tip motion conditioned on the actual three actions. Across 783 overlapping windows from BC rollouts on seeds 3000–3029, mean displacement errors at steps 1/2/3 were 12.1/23.2/34.7 mm, versus 25.1/50.0/73.8 mm for a stationary forecast. This is a predictive test, not a second closed-loop planner.
* Three paired training seeds (14, 25, 36), 900 updates each, were evaluated on changed lengths with a 0.3 kg payload and 0.62 command multiplier. Fixed training achieved 25/60 and 26/60 on five and six hinges. Randomized training achieved 21/60 and 16/60. Targets repeat across training seeds. Treat counts as descriptive, not 60 independent draws. Training variations and deployment shifts differ, and broader training may need more updates.
* The initial pushing approach displaced the box sideways. Both the original and revised direct trials scored 0/30. The final system starts behind the box, uses measured box coordinates and an incremental waypoint, and fine-tunes on 40 task demonstrations mixed with reaching replay. Both BC and IK hit the 35 mm box-center tolerance on all 30 new seeds (2000–2029). Changed start, waypoint, data and seeds prevent attributing the gain solely to learning. Tip-only obstacle avoidance succeeded 26/30. Links have contact disabled, so this says nothing about full-arm clearance.
* A separate four-slide gantry reached 10/10 placements on seeds 100–109 after 14 scripted demonstrations. The red cube must rise above 100 mm and finish within 25 mm of its destination. The detector uses a single initial overhead RGB frame. The known table, object dimensions, y-coordinate and destination are part of the setup. No visual tracking after grasp. The gantry uses a serial attention prior as an approximation despite branched fingers. The task sequencer is scripted and the model weights differ from the reaching checkpoint.
* Optional probes in extensions.json include a four-wheel base moving 0.526 m with 0.136 m estimated local arm error and an eight-joint gait search scoring 0.633 m forward minus lateral penalty on the optimization scene. Neither was tested for generalization. Replay updating for seven hinges changed 12-trial scores from [12,10,10,6] to [12,8,8,6] for 2/3/4/7 hinges. The gate rejected that candidate. The old checkpoint remained intact.

## Limitations and next experiment

There is one canonical body per joint count in the primary benchmark. No separate hyperparameter validation family was used. Repeated inspection of this benchmark makes it unsuitable as a fresh blind test in future iterations. Reserve new parameter distributions before selecting configurations. Test five independent runs per budget, match total expert interactions, compare learning curves at multiple budgets, score sustained success and full-link collision rates, and introduce a separately calibrated failure detector before any hardware research.

## References

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
2. Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
3. Haarnoja et al. (2018), [Soft Actor-Critic](https://arxiv.org/abs/1801.01290).
