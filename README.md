<div align="center">

# SO101 Robot Learning

### Real-world manipulation with ACT and Diffusion Policy

Dual-camera imitation learning on the **SO-ARM101 Pro**, from teleoperated demonstrations to physical robot evaluation.

[Experiments](docs/experiments.md) · [Reproduction](docs/reproduction.md) · [DP Analysis](docs/diffusion-analysis.md) · [Videos](assets/videos/README.md)

[![ACT pick and place, front and wrist views](assets/videos/act_nominal.gif)](assets/videos/act_nominal.mp4)

**50 demonstrations · 50 ACT evaluation trials · 2 camera views**

</div>

We trained ACT and Diffusion Policy with [LeRobot](https://github.com/huggingface/lerobot) on 50 demonstrations of a robot picking up a small box and placing it in a basket. We tested how the box's starting pose affected ACT's success rate and investigated why the retrained Diffusion Policy struggled to initiate the task.

## Real-world demonstrations

| ACT: front + wrist | ACT: overhead |
|:---:|:---:|
| [![ACT nominal](assets/videos/act_nominal.jpg)](assets/videos/act_nominal.mp4) | [![ACT overhead](assets/videos/act_overhead.jpg)](assets/videos/act_overhead.mp4) |
| Nominal pick and place, `C0_ACT_03` | Two pick-and-place cycles |
| **ACT: autonomous retries** | **DP: task-initiation difficulty** |
| [![ACT retries](assets/videos/act_autonomous_retry.jpg)](assets/videos/act_autonomous_retry.mp4) | [![DP initiation](assets/videos/dp_task_initiation.jpg)](assets/videos/dp_task_initiation.mp4) |
| Initial 90° rotation, `C4_ACT_03` | Retrained 80K checkpoint |

Click a preview to watch the rollout. In `C4_ACT_03`, contact with the gripper changed the box's orientation before a later grasp succeeded.

## ACT: object-pose evaluation

The 20K ACT checkpoint completed **34 of 50 trials (68%)** across five initial object poses. The basket, object, cameras, and task setup were held fixed. Each condition contains ten trials with a 40-second task window.

| Condition | Initial object pose | Task success |
|---|---|---:|
| C0 | Nominal position and orientation | **10/10 (100%)** |
| C1 | Left 3 cm | **6/10 (60%)** |
| C2 | Right 3 cm | **9/10 (90%)** |
| C3 | Clockwise 45°, nominal center | **7/10 (70%)** |
| C4 | Clockwise 90°, nominal center | **2/10 (20%)** |
| **Overall** | | **34/50 (68%)** |

![ACT success by condition](assets/figures/act_success_by_condition.png)

Performance is strongest at the nominal pose and drops most at 90° rotation. Conditions refer to the **initial pose**; autonomous retries within a trial are included. Error bars are 95% Wilson intervals over the ten trials in each condition.

[Protocol and failure analysis](docs/experiments.md) · [Per-trial results](results/act/act_trials.csv) · [Summary](results/act/act_summary.csv)

## Diffusion Policy: from offline fit to physical execution

Retraining reduced teacher-forced action MAE from **4.667 to 2.080** on three recorded demonstration episodes. The observed real-world rollouts still showed difficulty initiating the task, motivating an investigation of action horizons, denoising steps, and state/action trajectories.

| Checkpoint / inference setting | Action MAE ↓ | Mean replan time ↓ |
|---|---:|---:|
| Original 20K · H16 / A8 / DDPM10 | 4.667 | 135.9 ms |
| Retrained 80K · H16 / A8 / DDPM10 | **2.080** | 149.6 ms |
| Retrained 80K · H16 / A8 / DDPM100 | 2.399 | 1,526.2 ms |
| Retrained 80K · H32 / A24 / DDPM10 | 3.734 | 183.1 ms |
| Retrained 80K · H64 / A32 / DDPM10 | 5.269 | 161.1 ms |

H denotes the inference horizon and A the action chunk length. Both DP checkpoints were trained with H16. We evaluated all five settings offline on the same 1,241 frames from training episodes 0, 6, and 25 using an RTX 5070 Ti Laptop GPU. The hold-state baseline had an MAE of **2.1585** motor units. We report real-world success rates for ACT only.

![Diffusion Policy diagnostics](assets/figures/diffusion_diagnostics.png)

[Analysis and trajectory plots](docs/diffusion-analysis.md) · [Recorded results](results/diffusion/summary.csv)

## Setup and training

![Experimental setup: robot, front and wrist cameras, object, and target basket](assets/setup/experimental_setup.png)

The front camera observes the workspace; the wrist camera follows the gripper. The box starts beside the fixed target basket. [Initial-pose conditions](docs/experiments.md#conditions).

| Component | Configuration |
|---|---|
| Robot | SO-ARM101 Pro leader–follower setup |
| Observations | Front RGB + wrist RGB, 640 × 480; 6 joint/gripper states |
| Actions | 6 joint/gripper position targets |
| Demonstrations | 50 episodes, 18,673 frames, nominal 30 Hz |
| ACT | 20K updates, batch 4, action chunk 100, ResNet-18 |
| Original DP | 20K updates, batch 1, H16 / A8, 84 × 84 crop |
| Retrained DP | 80K updates, batch 4, H16 / A8, full images |
| Software | LeRobot; saved configurations and source-version records included |

We exported the [training configurations](configs/) from the checkpoints. See [Reproduction](docs/reproduction.md) for the environment, dataset and checkpoint layout, camera mapping, and deployment commands.

```bash
# Regenerate figures and verify the recorded results (no robot required).
python -m pip install -r requirements-analysis.txt
python scripts/analyze.py

# Preview an ACT training command in a configured LeRobot environment.
python scripts/run.py train --experiment act_20k \
  --dataset /path/to/so101_pick_basket_v2_retry1 \
  --output /path/to/new_training_run
```

Add `--run` to execute a generated training, collection, or deployment command.

## Repository

```text
configs/          Checkpoint exports, dataset metadata, evaluation conditions
scripts/          Training/recording launcher, DP diagnostics, result analysis
results/          ACT trial labels and DP frame-level diagnostic records
assets/           Figures and selected real-robot videos
docs/             Experimental protocol, reproduction, and DP analysis
```

## Future work

- Complete a matched ACT–DP generalization benchmark once DP task initiation is reliable.
- Evaluate multiple training seeds and interleave policy trials across sessions.
- Measure wall-clock control timing and test initial-state alignment and idle-action handling.
- Map the starting poses in the 50 training demonstrations and compare their coverage with C0–C4.
- Extend beyond initial object pose to lighting, backgrounds, and additional objects.

## References

The project uses the ACT and Diffusion Policy implementations provided by LeRobot. Its focus is real-robot integration and experimental evaluation.

- **ACT:** Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023. [Paper](https://arxiv.org/abs/2304.13705) · [Code](https://github.com/tonyzhaozh/act)
- **Diffusion Policy:** Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023. [Paper](https://arxiv.org/abs/2303.04137) · [Code](https://github.com/real-stanford/diffusion_policy)
- **LeRobot:** [huggingface/lerobot](https://github.com/huggingface/lerobot)
