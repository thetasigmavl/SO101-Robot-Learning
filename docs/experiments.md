# Real-world ACT evaluation

## Task and setup

![Robot and camera layout](../assets/setup/experimental_setup.png)

The follower arm picks up a small box from the table and places it in a fixed basket. Demonstrations were collected with a leader arm. A front camera observes the workspace, and a wrist camera observes the gripper–object interaction. Both streams are captured at 640 × 480 with a nominal 30 Hz rate.

The training dataset, `so101_pick_basket_v2_retry1`, contains 50 episodes and 18,673 frames. Its metadata is preserved in [`dataset_info.json`](../configs/dataset_info.json). The ACT evaluation uses the 20,000-update checkpoint, an action chunk of 100, and no temporal ensembling.

## Conditions

![C0–C4 initial object positions and orientations](../assets/setup/object_pose_conditions.svg)

| ID | Horizontal displacement | Clockwise rotation | Trials |
|---|---:|---:|---:|
| C0 | 0 cm | 0° | 10 |
| C1 | −3 cm (left) | 0° | 10 |
| C2 | +3 cm (right) | 0° | 10 |
| C3 | 0 cm | 45° | 10 |
| C4 | 0 cm | 90° | 10 |

We varied the box's initial position or orientation while keeping the object, basket position, initial arm and gripper state, cameras, lighting, and background fixed. The five conditions measure sensitivity to the starting pose. We did not measure the distribution of poses in the training set.

Each trial is a separate LeRobot recording, identified as `C{condition}_ACT_{01..10}`. The recorded benchmark uses H.264 video, one episode per recording, a requested 40-second autonomous execution window, and Rerun visualization disabled. Its script did not specify `max_relative_target`; deployment settings are listed in [`benchmark.json`](../configs/benchmark.json).

## Scoring

- **Grasp success:** the object is held fully off the table for at least one second.
- **Task success:** autonomous basket placement and release, with the object remaining inside for at least two seconds within the 40-second task window.
- **Autonomous retries:** allowed within the same rollout; the condition remains the initial pose.
- **Manual intervention:** None reported in the 50 evaluation trials.

The experimenter scored grasp and task success for all 50 trials (1 = success, 0 = failure). These labels come from the trial records and have not been independently verified frame by frame. All 34 trials with a successful grasp also ended in a successful basket placement.

| Group | Successes / trials | Task success |
|---|---:|---:|
| Nominal, C0 | 10/10 | 100% |
| Position shifts, C1 + C2 | 15/20 | 75% |
| Rotations, C3 + C4 | 9/20 | 45% |
| All perturbed poses, C1–C4 | 24/40 | 60% |
| Overall | 34/50 | 68% |

The nominal-to-perturbed difference is 40 percentage points. The results characterize one checkpoint and ten repeated trials per condition; the Wilson intervals quantify trial-count uncertainty, not variation across training seeds.

## Failure patterns and retries

The experimenter's notes describe 16 failures. In nine trials the gripper closed without lifting the box. In four, the gripper approached the box off target. In the remaining three, a missed grasp displaced the box and later attempts were misaligned. We coded these three as `unknown` because several stages contributed to the failure.

Two successful trials illustrate recovery behavior:

- `C3_ACT_01`: an initial failed grasp followed by successful autonomous retries.
- `C4_ACT_03` started with the box rotated 90°. Contact with the gripper changed the box's orientation during repeated attempts. The robot eventually placed the box in the basket. The recorded completion time was 35 seconds.

[Watch the complete front recording of C4_ACT_03](../assets/videos/act_autonomous_retry.mp4).

## Timing and data availability

Success rate is the primary outcome. The 34 successful trials have reported wall-clock times (`timing_source = reported_wall_time`). The records do not specify the timing method or whether completion time includes the final two-second confirmation period (`completion_endpoint_status = unknown`). Elapsed times are missing for all 16 failed trials.

The repository includes [trial labels](../results/act/act_trials.csv), [summary statistics](../results/act/act_summary.csv), and [selected videos](../assets/videos/README.md). Full front and wrist recordings, episode metadata, and state and action trajectories are stored locally.

## Extending the benchmark

A matched ACT–DP evaluation is planned. We will use the same five starting poses and scoring rules for both policies, interleave trials across sessions, and record every attempt, including failures and interventions.
