# Real-world ACT evaluation

## Task and setup

The follower arm picks up a small box from the table and places it in a fixed basket. Demonstrations were collected with a leader arm. A front camera observes the workspace, and a wrist camera observes the gripper–object interaction. Both streams are captured at 640 × 480 with a nominal 30 Hz rate.

The training dataset, `so101_pick_basket_v2_retry1`, contains 50 episodes and 18,673 frames. Its metadata is preserved in [`dataset_info.json`](../configs/dataset_info.json). The ACT evaluation uses the 20,000-update checkpoint, an action chunk of 100, and no temporal ensembling.

## Conditions

| ID | Horizontal displacement | Clockwise rotation | Trials |
|---|---:|---:|---:|
| C0 | 0 cm | 0° | 10 |
| C1 | −3 cm (left) | 0° | 10 |
| C2 | +3 cm (right) | 0° | 10 |
| C3 | 0 cm | 45° | 10 |
| C4 | 0 cm | 90° | 10 |

Position and rotation describe the initial object pose. Object identity, basket position, initial arm/gripper state, camera placement, lighting, and table background are held fixed under the protocol. The support of the training pose distribution has not been measured, so these conditions characterize pose sensitivity rather than a verified out-of-distribution split.

Each trial is a separate LeRobot recording, identified as `C{condition}_ACT_{01..10}`. The recorded benchmark uses H.264 video, one episode per recording, a requested 40-second autonomous execution window, and Rerun visualization disabled. Its script did not specify `max_relative_target`; deployment settings are listed in [`benchmark.json`](../configs/benchmark.json).

## Scoring

- **Grasp success:** the object is held fully off the table for at least one second.
- **Task success:** autonomous basket placement and release, with the object remaining inside for at least two seconds within the 40-second task window.
- **Autonomous retries:** allowed within the same rollout; the condition remains the initial pose.
- **Manual intervention:** none in the 50 submitted formal trials, confirmed by the experimenter.

The experimenter supplied all 50 binary outcome labels and confirmed that the trials ran normally. All 50 are included: 34 grasp successes and 34 task successes. The submitted set contains no successful grasp followed by a labeled transport or placement failure.

| Group | Successes / trials | Task success |
|---|---:|---:|
| Nominal, C0 | 10/10 | 100% |
| Position shifts, C1 + C2 | 15/20 | 75% |
| Rotations, C3 + C4 | 9/20 | 45% |
| All perturbed poses, C1–C4 | 24/40 | 60% |
| Overall | 34/50 | 68% |

The nominal-to-perturbed difference is 40 percentage points. The results characterize one checkpoint and ten repeated trials per condition; the Wilson intervals quantify trial-count uncertainty, not variation across training seeds.

## Failure patterns and retries

Of the 16 failed trials, the notes describe nine cases in which the gripper closed without lifting the object, four approach-alignment failures, and three multistage failures involving a missed grasp, object displacement, and subsequent misalignment. The latter retain `unknown` as their primary failure code because the notes do not identify a single primary cause.

Two successful trials illustrate recovery behavior:

- `C3_ACT_01`: an initial failed grasp followed by successful autonomous retries.
- `C4_ACT_03`: repeated attempts move and reorient the object before successful placement. The experimenter confirmed that the robot caused the pose change. This is a success from a 90° initial pose, with a reported completion time of 35 seconds.

[Watch the complete front recording of C4_ACT_03](../assets/videos/act_autonomous_retry.mp4).

## Time fields and evidence

The CSV retains the experimenter's real-runtime entries. Whether the reported completion times include the final two-second confirmation has not been established, so the main comparison uses success rate. The 16 failed trials have no entered elapsed time; those cells remain empty. MP4 playback length is not substituted for wall-clock execution time.

Each original trial includes Parquet states/actions, episode metadata, and front/wrist videos. This repository contains the label table, summary, selected clips, and a [review manifest](../results/act/act_review_manifest.json) linking the labels to the source workbook by SHA-256. The full recording directories remain local.

## Extending the benchmark

A matched ACT–DP benchmark remains future work. When DP deployment is ready, reuse these conditions and scoring rules, preserve all attempted runs with unique IDs, and interleave policies across sessions. Record the checkpoint, runtime configuration, wall-clock start/end, success labels, intervention status, and failure notes for each trial. Retain unsuccessful rollouts alongside successes.
