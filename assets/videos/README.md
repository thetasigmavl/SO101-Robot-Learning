# Real-robot videos

| Clip | Source | Content |
|---|---|---|
| [ACT nominal](act_nominal.mp4) | `C0_ACT_03`, front + wrist | First 11 seconds of the stored timeline, showing grasp and placement |
| [ACT autonomous retries](act_autonomous_retry.mp4) | `C4_ACT_03`, front | Complete recording: failed attempts, robot-induced reorientation, successful placement |
| [DP task initiation](dp_task_initiation.mp4) | `dp_80k_C0_20261215_093742`, front | Complete recording of the retrained policy's small repeated movements near the initial region |

The [GIF preview](act_nominal.gif) uses eight frames per second on the same playback timeline. MP4s are H.264, have no audio, and include view/model labels. No frames were synthesized. Nominal video timestamps describe recording playback rather than measured wall-clock control timing.

[`manifest.json`](manifest.json) records original dataset-relative paths, SHA-256 hashes, clip ranges, and edits. Full evaluation recordings remain in their original local LeRobot datasets.
