# Diffusion Policy: offline fit and task initiation

The central observation is a gap between action prediction on demonstrations and physical task execution. The retrained policy matches demonstration actions more closely than the original policy, while the inspected 80K rollout makes small, repeated movements near its initial region without progressing to a grasp.

## Checkpoints and comparison

| Setting | Original DP | Retrained DP |
|---|---|---|
| Dataset | Basket v2 retry1 | Same dataset |
| Updates | 20,000 | 80,000 |
| Batch size | 1 | 4 |
| Observation / prediction / action lengths | 2 / 16 / 8 | 2 / 16 / 8 |
| Visual input transform | 84 × 84 crop | Full 640 × 480 images |
| Optimizer | Adam, LR 1e−4 | Adam, LR 1e−4 |
| Schedule | Cosine, 500 warmup steps | Cosine, 500 warmup steps |
| Training noise schedule | DDPM, 100 timesteps | DDPM, 100 timesteps |
| Initialization | From scratch | Independent run from scratch |

Training budget, batch size, image preprocessing, and source version differ between the runs. The improvement therefore describes the combined retraining configuration, rather than isolating the effect of update count.

## Replay protocol

The diagnostic uses all 1,241 frames from training episodes **0, 6, and 25**. At each frame, the policy receives recorded images and joint state. Its postprocessed action is compared against the recorded demonstration action. The policy's action queue is retained between replans and reset between episodes. A seed of `1000 + episode_index` is applied after warmup and reset.

The main metric is mean absolute error over frames and the six action dimensions:

```text
Action MAE = mean(|predicted action − demonstration action|)
Hold MAE   = mean(|recorded state − demonstration action|)
```

The hold-state baseline issues the current recorded position as its target. MAE is expressed in the dataset's motor units. Slow or idle segments can make this baseline strong; action error alone does not measure task completion.

All five diagnostic CSVs contain matching `(episode, frame, index)` keys, states, and demonstration actions. Their reports share the raw-observation SHA-256 fingerprint `b40f411734d6a71fa3722cba0e04760db87fb8e19eaccb2154331057d211af95`. [`analyze.py`](../scripts/analyze.py) checks these matches and recomputes the reported metrics.

## Accuracy and denoising steps

The original checkpoint has MAE **4.6668**, versus **2.0801** for the retrained model at ten DDPM steps. The hold baseline is **2.1585**. Increasing the retrained model to 100 DDPM steps gives MAE **2.3995** and raises mean replan time from **149.6 ms to 1,526.2 ms** on the laptop GPU.

The timing measurement synchronizes CUDA around `policy.select_action`, counts replan calls only, and follows one warmup prediction. It excludes camera capture, decoding, preprocessing, postprocessing, and robot communication. These numbers describe model replan cost; they are not end-to-end control-loop frequencies.

## Inference horizon

The 80K checkpoint was trained with horizon 16. Changing only its inference configuration to H32/A24 and H64/A32 gives action MAE **3.7339** and **5.2693**, respectively. These results do not support inference-only horizon expansion as a fix. Training and evaluating a longer-horizon policy is a separate experiment.

![Offline action error and latency](../assets/figures/diffusion_diagnostics.png)

## Joint trajectories

![Episode 6 action trajectories](../assets/figures/diffusion_episode_6.png)

The plots compare expert actions, recorded state, and both models' predicted actions on the same demonstration timeline. They expose phase-dependent errors that a single aggregate MAE obscures. Because observations come from the demonstration, the plots characterize local action prediction rather than the state distribution induced by autonomous execution.

## Real-world behavior

The original DP was observed approaching the object with unreliable grasping. The selected 80K recording shows repeated small movements in the initial region and no completed pick-and-place. [View the recording](../assets/videos/dp_task_initiation.mp4).

Initial-state mismatch, idle actions in the demonstrations, short action chunks, and online timing are candidate explanations for task-initiation difficulty. Establishing their effects calls for controlled experiments: align initial states, quantify idle segments, retrain with a longer horizon, and log actual control-loop timing. A systematic DP task-success rate has not yet been measured.

## Recorded environment

The five included reports were measured on an **NVIDIA GeForce RTX 5070 Ti Laptop GPU**, with LeRobot `0.4.4` at commit `0f392484458cb5ebca0310c0c4c47390a31c80ed`, PyTorch `2.7.1+cu128`, TorchVision `0.22.1+cu128`, Diffusers `0.35.2`, and PyAV `15.1.0`.

Each JSON report includes per-joint errors, per-episode errors, mean/median/P95 replan latency, replan count, and peak allocated/reserved GPU memory. The paired CSVs retain all frame-level values for further analysis.
