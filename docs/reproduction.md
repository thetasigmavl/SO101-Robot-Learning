# Reproduction

Run commands from the repository root. The result-analysis path needs only NumPy and Matplotlib; robot workflows use a separate LeRobot environment.

## Analyze the included results

```bash
python -m pip install -r requirements-analysis.txt
python scripts/analyze.py --check-only
python scripts/analyze.py
```

The script checks ACT success counts, computes Wilson intervals, compares the five DP input sequences, and recalculates action errors and replan latency. It generates three figures in PNG and SVG from the included files. No dataset download, GPU, or robot is required.

The workspace overview and pose diagram use the cropped photographs in `assets/setup/` and the conditions in `configs/benchmark.json`:

```bash
python scripts/plot_setup.py
```

## LeRobot environment

The recorded local deployment and DP analysis used Ubuntu, Python 3.10, and the following packages:

| Package | Recorded version |
|---|---|
| LeRobot | 0.4.4, editable source installation |
| PyTorch | 2.7.1+cu128 |
| TorchVision | 0.22.1+cu128 |
| Diffusers | 0.35.2 |
| PyAV | 15.1.0 |

The local source commit is `0f392484458cb5ebca0310c0c4c47390a31c80ed`. In a fresh Python 3.10 environment with FFmpeg installed:

```bash
git clone https://github.com/huggingface/lerobot.git ../lerobot-experiment
git -C ../lerobot-experiment checkout 0f392484458cb5ebca0310c0c4c47390a31c80ed
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '../lerobot-experiment[feetech]' \
  diffusers==0.35.2 av==15.1.0
```

The 80K training notes list an RTX 4090 and LeRobot commit `8fff0fde7c79f23a93d845d1a50e985de01f8b8a`. See the [version records](../configs/provenance.json) for the training and inference commits. Use that commit in a separate environment for the 80K configuration. The original 20K configurations are available, but their exact training commits are unknown.

## Dataset and checkpoint layout

The training data and model tensors are local inputs. The repository includes metadata, configurations, evaluation results, and selected videos.

```text
/path/to/so101_pick_basket_v2_retry1/
  data/                 Parquet episodes
  meta/                 info.json, stats.json, tasks and episode index
  videos/               Front and wrist recordings

/path/to/pretrained_model/
  config.json
  train_config.json
  model.safetensors
  policy_preprocessor.json
  policy_postprocessor.json
  policy_preprocessor_step_3_normalizer_processor.safetensors
  policy_postprocessor_step_0_unnormalizer_processor.safetensors
```

For deployment, provide the model weights and normalization state alongside the exported JSON files. The training configurations use portable dataset and output paths. The [configuration manifest](../configs/provenance.json) lists these path changes.

## Training

Three saved configurations are provided:

| Experiment | Updates | Batch | Seed | LR | Workers | Save interval |
|---|---:|---:|---:|---:|---:|---:|
| `act_20k` | 20,000 | 4 | 1000 | 1e−5 | 0 | 5,000 |
| `dp_20k` | 20,000 | 1 | 1000 | 1e−4 | 0 | 5,000 |
| `dp_80k` | 80,000 | 4 | 1000 | 1e−4 | 2 | 20,000 |

All use full precision (`use_amp=false`) and disabled dataset image augmentation. ACT uses AdamW with weight decay 1e−4; DP uses Adam with weight decay 1e−6 and a cosine schedule with 500 warmup steps. Saved policy configurations include normalization, image preprocessing, network dimensions, and action horizons.

```bash
python scripts/run.py train --experiment act_20k \
  --dataset /path/to/so101_pick_basket_v2_retry1 \
  --output /path/to/new_act_run
```

Replace the experiment with `dp_20k` or `dp_80k` for DP. Add `--run` to start training. The launcher preserves the saved hyperparameters and changes the dataset/output paths. It refuses an existing output directory.

## Camera and robot setup

Use the existing calibrated leader/follower IDs and device ports for your setup. Check the physical front/wrist views before recording: USB indices can change between sessions. The ACT benchmark used front index 2 and wrist index 4; later DP development used front 2 and wrist 0. Both features retain their semantic names, `observation.images.front` and `observation.images.wrist`.

The historical benchmark left `max_relative_target` unset. The launcher accepts an optional `--max-relative-target` value in the robot's normalized motor units; choose it for the local robot and record any change when comparing runs. Begin from the calibrated task pose with the workspace clear and stop control available.

## Deploy and record a trial

```bash
python scripts/run.py deploy --policy act \
  --checkpoint /path/to/act/checkpoints/020000/pretrained_model \
  --robot-port /dev/ttyACM0 --robot-id YOUR_FOLLOWER_ID \
  --front-camera 2 --wrist-camera 4 \
  --run-id C0_ACT_01 --output /path/to/new_eval/C0_ACT_01
```

The displayed command uses one 40-second episode, nominal 30 Hz, H.264 recording, local storage, and ACT action chunk 100. Append `--run` when ready to operate the arm. For DP, use `--policy diffusion`, the DP checkpoint, `--denoising-steps 10`, and `--action-steps 8`.

Each executed command writes a sibling `<output>.run.json` with arguments and process start/end times. These process times include startup and encoding; record autonomous start, completion, and stop times separately in the trial table.

### Retrained DP compatibility

The newer DP configuration contains four fields absent from the recorded local LeRobot parser. For the saved 80K model, they specify no resizing, no additional cropping, and disabled compilation. The helper creates a new local directory with a compatible config and links to the original tensors/processors:

```bash
python scripts/prepare_checkpoint.py \
  --source /path/to/dp/checkpoints/080000/pretrained_model \
  --output /path/to/new_dp_80k_compatible
```

It checks the recorded inactive values before removing `resize_shape`, `crop_ratio`, `compile_model`, and `compile_mode`. Use the generated path for local deployment and replay. Source checkpoint files remain unchanged.

## Record new demonstrations

```bash
python scripts/run.py collect \
  --robot-port /dev/ttyACM0 --robot-id YOUR_FOLLOWER_ID \
  --leader-port /dev/ttyACM1 --leader-id YOUR_LEADER_ID \
  --front-camera 2 --wrist-camera 4 \
  --run-id basket_new --episodes 50 --seconds 40 --reset-seconds 30 \
  --output /path/to/new_demonstrations
```

Add `--run` to collect. This command records new H.264 demonstrations; the historical training dataset used AV1. Keep the historical dataset as the input when reproducing the reported training runs.

## Reproduce DP offline diagnostics

```bash
python scripts/dp_offline_eval.py \
  --dataset /path/to/so101_pick_basket_v2_retry1 \
  --model /path/to/dp_80k_compatible \
  --output /path/to/new_results/retrained_80k.csv \
  --episodes 0 6 25 --frames 0 --steps 10 --action-steps 8 --seed 1000
```

Use the original 20K checkpoint for its comparison. Set `--steps 100` to reproduce the denoising-step diagnostic. For H32/A24 or H64/A32, create a separate checkpoint view with `prepare_checkpoint.py --horizon 32` or `--horizon 64`, then replay with `--action-steps 24` or `32`. These views modify inference horizon only; the source model was trained with H16.

The evaluator writes a CSV and a JSON report, checks for existing output files, and does not connect to the robot. Use `--frames 0` for the full 1,241-frame comparison; its default 160-frame limit per episode is a separate 480-frame diagnostic.
