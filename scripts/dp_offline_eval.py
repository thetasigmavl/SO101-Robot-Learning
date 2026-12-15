#!/usr/bin/env python3
"""Read-only, teacher-forced DP diagnostic on recorded demonstrations.
No robot connection; no training. Run inside LeRobot environment with CUDA.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import importlib.metadata as md

import numpy as np
import pandas as pd
import torch
import lerobot
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True, type=Path)
    ap.add_argument('--model', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--episodes', nargs='+', type=int, default=[0, 6, 25])
    ap.add_argument('--frames', type=int, default=160, help='Frames per episode; 0 = entire episode')
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--action-steps', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1000)
    args = ap.parse_args()
    if args.frames < 0 or args.steps < 1 or args.action_steps < 1:
        ap.error('Invalid frame or inference step count')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run this diagnostic in a CUDA-enabled LeRobot environment')
    for required in [args.dataset/'meta/info.json', args.model/'config.json',
                     args.model/'model.safetensors', args.model/'policy_preprocessor.json',
                     args.model/'policy_postprocessor.json']:
        if not required.is_file():
            raise FileNotFoundError(required)
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return 'not installed'

    try:
        commit = subprocess.check_output(['git','-C',str(Path(lerobot.__file__).resolve().parent),
                                          'rev-parse','HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.SubprocessError, OSError, TypeError):
        commit = 'unknown'
    versions = {n: version(n) for n in ['lerobot','torch','torchvision','diffusers','av']}
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('Versions:', versions, 'Git commit:', commit, flush=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = PreTrainedConfig.from_pretrained(str(args.model), local_files_only=True)
    if cfg.type != 'diffusion':
        raise ValueError(f'Expected diffusion policy, got {cfg.type}')
    if not 1 <= args.steps <= cfg.num_train_timesteps:
        raise ValueError('Inference steps outside training timestep range')
    if args.action_steps > cfg.horizon - cfg.n_obs_steps + 1:
        raise ValueError('Action steps exceed available horizon')
    cfg.device = 'cuda'
    cfg.num_inference_steps = args.steps
    cfg.n_action_steps = args.action_steps
    print('Scheduler:', cfg.noise_scheduler_type, 'Inference steps:', cfg.num_inference_steps,
          'Action steps:', cfg.n_action_steps, 'Horizon:', cfg.horizon, 'Obs steps:', cfg.n_obs_steps, flush=True)
    if cfg.noise_scheduler_type != 'DDPM':
        raise ValueError('This test expects the trained DDPM scheduler')
    policy = DiffusionPolicy.from_pretrained(str(args.model), config=cfg, strict=True, local_files_only=True)
    policy = policy.to('cuda').eval()
    print('Model parameters:', sum(p.numel() for p in policy.parameters()), flush=True)
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=str(args.model),
        preprocessor_overrides={'device_processor': {'device': 'cuda'}},
    )
    keys = list(cfg.input_features)
    print('Input features:', keys, flush=True)
    ds = LeRobotDataset('local/so101_pick_basket_v2_retry1', root=args.dataset, video_backend='pyav')
    paths = sorted((args.dataset/'data').rglob('*.parquet'))
    if not paths:
        raise FileNotFoundError('No dataset parquet files')
    idx = pd.concat([pd.read_parquet(p, columns=['index','episode_index','frame_index']) for p in paths], ignore_index=True)
    idx = idx.sort_values(['episode_index','frame_index'])
    all_rows = []
    input_sha = hashlib.sha256()
    dim = int(cfg.output_features['action'].shape[0])
    # Run one warmup prediction; reset queues and RNG before collecting actual results.
    first = idx[idx.episode_index == args.episodes[0]]
    if first.empty:
        raise ValueError('First requested episode not found')
    with torch.inference_mode():
        item = ds[int(first.iloc[0]['index'])]
        policy.reset()
        warm = policy.select_action(pre({k: item[k] for k in keys}))
        post(warm)
        torch.cuda.synchronize()
        policy.reset()
        torch.cuda.reset_peak_memory_stats()
        for ep in args.episodes:
            ep_rows = idx[idx.episode_index == ep]
            if ep_rows.empty:
                raise ValueError(f'Episode {ep} not found')
            if args.frames:
                ep_rows = ep_rows.head(args.frames)
            policy.reset()
            torch.manual_seed(args.seed + ep)
            torch.cuda.manual_seed_all(args.seed + ep)
            for i, (_, row) in enumerate(ep_rows.iterrows()):
                item = ds[int(row['index'])]
                assert int(item['episode_index']) == ep and int(item['frame_index']) == int(row['frame_index'])
                obs = {k: item[k] for k in keys}
                # Fingerprint raw observations, before normalization; detects differences in inputs.
                for k in keys:
                    input_sha.update(k.encode())
                    input_sha.update(obs[k].detach().cpu().contiguous().numpy().tobytes())
                expert = item['action'].detach().cpu().float().numpy().reshape(-1)
                state = item['observation.state'].detach().cpu().float().numpy().reshape(-1)
                batch = pre(obs)
                torch.cuda.synchronize()
                replan = i % cfg.n_action_steps == 0
                t0 = time.perf_counter()
                raw = policy.select_action(batch)
                torch.cuda.synchronize()
                latency = (time.perf_counter()-t0)*1000
                pred = post(raw).detach().cpu().float().numpy().reshape(-1)
                if not (pred.size == state.size == expert.size == dim):
                    raise ValueError(f'Unexpected shapes: pred {pred.shape}, expert {expert.shape}, state {state.shape}')
                if not np.isfinite(pred).all():
                    raise RuntimeError(f'Nonfinite predictions at episode {ep}, frame {i}')
                record = {'episode': ep, 'frame': int(row['frame_index']), 'index': int(row['index']),
                          'replan': int(replan), 'select_action_ms': latency,
                          'mae': float(np.mean(np.abs(pred-expert))),
                          'hold_mae': float(np.mean(np.abs(state-expert))),
                          'pred_state_mae': float(np.mean(np.abs(pred-state)))}
                for j in range(dim):
                    record[f'state_{j}'] = float(state[j]); record[f'expert_{j}'] = float(expert[j]); record[f'pred_{j}'] = float(pred[j])
                all_rows.append(record)
                if (i+1) % 40 == 0:
                    print(f'Episode {ep}: {i+1}/{len(ep_rows)} frames', flush=True)
            print(f'Episode {ep} finished.', flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(args.output, index=False)
    pred = df[[f'pred_{j}' for j in range(dim)]].to_numpy()
    expert = df[[f'expert_{j}' for j in range(dim)]].to_numpy()
    state = df[[f'state_{j}' for j in range(dim)]].to_numpy()
    times = df.loc[df.replan == 1, 'select_action_ms'].to_numpy()
    report = {
        'gpu': torch.cuda.get_device_name(0), 'versions': versions, 'lerobot_git_commit': commit,
        'model': str(args.model), 'dataset': str(args.dataset), 'input_sha256': input_sha.hexdigest(),
        'episodes': args.episodes, 'frames_per_episode_limit': args.frames, 'frames_tested': len(df),
        'seed': args.seed, 'scheduler': cfg.noise_scheduler_type, 'inference_steps': args.steps,
        'action_steps': cfg.n_action_steps, 'n_obs_steps': cfg.n_obs_steps, 'horizon': cfg.horizon,
        'model_mae': float(np.mean(np.abs(pred-expert))), 'hold_mae': float(np.mean(np.abs(state-expert))),
        'pred_state_mae': float(np.mean(np.abs(pred-state))),
        'model_mae_by_joint': np.mean(np.abs(pred-expert), axis=0).tolist(),
        'hold_mae_by_joint': np.mean(np.abs(state-expert), axis=0).tolist(),
        'replan_ms_mean': float(times.mean()), 'replan_ms_median': float(np.median(times)),
        'replan_ms_p95': float(np.percentile(times,95)), 'replan_count': len(times),
        'peak_allocated_vram_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_vram_gib': torch.cuda.max_memory_reserved() / 2**30,
        'per_episode': {str(ep): {'model_mae': float(g.mae.mean()), 'hold_mae': float(g.hold_mae.mean()),
                                    'pred_state_mae': float(g.pred_state_mae.mean())} for ep, g in df.groupby('episode')},
        'scope': 'Teacher-forced replay of training demonstrations, not a closed-loop rollout or generalization benchmark.',
        'timing_scope': 'Synchronized select_action wall time; replan calls only, after one warmup. Excludes video decode, preprocessing, postprocessing and robot I/O.'
    }
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print('\nRESULTS\n'+json.dumps(report, indent=2), flush=True)
    print('Saved:', args.output, args.output.with_suffix('.json'), flush=True)

if __name__ == '__main__':
    main()
