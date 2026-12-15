#!/usr/bin/env python3
"""Build LeRobot commands for the basket experiments. Add --run to execute."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def make_command(args):
    if args.command == 'train':
        config = ROOT / 'configs' / args.experiment / 'train_config.json'
        return [
            'lerobot-train', f'--config_path={config}',
            f'--dataset.root={args.dataset.resolve()}',
            f'--output_dir={args.output.resolve()}',
            '--policy.push_to_hub=false', '--wandb.enable=false', '--resume=false',
        ]
    spec = json.loads((ROOT / 'configs/benchmark.json').read_text())
    cameras = {
        name: {'type': 'opencv', 'index_or_path': index,
               'width': spec['width'], 'height': spec['height'],
               'fps': spec['fps'], 'fourcc': spec['capture_fourcc']}
        for name, index in [('front', args.front_camera), ('wrist', args.wrist_camera)]
    }
    if args.front_camera == args.wrist_camera:
        raise ValueError('Front and wrist cameras must be different devices.')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id):
        raise ValueError('Use letters, digits, underscores or hyphens in run IDs.')
    cmd = [
        'lerobot-record', f'--robot.type={spec["robot_type"]}',
        f'--robot.port={args.robot_port}', f'--robot.id={args.robot_id}',
        f'--robot.cameras={json.dumps(cameras)}',
        f'--dataset.repo_id=local/{"eval_" if args.command == "deploy" else ""}{args.run_id}',
        f'--dataset.root={args.output.resolve()}',
        f'--dataset.single_task={spec["task"]}',
        f'--dataset.fps={spec["fps"]}',
        f'--dataset.episode_time_s={args.seconds}',
        f'--dataset.num_episodes={args.episodes}',
        f'--dataset.vcodec={spec["recording_codec"]}',
        '--dataset.push_to_hub=false', '--display_data=false', '--resume=false',
    ]
    if args.max_relative_target is not None:
        if args.max_relative_target <= 0:
            raise ValueError('--max-relative-target must be positive.')
        cmd += [f'--robot.max_relative_target={args.max_relative_target}']
    if args.command == 'collect':
        cmd += ['--teleop.type=so101_leader', f'--teleop.port={args.leader_port}',
                f'--teleop.id={args.leader_id}', f'--dataset.reset_time_s={args.reset_seconds}']
    else:
        model_config = json.loads((args.checkpoint / 'config.json').read_text())
        if model_config['type'] != args.policy:
            raise ValueError(f'Checkpoint type is {model_config["type"]}, expected {args.policy}.')
        cmd += [f'--policy.path={args.checkpoint.resolve()}', '--policy.device=cuda']
        if args.policy == 'act':
            cmd += ['--policy.n_action_steps=100', '--policy.temporal_ensemble_coeff=null']
        else:
            if args.action_steps > model_config['horizon'] - model_config['n_obs_steps'] + 1:
                raise ValueError('Action chunk exceeds the available prediction horizon.')
            if not 1 <= args.denoising_steps <= model_config['num_train_timesteps']:
                raise ValueError('Denoising steps outside the training timestep range.')
            cmd += [f'--policy.n_action_steps={args.action_steps}',
                    f'--policy.num_inference_steps={args.denoising_steps}',
                    '--policy.noise_scheduler_type=DDPM']
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    train = subs.add_parser('train', help='Train from a checkpoint-exported configuration.')
    train.add_argument('--experiment', choices=['act_20k', 'dp_20k', 'dp_80k'], required=True)
    train.add_argument('--dataset', type=Path, required=True)
    for name in ['collect', 'deploy']:
        p = subs.add_parser(name, help='Record demonstrations.' if name == 'collect' else 'Record a policy rollout.')
        p.add_argument('--robot-port', required=True)
        p.add_argument('--robot-id', required=True, help='Existing calibrated follower ID.')
        p.add_argument('--front-camera', type=int, required=True)
        p.add_argument('--wrist-camera', type=int, required=True)
        p.add_argument('--max-relative-target', type=float, help='Optional per-motor target-delta limit; historical benchmark left unset.')
        p.add_argument('--run-id', required=True)
        p.add_argument('--seconds', type=float, default=40)
        p.add_argument('--episodes', type=int, default=1)
        if name == 'collect':
            p.add_argument('--leader-port', required=True)
            p.add_argument('--leader-id', required=True)
            p.add_argument('--reset-seconds', type=float, default=30)
        else:
            p.add_argument('--policy', choices=['act', 'diffusion'], required=True)
            p.add_argument('--checkpoint', type=Path, required=True)
            p.add_argument('--denoising-steps', type=int, default=10)
            p.add_argument('--action-steps', type=int, default=8)
    for p in [train, *[subs.choices[n] for n in ['collect', 'deploy']]]:
        p.add_argument('--output', type=Path, required=True, help='New output directory.')
        p.add_argument('--run', action='store_true', help='Execute the displayed command.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    if getattr(args, 'seconds', 1) <= 0 or getattr(args, 'episodes', 1) < 1:
        parser.error('Duration and episode count must be positive.')
    try:
        cmd = make_command(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(shlex.join(cmd), flush=True)
    if not args.run:
        return
    if args.command == 'train' and not (args.dataset / 'meta/info.json').is_file():
        parser.error('Dataset meta/info.json is missing.')
    if args.command == 'deploy':
        for name in ['model.safetensors', 'policy_preprocessor.json', 'policy_postprocessor.json']:
            if not (args.checkpoint / name).is_file():
                parser.error(f'Checkpoint is missing {name}.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.output.with_name(args.output.name + '.run.json')
    if manifest.exists():
        parser.error(f'Run record already exists: {manifest}')
    record = {'command': cmd, 'started_unix_s': time.time()}
    manifest.write_text(json.dumps(record, indent=2)+'\n')
    try:
        result = subprocess.run(cmd, check=False)
        record['exit_code'] = result.returncode
    except KeyboardInterrupt:
        record['exit_code'] = 130
    except OSError as error:
        record['exit_code'] = 127
        record['error'] = str(error)
        print(error, flush=True)
    finally:
        record['finished_unix_s'] = time.time()
        record['timing_scope'] = 'Whole process, including initialization and video encoding; not task completion time.'
        manifest.write_text(json.dumps(record, indent=2)+'\n')
    raise SystemExit(record['exit_code'])


if __name__ == '__main__':
    main()
