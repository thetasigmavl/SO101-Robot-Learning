#!/usr/bin/env python3
"""Create a local DP config view for the recorded LeRobot 0.4.4 deployment."""
import argparse
import json
from pathlib import Path

INACTIVE_FIELDS = {'resize_shape': None, 'crop_ratio': 1.0,
                   'compile_model': False, 'compile_mode': 'reduce-overhead'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--horizon', type=int, choices=[16, 32, 64], default=16,
                   help='32/64 reproduce inference-only horizon diagnostics.')
    args = p.parse_args()
    source = args.source.resolve()
    cfg = json.loads((source / 'config.json').read_text())
    if cfg['type'] != 'diffusion' or cfg['horizon'] != 16:
        p.error('Expected an H16 diffusion checkpoint.')
    removed = {}
    for key, expected in INACTIVE_FIELDS.items():
        if key in cfg:
            if cfg[key] != expected:
                p.error(f'{key} is active or differs from the recorded value.')
            removed[key] = cfg.pop(key)
    cfg['horizon'] = args.horizon
    for name in ['model.safetensors', 'policy_preprocessor.json', 'policy_postprocessor.json']:
        if not (source / name).is_file():
            p.error(f'Missing {name}')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    for f in source.iterdir():
        if f.is_file() and f.name != 'config.json':
            (args.output / f.name).symlink_to(f)
    (args.output / 'compatibility.json').write_text(json.dumps({
        'source': str(source), 'removed_inactive_fields': removed,
        'training_horizon': 16, 'inference_horizon': args.horizon,
    }, indent=2)+'\n')
    print(args.output.resolve())


if __name__ == '__main__':
    main()
