#!/usr/bin/env python3
"""Validate recorded results and regenerate publication figures without a robot or GPU."""
import argparse
import csv
import json
from pathlib import Path
import math

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ['original_20k', 'retrained_80k', 'ddpm_100', 'horizon_32', 'horizon_64']
LABELS = ['20K\nH16 / A8 / D10', '80K\nH16 / A8 / D10', '80K\nH16 / A8 / D100',
          '80K\nH32 / A24 / D10', '80K\nH64 / A32 / D10']
JOINTS = ['Shoulder pan', 'Shoulder lift', 'Elbow flex', 'Wrist flex', 'Wrist roll', 'Gripper']


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def columns(rows, names):
    return np.array([[float(row[name]) for name in names] for row in rows])


def wilson(k, n):
    z = 1.959963984540054
    p = k/n
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    width = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return center-width, center+width


def validate():
    trials = read_csv(ROOT/'results/act/act_trials.csv')
    if len({r['trial_id'] for r in trials}) != len(trials):
        raise ValueError('Duplicate ACT trial ID')
    act = []
    summaries = {r['condition']: r for r in read_csv(ROOT/'results/act/act_summary.csv')}
    for c in range(5):
        condition = f'C{c}'
        group = [r for r in trials if r['condition'] == condition and r['valid_trial'] == '1']
        if len(group) != 10 or any(r['task_success'] not in ('0', '1') for r in group):
            raise ValueError(f'Incomplete ACT condition: {condition}')
        k = sum(int(r['task_success']) for r in group)
        n = len(group)
        low, high = wilson(k, n)
        reference = summaries[condition]
        assert k == int(reference['task_successes']) and n == int(reference['n_valid'])
        assert np.isclose(low*100, float(reference['task_wilson95_low_pct']))
        act.append({'condition': condition, 'successes': k, 'n': n, 'rate': k/n, 'low': low, 'high': high})
    assert sum(x['successes'] for x in act) == int(summaries['overall']['task_successes'])
    reports, records, summary = {}, {}, []
    reference_inputs, reference_hash = None, None
    for run in RUNS:
        rows = read_csv(ROOT/f'results/diffusion/{run}.csv')
        report = json.loads((ROOT/f'results/diffusion/{run}.json').read_text())
        pred = columns(rows, [f'pred_{j}' for j in range(6)])
        expert = columns(rows, [f'expert_{j}' for j in range(6)])
        state = columns(rows, [f'state_{j}' for j in range(6)])
        inputs = columns(rows, ['episode', 'frame', 'index']+[f'{p}_{j}' for p in ['state', 'expert'] for j in range(6)])
        if reference_inputs is None:
            reference_inputs, reference_hash = inputs, report['input_sha256']
        np.testing.assert_array_equal(inputs, reference_inputs)
        assert report['input_sha256'] == reference_hash
        assert len(rows) == report['frames_tested'] == 1241
        assert report['episodes'] == [0, 6, 25] and report['frames_per_episode_limit'] == 0
        errors = np.abs(pred-expert)
        hold = np.abs(state-expert)
        times = np.array([float(r['select_action_ms']) for r in rows if r['replan'] == '1'])
        checks = {'model_mae': errors.mean(), 'hold_mae': hold.mean(),
                  'pred_state_mae': np.abs(pred-state).mean(),
                  'replan_ms_mean': times.mean(), 'replan_ms_median': np.median(times),
                  'replan_ms_p95': np.percentile(times, 95), 'replan_count': len(times)}
        for key, value in checks.items():
            assert np.isclose(value, report[key], rtol=1e-6, atol=1e-6), (run, key)
        np.testing.assert_allclose(errors.mean(axis=0), report['model_mae_by_joint'], rtol=1e-6)
        np.testing.assert_allclose(hold.mean(axis=0), report['hold_mae_by_joint'], rtol=1e-6)
        reports[run], records[run] = report, rows
        summary.append({'run': run, 'training_horizon': 16, **{k:report[k] for k in [
            'frames_tested', 'horizon', 'action_steps', 'inference_steps', 'model_mae', 'hold_mae',
            'replan_ms_mean', 'replan_ms_median', 'replan_ms_p95', 'replan_count']}})
    print(f'Validated {len(trials)} ACT trials and {len(RUNS)} matched DP diagnostic runs ({len(reference_inputs)} frames each).')
    return act, reports, records, summary


def figures(act, reports, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'axes.titleweight': 'bold'})
    output = ROOT/'assets/figures'
    output.mkdir(parents=True, exist_ok=True)

    def save(fig, stem):
        for ext in ['png', 'svg']:
            fig.savefig(output/f'{stem}.{ext}', dpi=240, facecolor='white')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.subplots_adjust(left=.10, right=.97, top=.77, bottom=.24)
    x = np.arange(5)
    rates = np.array([r['rate']*100 for r in act])
    low = np.array([r['low']*100 for r in act])
    high = np.array([r['high']*100 for r in act])
    ax.bar(x, rates, color='#486C8C', width=.58, zorder=2)
    ax.errorbar(x, rates, yerr=np.maximum(0, np.vstack([rates-low, high-rates])),
                fmt='none', color='#172B3A', capsize=5, clip_on=False)
    ax.set(ylim=(0,100), ylabel='Task success (%)', xticks=x,
           xticklabels=['C0\nNominal', 'C1\nLeft 3 cm', 'C2\nRight 3 cm', 'C3\nClockwise 45°', 'C4\nClockwise 90°'])
    ax.grid(axis='y', color='#E4E9EE'); ax.set_axisbelow(True)
    for i,r in enumerate(act):
        ax.text(i, 107, f'{r["successes"]}/{r["n"]} ({rates[i]:.0f}%)', ha='center', weight='bold')
    fig.text(.1,.95,'ACT success across object-pose conditions', fontsize=17, weight='bold', color='#172B3A')
    fig.text(.1,.90,'50 rollouts · checkpoint 20K · 95% Wilson intervals', color='#4D6170')
    fig.text(.1,.09,'Conditions specify initial object pose. Autonomous retries count within the 40 s task window.', fontsize=9)
    fig.text(.1,.045,'Task outcomes scored by the experimenter; 10 trials per condition.', fontsize=9, color='#4D6170')
    save(fig, 'act_success_by_condition')

    fig, axes = plt.subplots(1,2,figsize=(12,4.8))
    fig.subplots_adjust(left=.07,right=.97,top=.78,bottom=.26,wspace=.28)
    colors = ['#9AA9B5', '#337C94', '#6C91A2', '#CB9460', '#AB7144']
    values = [reports[r]['model_mae'] for r in RUNS]
    axes[0].bar(x, values, color=colors, width=.65)
    axes[0].axhline(reports['retrained_80k']['hold_mae'], color='#8B3B51', ls='--', label='Hold-state baseline (2.1585)')
    axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    axes[0].set(ylabel='Mean absolute action error (motor units)', ylim=(0,6.6))
    latency = [reports[r]['replan_ms_mean'] for r in RUNS]
    axes[1].bar(x, latency, color=colors, width=.65)
    axes[1].set(ylabel='Mean replan time (ms)', ylim=(0,1850))
    for ax, data, pattern in [(axes[0],values,'.2f'), (axes[1],latency,'.0f')]:
        for i,value in enumerate(data):
            ax.annotate(format(value,pattern), (i,value), xytext=(0,5), textcoords='offset points', ha='center', fontsize=9)
        ax.set_xticks(x, LABELS, fontsize=8)
        ax.grid(axis='y',color='#E4E9EE'); ax.set_axisbelow(True)
    fig.text(.07,.95,'Diffusion Policy: offline action error and replan latency', fontsize=17, weight='bold', color='#172B3A')
    fig.text(.07,.89,'Training demonstrations 0, 6, 25 · 1,241 paired frames · RTX 5070 Ti Laptop GPU', color='#4D6170')
    fig.text(.07,.055,'H: inference horizon · A: executed action chunk · D: DDPM steps. All models trained with H16.', fontsize=9)
    save(fig,'diffusion_diagnostics')

    fig, axes = plt.subplots(2,3,figsize=(12,6),sharex=True)
    fig.subplots_adjust(top=.79,bottom=.13,hspace=.44,wspace=.30,left=.08,right=.97)
    old = [r for r in records['original_20k'] if r['episode']=='6']
    new = [r for r in records['retrained_80k'] if r['episode']=='6']
    t = np.array([int(r['frame']) for r in new])/30
    for j, ax in enumerate(axes.flat):
        ax.plot(t,[float(r[f'expert_{j}']) for r in new],color='#172B3A',lw=1.6,label='Demonstration action')
        ax.plot(t,[float(r[f'state_{j}']) for r in new],color='#8B3B51',lw=1,ls='--',label='Recorded state / hold baseline')
        ax.plot(t,[float(r[f'pred_{j}']) for r in old],color='#CB9460',lw=.9,alpha=.8,label='Original DP 20K')
        ax.plot(t,[float(r[f'pred_{j}']) for r in new],color='#337C94',lw=1.1,label='Retrained DP 80K')
        ax.set_title(JOINTS[j],fontsize=11)
        ax.grid(alpha=.2)
        if j>=3: ax.set_xlabel('Demonstration time (frame / 30 Hz)')
        if j%3==0: ax.set_ylabel('Motor units')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,.90),ncol=4,frameon=False,fontsize=9)
    fig.text(.08,.96,'Episode 6: predicted actions along a recorded demonstration',fontsize=16,weight='bold',color='#172B3A')
    fig.text(.08,.035,'Teacher-forced replay: both policies receive the recorded images and states at every frame.',fontsize=9,color='#4D6170')
    save(fig,'diffusion_episode_6')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    act, reports, records, summary = validate()
    if args.check_only:
        return
    with (ROOT/'results/diffusion/summary.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    figures(act, reports, records)
    print('Saved summary.csv and three figures in PNG/SVG format.')


if __name__ == '__main__':
    main()
