#!/usr/bin/env python3
"""Render the workspace overview and initial-pose conditions."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle, Polygon
from matplotlib.transforms import Affine2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets/setup'
INK, BLUE, TEAL, ORANGE = '#172B3A', '#486C8C', '#337C94', '#B8783F'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none'})

def callout(ax, label, xy, xytext):
    ax.annotate(label, xy=xy, xytext=xytext, xycoords='axes fraction',
                textcoords='axes fraction', ha='left', va='center', color=INK,
                fontsize=10, weight='bold',
                bbox=dict(boxstyle='round,pad=.45', fc='white', ec='none', alpha=.96),
                arrowprops=dict(arrowstyle='-', color='white', lw=2.2))
    ax.plot(*xy, marker='o', markersize=5, markeredgecolor='white',
            color=BLUE, transform=ax.transAxes)

def workspace():
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.5))
    fig.subplots_adjust(left=.025, right=.975, bottom=.04, top=.88, wspace=.045)
    for ax, name, title in zip(axes, ['workspace_front.jpg', 'workspace_overhead.jpg'],
                               ['A  ·  Camera and robot arrangement', 'B  ·  Tabletop workspace']):
        ax.imshow(mpimg.imread(OUT/name))
        ax.set_axis_off()
        ax.set_anchor('N')
        ax.set_title(title, loc='left', fontsize=12, weight='bold', color=INK, pad=12)
    axes[0].add_patch(Polygon(
        [(805, 0), (960, 0), (960, 470), (868, 470), (804, 388), (748, 388)],
        closed=True, facecolor='#111111', edgecolor='none', zorder=2))
    axes[0].set_xlim(-.5, 959.5)
    axes[0].set_ylim(1033.5, -.5)
    callout(axes[0], 'Front camera', (.40, .94), (.60, .84))
    callout(axes[0], 'Wrist camera', (.12, .48), (.045, .66))
    callout(axes[0], 'SO-ARM101 Pro', (.28, .22), (.50, .17))
    callout(axes[1], 'Object', (.12, .73), (.08, .88))
    callout(axes[1], 'Target basket', (.75, .61), (.55, .37))
    fig.text(.025, .985, 'Experimental setup', fontsize=21, weight='bold', color=INK, va='top')
    fig.savefig(OUT/'experimental_setup.png', dpi=180, facecolor='white')
    plt.close(fig)

def conditions():
    config=json.loads((ROOT/'configs/benchmark.json').read_text())['conditions']
    fig, axes=plt.subplots(1, 5, figsize=(13, 3.7))
    fig.subplots_adjust(left=.025,right=.975,top=.75,bottom=.18,wspace=.13)
    subtitles=['Nominal','Left 3 cm','Right 3 cm','Clockwise 45°','Clockwise 90°']
    for ax,(name,pose),subtitle in zip(axes,config.items(),subtitles):
        ax.set(xlim=(-5.5,5.5),ylim=(-4,4),aspect='equal');ax.set_axis_off()
        ax.add_patch(Rectangle((-5.4,-3.9),10.8,7.8,facecolor='#F3F6F8',edgecolor='#E4E9EE',lw=1))
        ax.axhline(0,xmin=.08,xmax=.92,color='#D3DEE5',lw=1)
        ax.plot(0,0,'+',color='#99AAB6',ms=10)
        x=pose['dx_cm'];angle=-pose['rotation_clockwise_deg']
        reference=Rectangle((-.65,-1.15),1.3,2.3,fill=False,ec='#9AA9B5',ls='--',lw=1.3)
        ax.add_patch(reference)
        t=Affine2D().rotate_deg_around(x,0,angle)+ax.transData
        box=Rectangle((x-.65,-1.15),1.3,2.3,facecolor=TEAL,edgecolor=INK,lw=1.1,transform=t)
        ax.add_patch(box)
        # A light edge indicates orientation relative to the nominal box.
        ax.plot([x-.50,x+.50],[.83,.83],color='white',lw=2.5,transform=t)
        if x:
            ax.annotate('',xy=(x,-2),xytext=(0,-2),arrowprops=dict(arrowstyle='<->',color=ORANGE,lw=1.4))
        ax.set_title(name,fontsize=15,color=INK,weight='bold',pad=12)
        ax.text(0,-3.1,subtitle,ha='center',va='center',fontsize=10,color=INK)
    fig.text(.025,.98,'Initial object poses',fontsize=20,weight='bold',color=INK,va='top')
    fig.text(.025,.84,'Position offsets and clockwise rotations relative to C0',fontsize=11,color='#4D6170')
    fig.text(.025,.055,'Dashed outline: nominal pose. Schematic; object size is illustrative.',fontsize=10,color='#4D6170')
    for ext in ('png','svg'):fig.savefig(OUT/f'object_pose_conditions.{ext}',dpi=180,facecolor='white')
    svg = OUT/'object_pose_conditions.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)

if __name__=='__main__':
    workspace()
    conditions()
    print('Saved experimental_setup.png and object_pose_conditions.png/svg.')
