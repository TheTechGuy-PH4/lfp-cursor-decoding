"""Render MotherLand IEEE conference figures from reviewed validation results."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from lfp_decoding.data import load_recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / 'paper/figures'
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root/'docs/seed-study-summary.json').read_text())
    rows = {(r['model'], r['seed']): r for r in summary['per_seed']}
    seeds = [7, 21, 42, 84, 2026]
    colors = ['#4A206A', '#8C6B18', '#190B2D', '#747B87', '#7C4AA5']
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7})

    def save(fig, name):
        fig.savefig(output/f'{name}.png', dpi=300, bbox_inches='tight')
        fig.savefig(output/f'{name}.svg', bbox_inches='tight')
        fig.savefig(output/f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))
    for ax, key, title in zip(axes, ['mean_euclidean_distance', 'coordinate_mae'],
                              ['Direct 2D position miss', 'Average coordinate error']):
        for x, model in enumerate(['lstm', 'transformer']):
            values = [rows[(model, seed)][key] for seed in seeds]
            ax.scatter(x+np.linspace(-.075,.075,5), values, c=colors, s=16, zorder=3)
            stats = summary['aggregate'][model][key]
            ax.errorbar(x, stats['mean'], yerr=stats['sample_sd'], fmt='D', color='black', markersize=3, capsize=4)
        for name, style, label in [('training_mean', '--', 'Mean baseline'), ('ridge', ':', 'Ridge baseline')]:
            ax.axhline(summary['baselines'][name][key], color='#747B87', linestyle=style, linewidth=.9, label=label)
        ax.set_xticks([0,1], ['LSTM','Transformer'])
        ax.set_xlim(-.4,1.4)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.set_ylabel('Error (dataset units)')
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(loc='lower left')
    fig.tight_layout(pad=.5)
    save(fig, 'five-seed-position-errors')

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.0), sharex=True, sharey=True)
    for ax, model in zip(axes, ['lstm', 'transformer']):
        for seed, color in zip(seeds, colors):
            row = rows[(model,seed)]
            history = json.loads((root/row['run']/'history.json').read_text())
            if isinstance(history,dict):
                train, val = history['loss'], history['val_loss']
            else:
                train, val = [r['loss'] for r in history], [r['val_loss'] for r in history]
            epochs = np.arange(1,len(train)+1)
            ax.plot(epochs,np.asarray(train)/1e6,color=color,linestyle='--',linewidth=.8,alpha=.8)
            ax.plot(epochs,np.asarray(val)/1e6,color=color,linewidth=1)
            selected=row['selected_epoch']
            ax.plot(selected,val[selected-1]/1e6,'o',color=color,markeredgecolor='black',markeredgewidth=.4,markersize=3)
        ax.set_title(model.upper(),loc='left')
        ax.set_ylabel('Squared-error score\n(millions of units squared)')
        ax.grid(alpha=.2)
    axes[0].legend(handles=[Line2D([0],[0],color='black',linestyle='--',label='Training'),
                            Line2D([0],[0],color='black',label='Validation'),
                            Line2D([0],[0],color='black',marker='o',linestyle='',label='Selected')],loc='upper right',ncol=3,fontsize=6.5)
    axes[1].set_xlabel('Training epoch')
    fig.legend(handles=[Line2D([0],[0],color=color,label=f'Seed {seed}') for seed,color in zip(seeds,colors)],
               loc='lower center',ncol=5,fontsize=7)
    fig.subplots_adjust(left=.13,right=.99,top=.95,bottom=.15,hspace=.35)
    save(fig,'five-seed-training-curves')

    config=json.loads((root/'configs/lstm.json').read_text())
    recording=load_recording(root/config['dataset'])
    predictions={}
    for model in ['lstm','transformer']:
        with np.load(root/rows[(model,42)]['run']/'validation_predictions.npz') as data:
            predictions[model]={key:data[key].copy() for key in data.files}
    np.testing.assert_array_equal(predictions['lstm']['targets'],predictions['transformer']['targets'])
    indices=predictions['lstm']['targets'];times=recording.time[indices]
    groups=np.split(np.arange(len(indices)),np.flatnonzero(np.diff(indices)!=1)+1)
    fig,axes=plt.subplots(2,1,figsize=(6.5,3.0),sharex=True)
    for coordinate,ax in enumerate(axes):
        for name,values,color in [('Actual cursor',predictions['lstm']['truth'],'black'),
                                  ('LSTM',predictions['lstm']['prediction'],'#4A206A'),
                                  ('Transformer',predictions['transformer']['prediction'],'#8C6B18')]:
            for n,group in enumerate(groups):
                ax.plot(times[group],values[group,coordinate],color=color,linewidth=.55,alpha=.9,label=name if n==0 else None)
        ax.set_ylabel(('Horizontal' if coordinate==0 else 'Vertical')+'\n(dataset units)')
        ax.grid(alpha=.2)
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.35),ncol=3,fontsize=7)
    axes[1].set_xlabel('Recording time (seconds)')
    fig.subplots_adjust(left=.12,right=.99,top=.87,bottom=.15,hspace=.13)
    save(fig,'seed42-cursor-trajectories')
    print('Rendered three manuscript-sized PNG/SVG/PDF sets:',output)


if __name__=='__main__':
    main()
