"""Render the frozen downstream summary without rerunning any experiment."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
summary_path = HERE/'summary.json'
summary = json.loads(summary_path.read_text())
colors = {'random': '#D55E00', 'spectral': '#0072B2'}
names = {'random': 'Uniform-slice training', 'spectral': 'Spectral-control training'}
markers = {'random': 'o', 'spectral': 's'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), sharey=True)
for ax in axes:
    ax.axhline(1, color='#777777', ls=':', lw=1, zorder=0)
    ax.axhline(.8, color='#777777', ls='--', lw=1, zorder=0)
    ax.set_ylim(.785, 1.025)
    ax.set_yticks([.8, .85, .9, .95, 1])
    ax.grid(axis='y', color='#E5E5E5', linewidth=.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Weak-factor mean squared error (MSE)\nLower is better')
for method in ['random', 'spectral']:
    rows = sorted([r for r in summary['analytic'] if r['method'] == method],
                  key=lambda r: r['noise_ratio'])
    x = np.array([r['noise_ratio'] for r in rows])*100
    y = np.array([r['weak_mse']['mean'] for r in rows])
    interval = np.array([r['weak_mse']['ci95'] for r in rows])
    axes[0].errorbar(x, y, yerr=np.abs(interval.T-y), marker=markers[method],
                     color=colors[method], label=names[method], lw=1.7,
                     capsize=3, markersize=5)
axes[0].set_xticks([0, 1, 3, 5, 10])
axes[0].set_xlim(-.3, 10.3)
axes[0].set_xlabel('Added noise standard deviation / representation RMS (%)')
axes[0].set_title('A  Population-optimal prediction', loc='left', fontweight='bold')
gap = next(r['weak_mse_random_minus_spectral'] for r in
           summary['paired_analytic_differences'] if r['noise_ratio'] == .03)
axes[0].text(.04, .72,
    f"At 3% noise: paired MSE gap = {gap['mean']:.3f}\n"
    f"95% CI [{gap['ci95'][0]:.3f}, {gap['ci95'][1]:.3f}]",
    transform=axes[0].transAxes, fontsize=9,
    bbox=dict(boxstyle='round,pad=.4', facecolor='white', edgecolor='#D5D5D5'))
axes[0].annotate('Always predict the known mean: MSE 1', (4.8, 1),
                 xytext=(4.8, 1.006), fontsize=8, ha='center', color='#555555')
axes[0].annotate('Original-input Bayes floor: MSE 0.8', (5, .8),
                 xytext=(5, .807), fontsize=8, ha='center', color='#555555')

settings = [(512, 'raw'), (512, 'whitened'), (2048, 'raw'), (2048, 'whitened')]
for method, shift in [('random', -.12), ('spectral', .12)]:
    rows = [next(r for r in summary['probes'] if r['method'] == method and
                 r['noise_ratio'] == 0 and r['labels'] == labels and
                 r['preprocessing'] == mode) for labels, mode in settings]
    y = np.array([r['weak_test_mse']['mean'] for r in rows])
    interval = np.array([r['weak_test_mse']['ci95'] for r in rows])
    axes[1].errorbar(np.arange(4)+shift, y, yerr=np.abs(interval.T-y),
                     fmt=markers[method], color=colors[method], capsize=4,
                     markersize=6, linewidth=1.3)
axes[1].set_xticks(range(4), ['512\nRaw', '512\nWhitened',
                            '2,048\nRaw', '2,048\nWhitened'])
axes[1].set_xlim(-.5, 3.5)
axes[1].set_xlabel('Fitting labels and feature preprocessing')
axes[1].set_title('B  Learned ridge probes, no added noise', loc='left', fontweight='bold')
axes[1].text(.98, .95, '4,096 validation + 8,192 test objects',
             transform=axes[1].transAxes, ha='right', va='top', fontsize=9)
axes[1].text(.5, .34, 'Train-only whitening removes the gap',
             transform=axes[1].transAxes, ha='center', fontsize=9, color='#333333')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, 1.01),
           ncol=2, frameon=False)
fig.text(.5, .012,
    '128-dimensional linear encoders; 10 paired seeds. Error bars: 95% t intervals over seeds. '
    'Noise is an explicit robustness scenario.',
    ha='center', fontsize=9)
fig.tight_layout(rect=(0, .055, 1, .93), w_pad=2.4)
for extension in ['png', 'pdf']:
    fig.savefig(HERE/f'downstream_cost.{extension}', dpi=220, bbox_inches='tight')
plt.close(fig)

report_path = HERE/'REPORT.md'
report = report_path.read_text()
section = '''## Figure

![Downstream cost of linear near-collapse](downstream_cost.png)

[Download PDF](downstream_cost.pdf). Left: population-optimal weak-factor MSE
against independent Gaussian noise added to the representation. The noise axis
is a percentage of representation RMS; error bars are 95% t intervals over the
ten paired checkpoint seeds, and the annotation gives the paired method-gap
interval at 3% noise. Right: held-out weak-factor MSE of validation-tuned ridge
probes with no added noise. Whitening uses only the fitting features. The
512/2,048 fitting labels are additional to 4,096 validation labels; testing uses
8,192 independent labeled objects. Dashed and dotted lines mark the noiseless
input's population Bayes MSE (0.8) and always predicting the known mean (1).

'''
if '## Figure\n' not in report:
    report = report.replace('## Protocol\n', section+'## Protocol\n')
    report = report.replace('```\n\nUse a fresh output directory',
        '.venv/bin/python SIGReg/results/linear_downstream_20261101/plot_results.py\n'
        '```\n\nUse a fresh output directory')
report = report.replace('original noiseless input', 'original input before added representation noise')
report = report.replace('the noiseless\ninput\'s population Bayes MSE', 'the original\ninput\'s population Bayes MSE')
report_path.write_text(report)
manifest = dict(summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                plot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                matplotlib=matplotlib.__version__,
                outputs=['downstream_cost.png', 'downstream_cost.pdf'])
(HERE/'figure_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps(manifest, indent=2))
