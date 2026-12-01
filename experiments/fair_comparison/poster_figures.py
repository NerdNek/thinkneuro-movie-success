"""Poster bar chart: the six-feature-set fair comparison (test R², paired bootstrap tests).

Reads results/exp1.json (from exp1_fair_comparison.py) and writes
figures/figB_fair_comparison.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
e1 = json.loads((HERE / 'results' / 'exp1.json').read_text())
out = HERE / 'figures'
out.mkdir(exist_ok=True)

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
GREY, BLUE, ORANGE, GREEN = '#999999', '#0072B2', '#E69F00', '#009E73'

sets = ['budget_only', 'branding_only', 'intrinsic', 'extrinsic', 'combined_minus_branding', 'combined']
labels = ['Budget\nonly', 'Branding\nonly', 'Content\nonly', 'Budget +\nbranding', 'Budget +\ncontent', 'Combined']
colors = [GREY, BLUE, ORANGE, BLUE, ORANGE, GREEN]
x = [0, 1, 2, 3.5, 4.5, 5.5]
r2 = [e1['base'][s][0] for s in sets]

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.bar(x, r2, color=colors, width=0.8)
for xi, v in zip(x, r2):
    ax.text(xi, v + 0.012, f'{v:.2f}', ha='center', fontsize=12)

def bracket(i, j, h, txt):
    ax.plot([i, i, j, j], [h, h + 0.01, h + 0.01, h], color='k', lw=1)
    ax.text((i + j) / 2, h + 0.015, txt, ha='center', fontsize=8)

def fmt(v):
    return f'{v:.2f}'.replace('-', '\u2212')

p_bc = e1['paired']['branding_only - intrinsic']
p_eq = e1['paired']['extrinsic - combined_minus_branding']
p_cb = e1['paired']['combined - extrinsic']
bracket(1, 2, 0.43, f"+{p_bc['dR2']:.2f}, p = {p_bc['p_R2']:.2f}, n.s.")
bracket(3.5, 4.5, 0.57, f"p = {p_eq['p_R2']:.2f}, n.s.")
bracket(3.5, 5.5, 0.66, f"+{p_cb['dR2']:.2f} [{fmt(p_cb['dR2_ci'][0])}, {fmt(p_cb['dR2_ci'][1])}], p = {p_cb['p_R2']:.2f}, n.s.")

ax.set_xticks(x, labels, fontsize=10)
ax.set_ylabel('Test R² (log real revenue)')
ax.set_ylim(0, 0.75)
ax.set_title('Budget does most of the work\n(train <2011-11-06, test n=642; paired bootstrap 95% CI)', fontsize=12)
plt.tight_layout()
plt.savefig(out / 'figB_fair_comparison.png', dpi=300)
print('wrote', out / 'figB_fair_comparison.png')
