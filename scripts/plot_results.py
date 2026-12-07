"""Portable plots from archived numerical evidence; original layouts are separate."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['Risk-only','Direct-IF MLP','Multi-task direct head','Multi-task factorized','R2']
METRICS = [('irrecoverable_failure','UIF'),('task_success','Task success'),('reads','Verification calls / decision')]
COLORS = ['#8c939f','#de9858','#9983b5','#65a293','#315b84']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs'/'figures')
    parser.add_argument('--bootstrap-samples',type=int,default=2000)
    args = parser.parse_args()
    if args.bootstrap_samples<100:
        parser.error('Use at least 100 bootstrap draws')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        parser.error('Install optional plotting dependencies: python -m pip install -r requirements-plot.txt')
    args.output.mkdir(parents=True,exist_ok=True)
    raw = ROOT/'data/paper_acceptance/reviewer_response/recoverability_permutation_core_result_rows.jsonl'
    groups = defaultdict(list)
    for line in raw.open(encoding='utf-8'):
        row = json.loads(line)
        if row['method'] in METHODS:
            groups[row['method']].append(row)
    families = sorted({r['family_id'] for rs in groups.values() for r in rs})
    # Keep every observation of a family together, including repeated splits.
    cells = {(m,f):[r for r in groups[m] if r['family_id']==f] for m in METHODS for f in families}
    points = {}
    for m in METHODS:
        for key,_ in METRICS:
            mean = sum(r[key] for r in groups[m])/len(groups[m])
            rng = random.Random(49371)
            block_totals = {f:(len(cells[m,f]),sum(r[key] for r in cells[m,f])) for f in families}
            draws = []
            for _ in range(args.bootstrap_samples):
                chosen = [block_totals[families[rng.randrange(len(families))]] for _ in families]
                draws.append(sum(s for _,s in chosen)/sum(n for n,_ in chosen))
            draws.sort()
            points[m,key] = mean,draws[int(.025*len(draws))],draws[int(.975*len(draws))]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes = plt.subplots(1,3,figsize=(13,4.8))
    labels = ['Risk-only','Direct-IF\nMLP','Shared\ndirect','Shared\nfactorized','R²-CTRL']
    for ax,(key,label) in zip(axes,METRICS):
        means = [points[m,key][0] for m in METHODS]
        errors = [[points[m,key][0]-points[m,key][1] for m in METHODS],
                  [points[m,key][2]-points[m,key][0] for m in METHODS]]
        ax.bar(range(len(METHODS)),means,color=COLORS,yerr=errors,capsize=3)
        ax.set_xticks(range(len(METHODS)),labels,rotation=20,ha='right')
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('Archived matched-safety policies')
    fig.text(.5,.025,'95% marginal bootstrap intervals over unique families; paired effects are reported separately.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.95))
    save(fig,args.output/'main_policy_comparison')
    plt.close(fig)
    report = json.loads((ROOT/'results/paper_acceptance/reviewer_response/long_horizon_matched_safety.json').read_text(encoding='utf-8'))
    fig,axes = plt.subplots(1,3,figsize=(12,3.8))
    for ax,(key,label) in zip(axes,[('uif','UIF'),('task_success','Task success'),('reads_per_decision','Verification calls / decision')]):
        for method,color in [('Risk-only',COLORS[0]),('R2',COLORS[-1])]:
            rows = sorted([r for r in report['budget_summary'] if r['method']==method],key=lambda r:r['budget'])
            ax.plot([r['budget'] for r in rows],[r[key] for r in rows],marker='o',label=method,color=color)
        ax.set_xlabel('Recovery budget B')
        ax.set_ylabel(label)
        ax.set_xticks([1,2,4,8])
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    fig.suptitle('Finite-graph budget diagnostic')
    fig.text(.5,.02,'Each B uses its own failure criterion and development-selected policy; not equal absolute safety across budgets.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.07,1,.94))
    save(fig,args.output/'budget_diagnostic')
    plt.close(fig)
    with (args.output/'main_policy_points.csv').open('w',newline='',encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['method','metric','mean','unique_family_ci95_low','unique_family_ci95_high'])
        for (method,key),values in points.items():
            writer.writerow([method,key,*values])
    (args.output/'plot_metadata.json').write_text(json.dumps({'source':str(raw.relative_to(ROOT)),
        'bootstrap_samples':args.bootstrap_samples,'seed':49371,'family_clusters':len(families),
        'scope':'New layouts from archived records, not exact paper Figure 2/3 reconstruction',
        'main_intervals':'Marginal unique-family 95% bootstrap; not the original run-family scheme',
        'budget_lines':'Archived point estimates; no new budget confidence intervals'},indent=2),encoding='utf-8')
    print(f'Wrote two figures in SVG/PDF/PNG, plotted CSV and metadata to {args.output}')


def save(fig,stem):
    for extension in ['svg','pdf','png']:
        fig.savefig(stem.with_suffix('.'+extension),dpi=300,bbox_inches='tight')


if __name__=='__main__':
    main()
