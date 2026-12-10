"""Generate only figures supported by completed experiment records.
Usage: python make_qgnn_review_figures.py --data-dir datasets --results-dir results/reviewer_classical_preliminary_3seeds
For final paper, pass final results dir AFTER all quantum/ablation runs are complete.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc, confusion_matrix

parser=argparse.ArgumentParser()
parser.add_argument('--data-dir',default='datasets')
parser.add_argument('--results-dir',required=True)
parser.add_argument('--output',default=None)
args=parser.parse_args()
base=Path(args.results_dir);out=Path(args.output) if args.output else base/'figures'
out.mkdir(parents=True,exist_ok=True)
results=pd.read_csv(base/'results.csv')
results=results.drop_duplicates(['benchmark','graph_id','variant','seed'])
assert results[['benchmark','graph_id','variant','seed']].notna().all().all()
manifest=[]

def fig_save(name):
    plt.tight_layout(); p=out/(name+'.png');plt.savefig(p,dpi=260,bbox_inches='tight');plt.close();manifest.append(str(p.name))

def group_id(row):
    if row['benchmark']=='FinanceCPT':
        return row['graph_id'].split('_returns')[0]
    sim=row['graph_id'].replace('timeseries','sim')
    path=Path(args.data_dir)/'FMRI'/'Treated_Ground_Truth'/sim/'adjacency_matrix.csv'
    if not path.exists():raise FileNotFoundError(f'Ground truth required for fMRI cluster assignment: {path}')
    arr=pd.read_csv(path,header=None).to_numpy(dtype=np.int8)
    return 'adj_'+hashlib.sha256(arr.tobytes()).hexdigest()[:12]
results['independent_structure']=results.apply(group_id,axis=1)

# Confidence intervals based on independent graph structures, after averaging periods/seeds.
by_struct=results.groupby(['benchmark','independent_structure','variant'],as_index=False).agg(
    test_f1=('test_f1','mean'),test_auroc=('test_auroc','mean'),test_average_precision=('test_average_precision','mean'),
    training_seconds=('training_seconds','mean'),best_epoch=('best_epoch','mean'))
by_struct.to_csv(out/'structure_level_results.csv',index=False)

def bootstrap_95(values,B=2000,seed=123):
    vals=np.asarray(values,dtype=float);vals=vals[np.isfinite(vals)]
    if len(vals)<2:return float('nan'),float('nan')
    rng=np.random.default_rng(seed)
    boots=rng.choice(vals,size=(B,len(vals)),replace=True).mean(axis=1)
    return map(float,np.quantile(boots,[0.025,0.975]))

summary=[]
for (benchmark,variant),sub in by_struct.groupby(['benchmark','variant']):
    row={'benchmark':benchmark,'variant':variant,'n_independent_structures':len(sub)}
    for metric in ('test_f1','test_auroc','test_average_precision','training_seconds'):
        row[f'{metric}_mean']=float(sub[metric].mean())
        lo,hi=bootstrap_95(sub[metric].values)
        row[f'{metric}_ci_low']=lo;row[f'{metric}_ci_high']=hi
    summary.append(row)
summary=pd.DataFrame(summary)
summary.to_csv(out/'model_summary_structure_bootstrap.csv',index=False)
print('SUMMARY\n',summary.to_string(index=False))

# Figure: benchmark mean metrics and bootstrapped CI
for metric in ('test_f1','test_auroc','test_average_precision'):
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    for ax,bench in zip(axes,['fMRI','FinanceCPT']):
        sub=summary[summary.benchmark==bench]
        xx=np.arange(len(sub))
        means=sub[f'{metric}_mean'].values
        lo=sub[f'{metric}_ci_low'].values;hi=sub[f'{metric}_ci_high'].values
        errors=np.vstack([np.maximum(0,means-lo),np.maximum(0,hi-means)])
        ax.bar(xx,means,alpha=.8)
        if len(sub)>1:ax.errorbar(xx,means,yerr=errors,fmt='none',ecolor='black',capsize=3)
        ax.set_xticks(xx,sub.variant,rotation=15)
        ax.set_ylim(0,1);ax.set_title(bench);ax.set_ylabel(metric.replace('test_','').upper())
    fig.suptitle(f'Model comparisons: {metric} (structure-level 95% bootstrap CI)')
    fig_save('review_'+metric+'_by_benchmark')

# fMRI by number of variables
fmri=results[results.benchmark=='fMRI']
if len(fmri):
    by_n=fmri.groupby(['n_vars','variant'],as_index=False).agg(mean_f1=('test_f1','mean'),sd_f1=('test_f1','std'),n=('test_f1','size'),mean_ap=('test_average_precision','mean'))
    by_n.to_csv(out/'fmri_by_graph_size.csv',index=False)
    for metric in ('mean_f1','mean_ap'):
        fig,ax=plt.subplots(figsize=(8,4.5))
        for variant,s in by_n.groupby('variant'):
            ax.plot(s.n_vars,s[metric],marker='o',label=variant)
        ax.set(xlabel='fMRI graph size (number of nodes)',ylabel=metric,title=f'fMRI performance by graph size: {metric}')
        ax.set_ylim(0,1);ax.legend();fig_save('review_fmri_size_'+metric)

# Time comparison (log y)
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,bench in zip(axes,['fMRI','FinanceCPT']):
    sub=summary[summary.benchmark==bench]
    ax.bar(sub.variant,sub.training_seconds_mean)
    ax.set_yscale('log');ax.set(ylabel='Seconds (log scale)',title=f'{bench} — CPU training runtime')
    ax.tick_params(axis='x',rotation=15)
fig_save('review_runtime_log')

# The predictions are held-out edges within an existing graph; plots never compare graph held-out.
exemplar='timeseries2'
variants=sorted(results[(results.benchmark=='fMRI')&(results.graph_id==exemplar)&(results.seed==11)].variant.unique())
if variants:
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for variant in variants:
        rid=f'fMRI__{exemplar}__{variant}__seed11'
        p=base/'runs'/rid/'predictions.csv'
        if not p.exists():continue
        t=pd.read_csv(p);t=t[t.partition=='test']; y=t.y_true.values;s=t.probability.values
        if len(np.unique(y))!=2:continue
        fpr,tpr,_=roc_curve(y,s);pre,rec,_=precision_recall_curve(y,s)
        axes[0].plot(fpr,tpr,marker='o',label=f'{variant} (AUC={auc(fpr,tpr):.3f})')
        axes[1].plot(rec,pre,marker='o',label=variant)
    axes[0].plot([0,1],[0,1],'--',alpha=.6)
    axes[0].set(xlabel='FPR',ylabel='TPR',title='ROC on test edges')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision–Recall on test edges')
    for ax in axes:ax.legend(fontsize=8)
    fig.suptitle(f'Pilot diagnostic (fMRI {exemplar}, seed 11; 18 test edges)')
    fig_save('review_example_roc_pr')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for variant in variants:
        p=base/'runs'/f'fMRI__{exemplar}__{variant}__seed11'/'loss_history.csv'
        if not p.exists():continue
        h=pd.read_csv(p)
        ax.plot(h.epoch,h.val_loss,label=f'{variant} val')
    ax.set(xlabel='Epoch',ylabel='Validation weighted BCE',title='Best-checkpoint selection diagnostic')
    ax.legend();fig_save('review_example_validation_loss')

# Confusion matrices for representative per-graph prediction files
for variant in variants:
    p=base/'runs'/f'fMRI__{exemplar}__{variant}__seed11'/'predictions.csv'
    if not p.exists():continue
    t=pd.read_csv(p);t=t[t.partition=='test']
    cm=confusion_matrix(t.y_true,t.predicted_label,labels=[0,1])
    fig,ax=plt.subplots(figsize=(4.5,4))
    im=ax.imshow(cm,cmap='Greys')
    for (i,j),val in np.ndenumerate(cm):ax.text(j,i,str(val),ha='center',va='center')
    ax.set_xticks([0,1],['negative','positive']);ax.set_yticks([0,1],['negative','positive'])
    ax.set(xlabel='Prediction',ylabel='Reference',title=f'Pilot confusion: {variant}, {exemplar}')
    fig_save('review_confusion_'+variant)

# if full-models present, build ablation summary
abls={'quantum','noent','shallow','linear_readout'}
if abls.issubset(set(results.variant)):
    for bench in ['fMRI','FinanceCPT']:
        sub=summary[(summary.benchmark==bench)&(summary.variant.isin(abls))]
        fig,ax=plt.subplots(figsize=(8,4.5))
        ax.bar(sub.variant,sub.test_average_precision_mean)
        ax.set(ylabel='Structure-level mean average precision',title=f'Quantum ablations — {bench}')
        fig_save('review_ablation_'+bench)

# Manifest and coverage report
expected_variants=['quantum','classical','classical_matched','noent','shallow','linear_readout']
coverage={'total_completed_rows':int(len(results)),'benchmarks':results.groupby('benchmark').graph_id.nunique().to_dict(),
          'variants_completed':sorted(results.variant.unique().tolist()),
          'variants_missing_for_full_paper':sorted(set(expected_variants)-set(results.variant)),
          'figures':manifest,
          'warnings':['Results are transductive held-out EDGE benchmarks, not unseen graphs.',
                      'Bootstrap units cluster shared causal structures across FMRI repeated adjacency patterns and FinanceCPT periods; seeds averaged.',
                      'These are preliminary unless all variants are complete and protocol/hyperparameters scientifically approved.',
                      'Graph zeros treated as negatives; no-cause controls not in training.']}
(out/'COVERAGE.json').write_text(json.dumps(coverage,indent=2),encoding='utf-8')
(out/'FIGURES_MANIFEST.txt').write_text('\n'.join(manifest)+'\n',encoding='utf-8')
print('Created',len(manifest),'plots at',out)
