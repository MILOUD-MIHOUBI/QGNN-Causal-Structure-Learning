"""Check a QGNN reviewer run folder for completeness and consistency.
Usage: python review_completion_audit.py --results-dir results/reviewer_full_70epochs_v2
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--results-dir',required=True)
p.add_argument('--require-full',action='store_true',help='Require all six variants, five seeds and all selected graph IDs')
a=p.parse_args()
base=Path(a.results_dir)
settings=base/'settings.json'
if not settings.exists():sys.exit(f'ERROR: missing settings.json: {settings}')
cfg=json.loads(settings.read_text(encoding='utf8'))
variants=cfg['variants']; seeds=[int(x) for x in cfg['seeds']]
graphs=[(g['benchmark'],g['id']) for g in cfg['dataset_signatures']]
expected={(b,g,v,s) for b,g in graphs for v in variants for s in seeds}
found={}; errors=[]
for file in (base/'runs').glob('*/result.json'):
    try:
        r=json.loads(file.read_text(encoding='utf8'))
        key=(r['benchmark'],r['graph_id'],r['variant'],int(r['seed']))
        required=['predictions.csv','loss_history.csv']
        if not all((file.parent/n).is_file() for n in required):
            errors.append(f'Incomplete auxiliary CSVs: {file.parent}')
            continue
        pred=pd.read_csv(file.parent/'predictions.csv')
        hist=pd.read_csv(file.parent/'loss_history.csv')
        if hist.empty or not {'epoch','train_loss','val_loss'}.issubset(hist.columns):
            errors.append(f'Invalid loss history: {file.parent}')
        if not {'partition','edge_index','y_true','probability','predicted_label'}.issubset(pred.columns):
            errors.append(f'Invalid predictions: {file.parent}')
        else:
            if pred.duplicated(['edge_index']).any():errors.append(f'Duplicate edges: {file.parent}')
            if not pred['probability'].between(0,1).all():errors.append(f'Invalid probabilities: {file.parent}')
            if set(pred['partition'])!={'train','val','test'}:errors.append(f'Missing partition: {file.parent}')
            ntest=int((pred.partition=='test').sum())
            if ntest!=int(r['test_n_edges']):errors.append(f'Test n_edges mismatch: {file.parent}')
        if key in found:errors.append(f'Duplicate key: {key}')
        found[key]=r
    except Exception as exc:errors.append(f'{file}: {exc!r}')
missing=sorted(expected-set(found))
extra=sorted(set(found)-expected)
coverage={'results_dir':str(base),'expected_runs':len(expected),'completed_runs':len(expected & set(found)),
          'missing_runs':len(missing),'extra_runs':len(extra),'error_count':len(errors),
          'variants':variants,'seeds':seeds,'graph_count':len(graphs),
          'ready_for_scientific_review':False}
full_variant=set(['quantum','classical','classical_matched','noent','shallow','linear_readout'])
coverage['campaign_complete']=not missing and not errors and not extra
coverage['all_six_variants_present']=full_variant.issubset(set(variants))
coverage['ready_for_scientific_review']=coverage['campaign_complete'] and (not a.require_full or (coverage['all_six_variants_present'] and len(seeds)>=5 and len(graphs)>=46))
(base/'completion_audit.json').write_text(json.dumps(coverage,indent=2),encoding='utf8')
pd.DataFrame([{'benchmark':k[0],'graph_id':k[1],'variant':k[2],'seed':k[3]} for k in missing],columns=['benchmark','graph_id','variant','seed']).to_csv(base/'missing_runs.csv',index=False)
(base/'audit_errors.txt').write_text('\n'.join(errors)+'\n',encoding='utf8')
print(json.dumps(coverage,indent=2))
if missing:print('Example missing runs:',missing[:5])
if errors:print('First errors:',errors[:5])
if not coverage['ready_for_scientific_review']:
    sys.exit('INCOMPLETE: see completion_audit.json / missing_runs.csv / audit_errors.txt')
print('CAMPAIGN DATA COMPLETE: methodological validity and reviewer claims still require expert review.')
