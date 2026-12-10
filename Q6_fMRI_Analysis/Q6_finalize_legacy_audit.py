#!/usr/bin/env python3
# Q6: non-training legacy audit plus verified Q12 table (Python standard library only).
# Place this file in Q6_fMRI_Analysis and run: python .\Q6_finalize_legacy_audit.py
import csv
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
HOME = Path.home()
SCAN_ROOTS = [PROJECT, HOME / 'Desktop', HOME / 'Documents', HOME / 'Downloads']
REPORT = HERE / 'Q6_legacy_reconciliation_report.txt'
Q12_TEX = HERE / 'Q6_verified_Q12_comparison.tex'
Q12_CSV = HERE / 'Q6_verified_Q12_comparison.csv'
LEGACY_CSV = HERE / 'Q6_found_legacy_file_metrics.csv'
CANDIDATES = HERE / 'Q6_historical_candidates.txt'
Q12_IN = PROJECT / 'results' / 'Q12F6_six_model_comparison' / 'results_192.csv'

IGNORED_DIRS = {
    '.git', '.venv', 'venv', 'env', '__pycache__', '.ipynb_checkpoints',
    'node_modules', '.conda', 'site-packages', '__MACOSX', 'datasets', 'Dataset_FMRI',
    'Treated_Ground_Truth', 'returns', 'OneDriveTemp', '.cache',
}
LEGACY_FILES = {'metrics.txt', 'agg_metrics_fmri.txt', 'adjacency_pred_bin.csv', 'adjacency_gt.csv'}
EVIDENCE_REGEX = re.compile(r'(?<![0-9])(?:0\.82(?:00)?|0\.76(?:00)?|0\.9791|0\.62)(?![0-9])', re.I)
F1_REGEX = re.compile(r'(?:f1|f-score|f_measure|f-score)', re.I)
SOURCE_EXTS = {'.txt', '.log', '.json', '.md', '.ipynb', '.csv', '.tex'}


def walk_files(paths):
    seen_paths = set()
    for root in paths:
        if not root.is_dir():
            continue
        for folder, dirs, files in os.walk(str(root), followlinks=False):
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.startswith('$')]
            for name in files:
                p = Path(folder) / name
                key = str(p).lower()
                if key not in seen_paths:
                    seen_paths.add(key)
                    yield p


def parse_metrics(path):
    try:
        data = path.read_text(encoding='utf-8-sig', errors='replace')
    except Exception:
        return None
    m = {}
    for line in data.splitlines():
        if ':' not in line:
            continue
        k, v = line.split(':', 1)
        k = k.strip().lower()
        if k in {'tp', 'tn', 'fp', 'fn', 'f1', 'precision', 'recall', 'accuracy'}:
            try:
                m[k] = float(v.strip())
            except ValueError:
                pass
    if not all(k in m for k in ('tp','tn','fp','fn')):
        return None
    total = sum(m[k] for k in ('tp','tn','fp','fn'))
    if total <= 0:
        return None
    denom = 2*m['tp'] + m['fp'] + m['fn']
    calc_f1 = (2*m['tp']/denom) if denom else 0.0
    f1 = m.get('f1', calc_f1)
    n = math.isqrt(round(total))
    if n*n != round(total):
        n = None
    return dict(path=str(path), folder=path.parent.name, f1=f1, computed_f1=calc_f1,
                n_nodes=n, n_edges=int(total), **{k:int(m[k]) for k in ('tp','tn','fp','fn')})


def legacy_summary(records):
    lines=[]
    lines.append('=== HISTORICAL FILE-LEVEL METRICS ===')
    lines.append(f'Number of per-file metrics found: {len(records)}')
    if not records:
        lines += ['No historical metrics.txt containing TP,TN,FP,FN was found in searched directories.',
                  'EXACT numerical reconstruction of 0.9791 and 0.62 is NOT established.',
                  'Original aggregation code establishes only the weighting formula (n_nodes**2).']
        return lines
    with LEGACY_CSV.open('w', newline='', encoding='utf-8') as f:
        wr=csv.DictWriter(f, fieldnames=list(records[0]))
        wr.writeheader(); wr.writerows(records)
    s=sum(r['n_edges'] for r in records)
    unw=mean(r['f1'] for r in records)
    weighted=sum(r['f1']*r['n_edges'] for r in records)/s
    TP=sum(r['tp'] for r in records); FP=sum(r['fp'] for r in records); FN=sum(r['fn'] for r in records)
    pooled=(2*TP/(2*TP+FP+FN)) if (2*TP+FP+FN) else 0.0
    lines += [f'Unweighted file mean F1: {unw:.6f}',
              f'Edge-count-weighted file mean F1: {weighted:.6f}',
              f'Pooled counts (micro) F1 (different statistic): {pooled:.6f}',
              f'Original benchmark requires 28 fMRI files; located count={len(records)}.',
              f'Difference to historical unweighted 0.9791: {unw-0.9791:+.6f}',
              f'Difference to approximate historical weighted 0.62: {weighted-0.62:+.6f}']
    by_n=defaultdict(list)
    for r in records:
        by_n[r['n_nodes']].append(r)
    lines.append('Node-count stratification (mean of file F1, contribution to weighted aggregate):')
    for n, rr in sorted(by_n.items(), key=lambda q:(q[0] is None,q[0] or 0)):
        sw=sum(r['n_edges'] for r in rr)
        group=sum(r['f1']*r['n_edges'] for r in rr)/sw
        lines.append(f' n_nodes={n}, files={len(rr)}, unweighted_mean={mean(r["f1"] for r in rr):.6f}, edge_weighted_group_mean={group:.6f}, weight_fraction={sw/s:.6f}')
    if len(records)!=28:
        lines.append('WARNING: historical 28-file aggregate is not reproduced, since the number of files differs from 28.')
    mismatches=[r for r in records if abs(r['f1']-r['computed_f1'])>1e-3]
    if mismatches:
        lines.append(f'WARNING: {len(mismatches)} stored F1 values differ from TP/FP/FN-derived F1 by more than 1e-3.')
        lines.extend(f' - {r["path"]}' for r in mismatches[:10])
    return lines


def q12_table():
    lines=['=== Q12 TABLE VERIFICATION (NO TRAINING) ===']
    if not Q12_IN.is_file():
        lines.append(f'Q12 source missing: {Q12_IN}')
        return lines
    with Q12_IN.open(newline='', encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    req={'benchmark','graph_id','variant','seed','test_f1','test_average_precision','test_auroc'}
    if not data or not req.issubset(data[0]):
        lines.append(f'Missing required columns; got: {list(data[0]) if data else "empty"}')
        return lines
    if len(data)!=192:
        lines.append(f'WARNING: expected 192 rows, got {len(data)}; no LaTeX emitted.')
        return lines
    variants=['q9_quantum_mp','q9_quantum_nomp','q9_classical_mp','q9_classical_nomp','q9_classical_matched_mp','q9_classical_matched_nomp']
    names=['Quantum + MP','Quantum without MP','Classical + MP','Classical without MP','Classical Matched + MP','Classical Matched without MP']
    params=[613,345,749,481,613,345]
    groups=defaultdict(list)
    graphs=defaultdict(set)
    for row in data:
        try:
            bk=row['benchmark']; gp=row['graph_id']; v=row['variant']; seed=int(float(row['seed']))
            if bk not in ('fMRI','FinanceCPT') or v not in variants or seed not in (11,22):
                lines.append(f'Unexpected row identifiers: {bk}, {v}, {seed}; no LaTeX emitted.')
                return lines
            vals=[float(row[c]) for c in ('test_f1','test_average_precision','test_auroc')]
            if not all(math.isfinite(x) for x in vals):
                raise ValueError('nonfinite')
        except (ValueError,KeyError) as e:
            lines.append(f'Invalid source row: {e}; no LaTeX emitted.')
            return lines
        groups[(bk,gp,v)].append((seed, vals))
        graphs[bk].add(gp)
    if len(graphs['fMRI'])!=7 or len(graphs['FinanceCPT'])!=9 or len(groups)!=96:
        lines.append(f'Unexpected graph/groups: fMRI={len(graphs["fMRI"])}, FinanceCPT={len(graphs["FinanceCPT"])}, groups={len(groups)}; no LaTeX emitted.')
        return lines
    for k, runs in groups.items():
        if len(runs)!=2 or {r[0] for r in runs}!={11,22}:
            lines.append(f'Unexpected seed coverage: {k} {runs}; no LaTeX emitted.')
            return lines
    averages={}
    for bk in ('fMRI','FinanceCPT'):
        for v in variants:
            per_graph=[]
            for g in sorted(graphs[bk]):
                rr=groups.get((bk,g,v))
                if not rr:
                    lines.append(f'Missing graph {bk} {g} {v}'); return lines
                per_graph.append([mean([run[1][m] for run in rr]) for m in range(3)])
            averages[(bk,v)]=[mean([p[m] for p in per_graph]) for m in range(3)]
    lines.append('Validated 192 rows, 16 graph IDs, six architectures, two seeds.')
    for bk in ('fMRI','FinanceCPT'):
        lines.append(f'  {bk}:')
        for v in variants:
            z=averages[(bk,v)]
            lines.append(f'    {v:30s} F1={z[0]:.4f}, AP={z[1]:.4f}, AUROC={z[2]:.4f}')
    # Correct LaTex with actual averaged data, never hardcoded test values.
    tex=[r'\begin{table*}[t]',r'\centering',
         r'\caption{Controlled Quantum--Classical Comparison Under the Primary Q12 Evaluation Protocol}',
         r'\label{tab:quantum_classical_comparison}',
         r'\resizebox{\textwidth}{!}{%',
         r'\begin{tabular}{llcccc}',r'\hline',
         r'\textbf{Benchmark} & \textbf{Architecture} & \textbf{Parameters} & \textbf{F1} & \textbf{AP} & \textbf{AUROC} \\',
         r'\hline']
    out_rows=[]
    for bk in ('fMRI','FinanceCPT'):
        tex.append(r'\multicolumn{6}{l}{\textit{'+bk+r' Benchmark ('+str(len(graphs[bk]))+r' Distinct Graph Structures)}} \\')
        tex.append(r'\hline')
        highs=[max(averages[(bk,v)][i] for v in variants) for i in range(3)]
        for v,name,p in zip(variants,names,params):
            z=averages[(bk,v)]
            cells=[(r'\textbf{'+f'{z[i]:.4f}'+'}' if abs(z[i]-highs[i])<1e-9 else f'{z[i]:.4f}') for i in range(3)]
            tex.append(' & '.join([bk, name, str(p)]+cells)+r' \\')
            out_rows.append(dict(benchmark=bk,variant=v,architecture=name,parameters=p,f1=f'{z[0]:.6f}',ap=f'{z[1]:.6f}',auroc=f'{z[2]:.6f}'))
        tex.append(r'\hline')
    tex += [r'\end{tabular}',r'}',
            r'\parbox{\textwidth}{\footnotesize\textit{Note:} Q12 primary evaluation: 7 fMRI and 9 FinanceCPT distinct graph structures, 2 random seeds (11 and 22), 6 architectures (192 training runs). Metrics are first averaged across seeds per structure, then across structures. Bold values indicate the highest value for each metric within each benchmark. This table does not describe the historical 28-file in-sample reconstruction experiments.}',
            r'\end{table*}']
    Q12_TEX.write_text('\n'.join(tex)+'\n',encoding='utf-8')
    with Q12_CSV.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(out_rows[0]));w.writeheader();w.writerows(out_rows)
    lines.append(f'Created verified Q12 LaTeX table: {Q12_TEX}')
    return lines


def search_candidates(files):
    found=[]
    for path in files:
        if path.suffix.lower() not in SOURCE_EXTS or path.name.lower() in LEGACY_FILES:
            continue
        # Ignore generated report, large files and raw series.
        if path.name in {REPORT.name,Q12_TEX.name,Q12_CSV.name,LEGACY_CSV.name,CANDIDATES.name}:
            continue
        try:
            n=path.stat().st_size
            if n>7_000_000 or n==0:
                continue
            source=path.read_text(encoding='utf-8-sig',errors='replace')
        except (OSError,UnicodeError):
            continue
        if not F1_REGEX.search(source):
            continue
        matched=0
        for m in EVIDENCE_REGEX.finditer(source):
            l=max(0,m.start()-500); r=min(len(source),m.end()+500)
            around=source[l:r]
            if not F1_REGEX.search(around):
                continue
            excerpt=' '.join(around.replace('\\n',' ').split())[:330]
            label='MANUSCRIPT/CODE (not experimental proof)' if path.suffix.lower() in ('.tex','.py') else 'POTENTIAL EVIDENCE - needs inspection'
            found.append(f'{label} | value={m.group(0)} | file={path}\n  {excerpt}')
            matched+=1
            if matched>=3 or len(found)>=75: break
        if len(found)>=75: break
    CANDIDATES.write_text('\n\n'.join(found) if found else 'No f1-related matches around values 0.82/0.76/0.9791/0.62 detected.\n', encoding='utf-8')
    return [f'Candidate excerpts written to: {CANDIDATES}',f'Number of candidate excerpts (unverified): {len(found)}',
            'NOTE: An occurrence in a manuscript, notebook code, or other draft is NOT proof of experimental results.']


def main():
    print('Q6 LEGACY & Q12 AUDIT — NO TRAINING')
    print('Searched directories:', ', '.join(str(p) for p in SCAN_ROOTS if p.is_dir()))
    files=list(walk_files(SCAN_ROOTS))
    old_metrics=[]; historical_aggregates=[]; pred_files=[]
    for path in files:
        n=path.name.lower()
        if n=='metrics.txt':
            rec=parse_metrics(path)
            if rec: old_metrics.append(rec)
        if n=='agg_metrics_fmri.txt':
            historical_aggregates.append(path)
        if n in ('adjacency_pred_bin.csv','adjacency_gt.csv'):
            pred_files.append(path)
    lines=['Q6 LEGACY & Q12 AUDIT — READ ONLY',
           'This is a provenance search and data re-aggregation, NOT a new model training.',
           f'Project: {PROJECT}',f'Filesystem files examined: {len(files)}',
           f'Original aggregated reports found: {len(historical_aggregates)}',
           *[f' - {p}' for p in historical_aggregates[:30]],
           f'Historical prediction/GT files found: {len(pred_files)}',
           *[f' - {p}' for p in pred_files[:20]],'']
    # Prevent silently combining unrelated runs.
    fmri=[r for r in old_metrics if ('fmri' in r['path'].lower() or 'timeseries' in r['path'].lower())]
    if old_metrics and not fmri:
        lines.append(f'Located {len(old_metrics)} metric files but none clearly scoped to fMRI. They are NOT pooled. Paths:')
        lines.extend(f' - {r["path"]}' for r in old_metrics[:30])
    lines+=legacy_summary(fmri)
    lines+=['']+q12_table()
    lines+=['']+search_candidates(files)
    lines+=['','FINAL DECISION GUIDE:',
            '- If 28 original fMRI metrics.txt with matching protocol exist, numerical verification is possible.',
            '- If not, the original aggregation method can be explained, but 0.9791 vs 0.62 cannot be exactly independently reproduced.',
            '- The 0.82 / 0.76 claims require a separate source run with the same aggregation and testing protocol; do not mix them with Q12.',
            '- Preserve original files and do not claim high historical F1 generalizes: old train_fmri.py evaluated trained-on adjacency.']
    REPORT.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nReport: {REPORT}')

if __name__=='__main__':
    main()
