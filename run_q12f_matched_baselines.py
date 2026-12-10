"""Q9 experimental prototype: ordered temporal encoder + candidate-graph message passing.
Run from the project root containing datasets/ (do NOT overwrite the original runner).
Example: python -B run_q9_ordered_mp.py --mode full --graph-ids timeseries2 \
  --seeds 11 --epochs 3 --patience 3 --output results/Q9_smoke
This is transductive held-out-edge reconstruction, not graph-held-out generalization,
and not a demonstration of causal-lag inference or quantum advantage.
No ground-truth graph edges are used for message passing.
"""
import argparse, copy, hashlib, json, os, random, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
                             accuracy_score, roc_auc_score, average_precision_score)

# Optional Qiskit dependency: classical models run without it.
try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False

# Avoid very high overhead for CPU-only MLP baselines.
torch.set_num_threads(1)

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    return h.hexdigest()

def canonical_config(cfg):return json.dumps(cfg,sort_keys=True,ensure_ascii=False)

def save_json_atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=True),encoding='utf-8')
    tmp.replace(path)

def safe_slug(s):return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in str(s))

def find_datasets(root):
    pairs = []
    fmri_dir = root / 'FMRI'
    for ts in sorted((fmri_dir / 'Dataset_FMRI').glob('timeseries*.csv')):
        num = ts.stem.replace('timeseries', '')
        adj = fmri_dir / 'Treated_Ground_Truth' / f'sim{num}' / 'adjacency_matrix.csv'
        if adj.exists():
            pairs.append({'benchmark': 'fMRI', 'id': ts.stem,
                          'timeseries': str(ts), 'adjacency': str(adj)})
        else:
            print('Missing fMRI adjacency:', ts.name)
    fin_dir = root / 'FinanceCPT'
    for ts in sorted((fin_dir / 'returns').glob('*.csv')):
        adj = fin_dir / 'Treated_Ground_Truth' / ts.stem / 'adjacency_matrix.csv'
        if adj.exists():
            pairs.append({'benchmark': 'FinanceCPT', 'id': ts.stem,
                          'timeseries': str(ts), 'adjacency': str(adj)})
        else:
            print('Missing FinanceCPT adjacency:', ts.name)
    return pairs


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_numeric_matrix(path):
    data = pd.read_csv(path, header=None).to_numpy(dtype=float)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError(f'Matrice numérique invalide: {path}')
    return data


def load_graph(timeseries_path, adjacency_path, window_size=50, known_mask_path=None):
    data = read_numeric_matrix(timeseries_path)
    adj = read_numeric_matrix(adjacency_path)
    if adj.shape != (data.shape[1], data.shape[1]):
        raise ValueError(f'Adjacence {adj.shape} incompatible avec {data.shape[1]} variables')
    if not np.isin(adj, [0, 1]).all():
        raise ValueError('Adjacence attendue: matrice binaire 0/1')
    known = (read_numeric_matrix(known_mask_path).astype(bool)
             if known_mask_path is not None else np.ones_like(adj, dtype=bool))
    if known.shape != adj.shape:
        raise ValueError('Masque known incompatible avec adjacence')
    windows = []
    for i in range(data.shape[1]):
        series = data[:, i]
        if len(series) >= window_size:
            series = series[-window_size:]
        else:
            series = np.pad(series, (window_size - len(series), 0), mode='edge')
        series = (series - series.mean()) / (series.std() + 1e-8)
        windows.append(np.pi * np.clip(series, -3, 3) / 3.0)
    return torch.tensor(np.stack(windows), dtype=torch.float32), adj.astype(int), known


# Q9: Architecture prototype. Do not interpret as causal identification or a quantum advantage.
# Eight ordered temporal samples are interpolated at fixed locations; unlike grouped RY,
# swapping temporal positions generally changes the resulting input/circuit state.
class Q9OrderedQuantumEncoder(nn.Module):
    def __init__(self, num_qubits=4, depth=2):
        super().__init__()
        self.output_dim = num_qubits
        self.num_qubits = num_qubits
        self.n_time = 8
        x = ParameterVector('x', self.n_time)
        theta = ParameterVector('theta', depth * num_qubits * 3)
        qc = QuantumCircuit(num_qubits, name='OrderedTemporalQ9')
        # Time t is injected in temporal order, with noncommuting RY/RZ rotations.
        # Entangling gates separate temporal pairs to prevent pooling by simple summation.
        for t in range(self.n_time):
            q = t % num_qubits
            if (t % 2) == 0:
                qc.ry(x[t], q)
            else:
                qc.rz(x[t], q)
            if t % 2 == 1:
                qc.cx((q - 1) % num_qubits, q)
        k = 0
        for _ in range(depth):
            for q in range(num_qubits):
                qc.ry(theta[k], q); k += 1
                qc.rz(theta[k], q); k += 1
                qc.rx(theta[k], q); k += 1
            for q in range(num_qubits - 1):
                qc.cz(q, q+1)
        observables = []
        for q in range(num_qubits):
            pauli = ['I'] * num_qubits
            pauli[q] = 'Z'
            observables.append(SparsePauliOp(''.join(reversed(pauli))))
        qnn = EstimatorQNN(circuit=qc, observables=observables,
                           input_params=list(x), weight_params=list(theta),
                           input_gradients=False)
        self.connector = TorchConnector(qnn)
        self.circuit = qc

    def forward(self, windows):
        x = F.interpolate(windows.unsqueeze(1), size=self.n_time,
                          mode='linear', align_corners=False).squeeze(1)
        return self.connector(x)


class Q9OrderedClassicalEncoder(nn.Module):
    def __init__(self, embedding_dim=4):
        super().__init__()
        self.output_dim = embedding_dim
        self.projection = nn.Sequential(nn.Linear(8, 12), nn.Tanh(),
                                        nn.Linear(12, embedding_dim))

    def forward(self, windows):
        x = F.interpolate(windows.unsqueeze(1), size=8,
                          mode='linear', align_corners=False).squeeze(1)
        return self.projection(x)



class Q12FMatchedClassicalEncoder(nn.Module):
    """Classical 8-to-4 temporal encoder, 24 trainable parameters."""
    def __init__(self):
        super().__init__()
        self.output_dim = 4
        self.projection = nn.Sequential(
            nn.Linear(8, 2, bias=False),
            nn.Tanh(),
            nn.Linear(2, 4, bias=False),
        )

    def forward(self, windows):
        x = F.interpolate(
            windows.unsqueeze(1),
            size=8,
            mode="linear",
            align_corners=False
        ).squeeze(1)
        return self.projection(x)


class CandidateGraphMessagePassing(nn.Module):
    # Attention-weighted messages over a fully-connected candidate graph.
    # No ground-truth adjacency, validation edge or test edge is read here.
    def __init__(self, dim=4, hidden_dim=16):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.update = nn.Sequential(nn.Linear(2*dim, hidden_dim),
                                    nn.Tanh(), nn.Linear(hidden_dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, H):
        n, dim = H.shape
        if n < 2: raise ValueError('At least 2 graph nodes required')
        # Each target node i receives messages from source nodes j != i.
        attention_logits = self.query(H) @ self.key(H).T / (dim ** 0.5)
        attention_logits = attention_logits.masked_fill(
            torch.eye(n, device=H.device, dtype=torch.bool), -1e9)
        attention = torch.softmax(attention_logits, dim=1)
        aggregated = attention @ self.value(H)
        return self.norm(H + self.update(torch.cat((H, aggregated), dim=-1)))


class TemporalQGNN(nn.Module):
    def __init__(self, num_vars=None, window_size=50, num_qubits=4, depth=2,
                 hidden_dim=64, variant='q9_quantum_mp', embedding_dim=None):
        super().__init__()
        self.num_vars = num_vars
        dim = 4
        if variant not in ('q9_quantum_mp','q9_quantum_nomp',
                           'q9_classical_mp','q9_classical_nomp',
                           'q9_classical_matched_mp',
                           'q9_classical_matched_nomp'):
            raise ValueError('Unsupported Q9 variant: '+variant)
        if variant.startswith('q9_quantum'):
            self.encoder = Q9OrderedQuantumEncoder(num_qubits=dim, depth=2)
        elif variant.startswith('q9_classical_matched'):
            self.encoder = Q12FMatchedClassicalEncoder()
        else:
            self.encoder = Q9OrderedClassicalEncoder(embedding_dim=dim)
        self.message_passing = CandidateGraphMessagePassing(dim) if variant.endswith('_mp') else None
        self.edge_mlp = nn.Sequential(nn.Linear(2*dim, 32), nn.ReLU(),
                                      nn.Linear(32,1))

    def forward(self, windows):
        H = self.encoder(windows)
        n = H.shape[0]
        if self.num_vars is not None and n != self.num_vars:
            raise ValueError('Unexpected number of variables')
        if self.message_passing is not None:
            H = self.message_passing(H)
        src = H[:,None,:].expand(n,n,-1)
        dst = H[None,:,:].expand(n,n,-1)
        return self.edge_mlp(torch.cat((src,dst),dim=-1)).squeeze(-1)

    def parameter_counts(self):
        count = lambda module: sum(p.numel() for p in module.parameters() if p.requires_grad)
        mp = count(self.message_passing) if self.message_passing is not None else 0
        return {'encoder_params':count(self.encoder),
                'edge_predictor_params':count(self.edge_mlp) + mp,
                'total_params':count(self)}


def edge_split_stratified(adj, known, seed=42, include_diagonal=False):
    rows, cols = np.indices(adj.shape)
    usable = known.astype(bool).copy()
    if not include_diagonal:
        usable &= (rows != cols)
    indices = np.flatnonzero(usable.ravel())
    labels = adj.ravel()[indices]
    positive = indices[labels == 1]
    negative = indices[labels == 0]
    if len(positive) < 3 or len(negative) < 3:
        raise ValueError('Il faut au moins 3 arêtes de chaque classe')
    rng = np.random.default_rng(seed)
    positive, negative = rng.permutation(positive), rng.permutation(negative)

    def split_one(indices_class):
        n = len(indices_class)
        n_val = max(1, int(round(0.20 * n)))
        n_test = max(1, int(round(0.20 * n)))
        if n_val + n_test >= n:
            raise ValueError('Classe trop petite pour le split')
        return (indices_class[n_val + n_test:],
                indices_class[:n_val],
                indices_class[n_val:n_val + n_test])

    pt, pv, pe = split_one(positive)
    nt, nv, ne = split_one(negative)
    split = {'train': np.sort(np.r_[pt, nt]),
             'val': np.sort(np.r_[pv, nv]),
             'test': np.sort(np.r_[pe, ne])}
    validate_split(adj, known, split, include_diagonal)
    return split


def validate_split(adj, known, split, include_diagonal=False):
    n = adj.shape[0]
    rows, cols = np.indices((n, n))
    usable = known.astype(bool).copy()
    if not include_diagonal:
        usable &= rows != cols
    expected = set(np.flatnonzero(usable.ravel()).tolist())
    sets = {}
    for part in ('train', 'val', 'test'):
        ids = np.asarray(split[part], dtype=int)
        if len(ids) == 0 or len(np.unique(ids)) != len(ids):
            raise ValueError(f'Partition vide/dupliquée: {part}')
        if not np.isin(adj.ravel()[ids], [0, 1]).all():
            raise ValueError(f'Étiquettes invalides: {part}')
        if len(np.unique(adj.ravel()[ids])) != 2:
            raise ValueError(f'Une seule classe dans {part}')
        sets[part] = set(ids.tolist())
    if (sets['train'] & sets['val'] or sets['train'] & sets['test']
            or sets['val'] & sets['test']):
        raise ValueError('Chevauchement des partitions')
    if set.union(*sets.values()) != expected:
        raise ValueError('Couverture incomplète des arêtes autorisées')


def compute_metrics(y_true, probabilities, threshold=0.5):
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(y) == 0 or len(y) != len(p) or not np.isin(y, [0, 1]).all():
        raise ValueError('Étiquettes/scores incorrects')
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y)) == 2
    return {'n_edges': int(len(y)), 'n_positive': int(y.sum()),
            'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'accuracy': float(accuracy_score(y, pred)),
            'auroc': float(roc_auc_score(y, p)) if both_classes else float('nan'),
            'average_precision': float(average_precision_score(y, p)) if both_classes else float('nan'),
            'threshold': float(threshold)}


def tune_threshold(y_val, p_val):
    candidates = np.linspace(0.05, 0.95, 91)
    vals = [f1_score(y_val, np.asarray(p_val) >= t, zero_division=0)
            for t in candidates]
    best = max(vals)
    ties = [float(t) for t, v in zip(candidates, vals)
            if v >= best - 1e-12]
    return min(ties, key=lambda t: (abs(t - 0.5), t))



def normalize_variant(variant):return variant

def get_dataset_items(root, include_nocause=False):
    items=find_datasets(root)
    if include_nocause:
        raise ValueError('No-cause graphs have no positive training edges; use descriptive control only.')
    return items

def experiment(item, variant, seed, epochs, lr, patience, window=50):
    set_seed(seed)
    windows,adj,known=load_graph(item['timeseries'],item['adjacency'],window)
    split=edge_split_stratified(adj,known,seed=seed,include_diagonal=False)
    n=adj.shape[0]
    available=set(np.flatnonzero((known & ~np.eye(n,dtype=bool)).ravel()).tolist())
    ids_sets={k:set(v.tolist()) for k,v in split.items()}
    assert len(ids_sets['train'] & ids_sets['val'])==0
    assert len(ids_sets['train'] & ids_sets['test'])==0
    assert len(ids_sets['val'] & ids_sets['test'])==0
    assert set.union(*ids_sets.values())==available
    labels=adj.ravel().astype(int)
    y=torch.tensor(labels,dtype=torch.float32)
    ix={k:torch.tensor(v,dtype=torch.long) for k,v in split.items()}
    tr=y[ix['train']]
    pos=float(tr.sum());neg=float(len(tr)-pos)
    if pos<=0 or neg<=0:raise ValueError('Both classes required in training')
    pw=torch.tensor(neg/pos,dtype=torch.float32)
    if variant.startswith('q9_quantum') and not HAS_QISKIT:
        raise RuntimeError('Quantum variant requires qiskit and qiskit-machine-learning in your Qgnn_env.')
    model=TemporalQGNN(num_vars=n,window_size=window,num_qubits=4,depth=3,hidden_dim=64,variant=variant)
    torch.manual_seed(seed+1000003)
    for module in model.edge_mlp.modules():
        if isinstance(module,nn.Linear):module.reset_parameters()
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    best_loss=float('inf'); best_epoch=0; best=None;history=[];bad=0
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();optimizer.zero_grad()
        scores=model(windows).ravel()
        train_loss=F.binary_cross_entropy_with_logits(scores[ix['train']],tr,pos_weight=pw)
        if not torch.isfinite(train_loss):raise RuntimeError('Nonfinite train loss')
        train_loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad():
            scores_val=model(windows).ravel()
            val_loss=F.binary_cross_entropy_with_logits(scores_val[ix['val']],y[ix['val']],pos_weight=pw)
        if not torch.isfinite(val_loss):raise RuntimeError('Nonfinite validation loss')
        trv=float(train_loss.item());vl=float(val_loss.item())
        history.append({'epoch':epoch,'train_loss':trv,'val_loss':vl})
        if vl < best_loss-1e-8:
            best_loss=vl;best_epoch=epoch;best=copy.deepcopy(model.state_dict());bad=0
        else:bad+=1
        if patience>0 and bad>=patience:break
    training_seconds=time.perf_counter()-start
    if best is None:raise RuntimeError('No valid checkpoint')
    model.load_state_dict(best);model.eval()
    with torch.no_grad():
        t0=time.perf_counter()
        probabilities=torch.sigmoid(model(windows).ravel()).detach().cpu().numpy()
        inference_seconds=time.perf_counter()-t0
    if not np.isfinite(probabilities).all():raise RuntimeError('Nonfinite probabilities')
    threshold=tune_threshold(labels[split['val']],probabilities[split['val']])
    key={'benchmark':item['benchmark'],'graph_id':item['id'],'n_vars':n,'variant':variant,'seed':seed,
         'max_epochs':epochs,'epochs_run':len(history),'best_epoch':best_epoch,'best_val_loss':best_loss,
         'learning_rate':lr,'patience':patience,'threshold':float(threshold),
         'training_seconds':training_seconds,'inference_seconds':inference_seconds,
         'include_diagonal':False,'split_method':'stratified_edges_v1',**model.parameter_counts()}
    for part in ('train','val','test'):
        m=compute_metrics(labels[split[part]],probabilities[split[part]],threshold)
        key.update({f'{part}_{k}':v for k,v in m.items()})
    pred=[]
    for part in ('train','val','test'):
        for i in split[part]:
            i=int(i);pr=float(probabilities[i]);pred.append({'benchmark':item['benchmark'],'graph_id':item['id'],
              'variant':variant,'seed':seed,'partition':part,'edge_index':i,'source':i//n,'target':i%n,
              'y_true':int(labels[i]),'probability':pr,'predicted_label':int(pr>=threshold),'threshold':float(threshold)})
    return key,pd.DataFrame(pred),pd.DataFrame(history),best

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--mode',choices=['pilot','classical','full'],default='pilot')
    pa.add_argument('--data-dir',default='datasets')
    pa.add_argument('--output',default=None)
    pa.add_argument('--epochs',type=int,default=30)
    pa.add_argument('--patience',type=int,default=8)
    pa.add_argument('--learning-rate',type=float,default=0.003)
    pa.add_argument('--seeds',type=int,nargs='+',default=[11,22,33,44,55])
    pa.add_argument('--max-graphs',type=int,default=None)
    pa.add_argument('--no-checkpoints',action='store_true')
    pa.add_argument('--variants', nargs='+', default=None,
                    choices=['q9_quantum_mp','q9_classical_mp','q9_quantum_nomp','q9_classical_nomp','q9_classical_matched_mp','q9_classical_matched_nomp'],
                    help='Subset of models for a staged campaign.')
    pa.add_argument('--graph-ids', nargs='+', default=None,
                    help='Exact dataset IDs to run, e.g. timeseries2 timeseries3.')
    args=pa.parse_args()
    root=Path(args.data_dir)
    if not root.exists():raise FileNotFoundError(root)
    variants={'pilot':['q9_classical_mp','q9_classical_nomp'],
              'classical':['q9_classical_mp','q9_classical_nomp'],
              'full':['q9_quantum_mp','q9_classical_mp','q9_quantum_nomp','q9_classical_nomp']}[args.mode]
    if args.variants is not None:
        variants = args.variants
    if any(v.startswith('q9_quantum') for v in variants) and not HAS_QISKIT:
        raise RuntimeError('Selected quantum variant(s) require qiskit and qiskit-machine-learning in Qgnn_env')
    if args.epochs < 1 or args.patience < 0 or args.learning_rate <= 0:
        raise ValueError('epochs >= 1, patience >= 0, learning-rate > 0 required')
    items=get_dataset_items(root)
    if args.graph_ids is not None:
        requested=set(args.graph_ids)
        items=[x for x in items if x['id'] in requested]
        found={x['id'] for x in items}
        missing=requested-found
        if missing:
            raise ValueError(f'Unknown graph IDs: {sorted(missing)}')
    elif args.mode=='pilot':
        names={('fMRI','timeseries2'),('fMRI','timeseries3'),('FinanceCPT','random-rels_20_1A_returns30007000')}
        items=[x for x in items if (x['benchmark'],x['id']) in names]
    if args.max_graphs:items=items[:args.max_graphs]
    if not items:
        raise ValueError('No datasets selected')
    out=Path(args.output or f'results/reviewer_{args.mode}_e{args.epochs}_lr{args.learning_rate}_p{args.patience}')
    if not HAS_QISKIT:
        print('NOTICE: Qiskit unavailable: classical-only execution.',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    signatures=[{'benchmark':i['benchmark'],'id':i['id'],
                 'ts_sha256':sha256(i['timeseries']),'adj_sha256':sha256(i['adjacency'])} for i in items]
    cfg={'mode':args.mode,'epochs':args.epochs,'patience':args.patience,'learning_rate':args.learning_rate,
         'seeds':args.seeds,'variants':variants,'dataset_signatures':signatures,
         'graph_ids':args.graph_ids,'max_graphs':args.max_graphs,
         'checkpoint_rule':'minimum validation weighted BCE','threshold_rule':'validation F1 grid',
         'protocol':'transductive within-graph edge holdout, diagonal excluded',
         'quantum_encoder':'Q9 ordered 8-point temporal encoding with reuploading',
         'q9_graph_policy':'fully connected candidate messages, excludes self, NO label adjacency',
         'q9_version':'Q9-ordered-mp-prototype-1',
         'q9_warning':'prototype, not parameter matched and not causal graph holdout',
         'torch':torch.__version__,'python':sys.version,'qiskit_available':HAS_QISKIT}
    settings=out/'settings.json'
    if settings.exists():
        prior=json.loads(settings.read_text(encoding='utf-8'))
        if canonical_config(prior)!=canonical_config(cfg):raise RuntimeError('Configuration change: use a different --output directory')
    else:save_json_atomic(settings,cfg)
    per_run=out/'runs';per_run.mkdir(exist_ok=True)
    print(f'Running {len(items)} graphs x {len(variants)} models x {len(args.seeds)} seeds = {len(items)*len(variants)*len(args.seeds)} runs',flush=True)
    for d in items:
        for seed in args.seeds:
            for v in variants:
                name=f"{safe_slug(d['benchmark'])}__{safe_slug(d['id'])}__{safe_slug(v)}__seed{seed}"
                rdir=per_run/name
                summary=rdir/'result.json'
                if summary.exists() and (rdir/'predictions.csv').exists() and (rdir/'loss_history.csv').exists():
                    print('SKIP',name,flush=True);continue
                rdir.mkdir(parents=True,exist_ok=True)
                print('START',name,flush=True)
                try:
                    row,preds,history,weights=experiment(d,v,seed,args.epochs,args.learning_rate,args.patience)
                    preds.to_csv(rdir/'predictions.csv',index=False)
                    history.to_csv(rdir/'loss_history.csv',index=False)
                    if not args.no_checkpoints:torch.save(weights,rdir/'best_model.pt')
                    save_json_atomic(summary,row)  # record COMPLETE only after other artifacts
                    print('DONE',name,'F1',round(row['test_f1'],4),'AP',round(row['test_average_precision'],4),flush=True)
                except Exception as e:
                    (rdir/'ERROR.txt').write_text(repr(e),encoding='utf-8')
                    print('ERROR',name,repr(e),flush=True)
                    raise
                finally:
                    records=[json.loads(p.read_text()) for p in sorted(per_run.glob('*/result.json'))]
                    if records:pd.DataFrame(records).to_csv(out/'results.csv',index=False)
    print('COMPLETED',len(list(per_run.glob('*/result.json'))),'results at',out/'results.csv')

if __name__=='__main__':main()
