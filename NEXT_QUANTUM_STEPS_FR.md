# QGNN — prochaines simulations (version contrôlée)

Le fichier `run_qgnn_review_staged.py` est une version du lanceur précédent avec deux options supplémentaires : `--graph-ids` et `--variants`. Elle a été compilée et testée **sur un entraînement classique court** ; les circuits quantiques ne peuvent pas être exécutés dans cet environnement, qui ne possède pas Qiskit. Dans ton environnement Windows `Qgnn_env`, place ce fichier dans le dossier `qgnn_v2.0` contenant `datasets/`.

## 0. En PowerShell : activer le bon environnement

```powershell
conda activate Qgnn_env
cd "C:\Users\mmihoubi\Music\QGNN_Version_2\qgnn_v2.0\qgnn_v2.0"
python -c "import qiskit, qiskit_machine_learning; print(qiskit.__version__, qiskit_machine_learning.__version__)"
```

## 1. Test quantique seul : 1 graphe, 1 seed, 5 époques

```powershell
python -B run_qgnn_review_staged.py --mode full --variants quantum --graph-ids timeseries2 --seeds 11 --epochs 5 --patience 5 --learning-rate 0.003 --output results/stage_Q1_quantum_timeseries2
```

Attendu : 1 ligne `DONE` et les fichiers `results.csv`, `runs/.../result.json`, `predictions.csv`, `loss_history.csv` et `best_model.pt`.

## 2. Ablations ciblées : même graphe et même seed

```powershell
python -B run_qgnn_review_staged.py --mode full --variants noent shallow linear_readout --graph-ids timeseries2 --seeds 11 --epochs 5 --patience 5 --learning-rate 0.003 --output results/stage_Q2_ablations_timeseries2
```

## 3. Comparaison sur 3 graphes, 3 seeds : après examen des deux premières campagnes

```powershell
python -B run_qgnn_review_staged.py --mode full --variants quantum classical classical_matched noent shallow linear_readout --graph-ids timeseries2 timeseries3 random-rels_20_1A_returns30007000 --seeds 11 22 33 --epochs 30 --patience 8 --learning-rate 0.003 --output results/stage_Q3_multigraph_3seeds
```

## 4. Campagne de référence complète : seulement lorsque le protocole et le budget ont été validés

```powershell
python -B run_qgnn_review_staged.py --mode full --seeds 11 22 33 44 55 --epochs 70 --patience 10 --learning-rate 0.003 --output results/reviewer_full_70epochs_v2
```

La phase 4 comprend au maximum 46 graphes × 6 modèles × 5 seeds = 1380 runs. Ce n'est pas une simulation déjà terminée. La simulation quantique CPU peut être très longue ; vérifier le temps de la phase 1 avant de confirmer le budget. Les résultats des runs classiques préliminaires à LR=0.003 ne doivent pas être mélangés sans justification avec des runs quantiques dont les hyperparamètres seraient optimisés différemment.

## Points scientifiques qui restent à justifier

- Évaluation transductive d'arêtes dans un graphe, pas de généralisation à des graphes nouveaux.
- L'encodeur quantique original additionne des rotations RY et ne préserve pas l'ordre des valeurs au sein des groupes par qubit.
- Les seuils et checkpoints sont déterminés par la validation. Le LR=0.003 de ces commandes est **provisoire**, non optimal démontré pour le quantique.
- Les 28 graphes fMRI correspondent à seulement 7 structures distinctes d'après l'audit ; les deux périodes FinanceCPT partagent la même structure par scénario. Les incertitudes doivent être groupées par structure.
- Les scénarios `nocause` exigent une évaluation spécifique une-classe.

## Ce qu'il faut transmettre après la phase 1

Copier la ligne `DONE` ou `ERROR`, le contenu de `results/stage_Q1_quantum_timeseries2/results.csv`, et le fichier `loss_history.csv`. À partir de ces valeurs réelles, décider de poursuivre la phase 2 et d'étendre les hyperparamètres sans choisir sur les résultats de test.
