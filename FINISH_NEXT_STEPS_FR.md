# QGNN – Finir les simulations, sans inventer de résultats

**Ce qui est terminé :** validation des vérités terrain sur 46 graphes, 9 pilotes, 276 runs classiques préliminaires. **Ce qui manque :** campagnes quantiques et ablations avec seeds et contrôle de convergence, et validation scientifique finale du protocole.

## Installation
1. Extraire `QGNN_Finalization_Kit.zip` et copier les quatre fichiers `run_review_pipeline.ps1`, `run_qgnn_review_staged.py`, `review_completion_audit.py`, `make_qgnn_review_figures.py` **au même niveau** que ton dossier `datasets`.
2. Dans PowerShell, dans le dossier du projet : `conda activate Qgnn_env`.
3. Les commandes suivantes doivent être exécutées dans le dossier où se trouvent les scripts et `datasets/`.

## Étapes exécutables
```
powershell -ExecutionPolicy Bypass -File .\run_review_pipeline.ps1 -Stage smoke
powershell -ExecutionPolicy Bypass -File .\run_review_pipeline.ps1 -Stage ablations
powershell -ExecutionPolicy Bypass -File .\run_review_pipeline.ps1 -Stage multigraph
```
Ces trois commandes produisent respectivement 1, 3 et 54 expériences (3 graphes × 6 variantes × 3 seeds). Elles ont des dossiers de sorties indépendants. **N'exécute la suivante qu'après vérification des résultats de la précédente** (convergence, validité des scores, comportement des modèles).

Après l'examen des résultats des trois phases, et **si le protocole a été approuvé** :
```
powershell -ExecutionPolicy Bypass -File .\run_review_pipeline.ps1 -Stage full
```
Cette commande lance 46 graphes × 6 modèles × 5 seeds = 1380 exécutions au maximum et peut demander un temps CPU très important. Elle peut être relancée et saute les expériences ayant leurs fichiers complets. Elle n'est **pas** une garantie que le protocole est adéquat : le learning rate 0.003 est une valeur provisoire, l'encodage quantique original perd de l'ordre temporel et `nocause` n'est pas intégré à l'entraînement binaire.

Contrôler l'exhaustivité :
```
powershell -ExecutionPolicy Bypass -File .\run_review_pipeline.ps1 -Stage audit
```
Fichiers produits : `results/reviewer_full_70epochs_v2/completion_audit.json`, `missing_runs.csv`, `audit_errors.txt`.

Regénérer les figures **uniquement après complétude** :
```
powershell -ExecutionPolicy Bypass -File .\run_review_pipeline.ps1 -Stage figures
```
Figures et tableaux dans `results/reviewer_full_70epochs_v2/figures/` (F1, AUROC, Average Precision, incertitudes groupées par structure, performances fMRI par taille, runtimes, ROC/PR exemplaires, convergence, matrices de confusion, ablations).

## Limites à faire figurer dans le manuscrit
- Ce protocole évalue des **arêtes masquées dans les mêmes graphes**, pas la généralisation à de nouveaux graphes.
- Le « QGNN » actuel est un extracteur quantique des caractéristiques temporelles suivi d'un prédicteur d'arêtes **classique**, sans message passing de graphe.
- Les rotations RY successives par qubit ne conservent pas l'ordre des observations à l'intérieur des groupes.
- Les zéros sont traités comme arêtes absentes pour les graphes synthétiques : à justifier par la documentation du benchmark.
- Les deux périodes FinanceCPT partagent leur structure et plusieurs simulations fMRI réutilisent la même adjacency ; agréger les statistiques au niveau des **structures indépendantes**.
- Les 2 scénarios FinanceCPT « nocause » doivent faire l'objet d'un protocole **sans classe positive** séparé, non d'un split stratifié binaire classique.
- Les figures produites par le script n'impliquent **pas** à elles seules que les objections des reviewers sont résolues.

## Fichiers à fournir pour analyser les résultats
- `results/stage_Q1_quantum_timeseries2/results.csv` pour la première étape.
- Après simulations intégrales : `results/reviewer_full_70epochs_v2/results.csv`, `completion_audit.json` et les figures.
