# Quantum-Enhanced Causal Structure Learning

Research code and experimental outputs accompanying:

**Quantum Enhanced Causal Structure Learning for Multivariate
Time Series with Tunable Entanglement**

Authors: Sahar Saoudi, Belkacem Chikhaoui, Miloud Mihoubi.

## Overview

This repository investigates directed adjacency reconstruction
from multivariate time series using parameterized quantum
circuits (PQCs) and optional classical attention-based
message passing.

Quantum circuits encode individual time-series variables.
Information exchange between graph variables is implemented
by the classical message-passing module.

## Benchmarks

- Simulated fMRI (NetSim): 7 selected graph structures.
- FinanceCPT: 9 selected graph structures.

The benchmarks are externally sourced. Original datasets
are not redistributed in this repository.

NetSim reference:
https://www.fmrib.ox.ac.uk/datasets/netsim/index.html

FinanceCPT reference (preprocessed benchmark):
https://github.com/M-Nauta/TCDF

The correspondence between the local benchmark copies
and their public sources should be verified separately.

## Controlled experiments

The extended experiments evaluate six configurations:
quantum, classical and parameter-matched classical
temporal encoders, each with and without classical
message passing.

Primary evaluation:
16 graph structures x 6 models x 2 seeds = 192 runs.

Additional robustness evaluation:
4 structures x 6 models x 3 additional seeds = 72 runs.

Total: 264 training runs.

The protocol uses graph-specific stratified edge splits.
Historical results and extended controlled results use
different evaluation protocols and must not be conflated.

## Repository structure

- Root Python scripts: Q6-Q12 experimental analyses.
- ancien_code/src/: historical implementations.
- reproducibility/notebooks/: notebooks without saved outputs.
- reproducibility/results/Q12F6_six_model_comparison/:
  primary controlled-comparison CSV results.
- reproducibility/results/Q12G2_final_consolidation/:
  consolidated experimental CSV results.
- reproducibility/results/Q12H3_publication/:
  figures and tables prepared for publication.

## Environment

The Python environment used to prepare this repository
was Python 3.14.10.

Install the recorded dependencies with:

    python -m pip install -r requirements.txt

## Reproduction status

Scripts, notebooks and selected outputs are provided
for inspection and further reproducibility validation.

A complete clean-environment end-to-end reproduction
has not yet been verified as part of this repository release.

Some scripts may require adapting dataset paths and
configuration settings before execution.

The full 264-run evaluation can be computationally costly
with quantum circuit simulation.

## Data and licensing

The original datasets remain available from their
respective providers, subject to their usage terms.

No license for this research code is asserted here until
the authors confirm the intended distribution terms.
