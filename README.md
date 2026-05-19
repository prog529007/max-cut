# Max-Cut Experiments

This repository contains a small experimental framework for comparing several approximation and heuristic algorithms for the Max-Cut problem. The project was built for CS 498: Algorithmic Engineering.

## Overview

The Max-Cut problem asks for a partition of a graph's vertices into two sets such that the number or total weight of edges crossing the partition is maximized. This project compares SDP-based, spectral, and local-search methods on synthetic graph families.

Implemented methods:

- `gurobi_exact`: exact integer programming baseline for small graphs
- `local_search`: multi-start one-flip local search
- `spectral`: Laplacian eigenvector rounding
- `spectral_plus_local`: spectral rounding followed by local search
- `sdp_gw`: Goemans-Williamson SDP rounding
- `sdp_plus_local`: SDP rounding followed by local search

Graph families:

- Erdős-Rényi random graphs
- Random regular graphs
- Planted partition graphs

## To run:
`python -m venv .venv`

`source .venv/bin/activate`

`pip install networkx numpy scipy pandas matplotlib cvxpy gurobipy`

`python run_exp.py`
