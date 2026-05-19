from time import time
from typing import Dict
import random

Assignment = Dict[int, int]

def cut_value(G, assignment):
    total = 0.0
    for u, v, data in G.edges(data = True):
        w = data.get("weight", 1)
        if assignment[u] != assignment[v]:
            total += w
    return total

def random_assignment(G, seed) -> Assignment:
    rng = random.Random(seed)
    return {v: (1 if rng.random() < 0.5 else -1) for v in G.nodes()}

def normalize_assignment_from_vector(G, x) -> Assignment:
    nodes = list(G.nodes())
    return {nodes[i]: (1 if x[i] >= 0 else -1) for i in range(len(nodes))}


def timed_run(function):
    start = time.perf_counter()
    result = function()
    result["runtime_sec"] = time.perf_counter() - start
    return result

def graph_stats(G):
    return {
        "n": G.number_of_nodes(),
        "m": G.number_of_edges(),
        "total_edge_weight": sum(data.get("weight", 1.0) for _, _, data in G.edges(data=True)),
    }