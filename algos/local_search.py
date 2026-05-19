from typing import Dict
from max_cut_utils import cut_value, random_assignment

def flip_gain(G, assignment, v):
    '''
    gain in cut value if v is flipped
    '''
    gain = 0.0
    av = assignment[v]
    for n, data in G[v].items():
        w = data.get("weight", 1.0)
        if assignment[n] == av:
            gain += w
        else:
            gain -= w
    return gain 

def one_flip_local_search(G, initial = None, seed: int = 0, max_iters: int = 10000):
    if initial is None:
        assignment = random_assignment(G, seed)
    else:
        assignment = dict(initial)

    flips = 0
    iters = 0
    while iters < max_iters:
        iters += 1
        best_v = None
        best_gain = 1e-12
        for v in G.nodes():
            gain = flip_gain(G, assignment, v)
            if gain > best_gain:
                best_gain = gain
                best_v = v
        if best_v is None:
            break
        assignment[best_v] *= -1
        flips += 1
        
    return {
        "algorithm": "local_search",
        "cut_value": cut_value(G, assignment),
        "assignment": assignment,
        "metadata": {
            "flips": flips,
            "iters": iters,
            "initialization": "random" if initial is None else "provided",
        },
    }