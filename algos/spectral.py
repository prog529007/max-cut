import networkx as nx
from scipy.linalg import eigh
from max_cut_utils import cut_value
from algos.local_search import one_flip_local_search


def spectral_rounding(G, use_local_search=False, seed=0):
    """
    Simple spectral heuristic: maximize relaxed s^T L s using top eigenvector of graph Laplacian, then round by sign.
    """
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    degrees = A.sum(axis=1)
    L = -A
    for i in range(len(nodes)):
        L[i, i] = degrees[i]

    vals, vecs = eigh(L)
    x = vecs[:, -1]

    assignment = {nodes[i]: (1 if x[i] >= 0 else -1) for i in range(len(nodes))}

    if use_local_search:
        result = one_flip_local_search(G, initial_assignment=assignment, seed=seed)
        result["algorithm"] = "spectral_plus_local"
        result["metadata"]["spectral_eigenvalue"] = float(vals[-1])
        return result

    return {
        "algorithm": "spectral",
        "cut_value": cut_value(G, assignment),
        "assignment": assignment,
        "metadata": {
            "spectral_eigenvalue": float(vals[-1]),
        },
    }
