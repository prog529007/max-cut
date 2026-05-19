import numpy as np
import networkx as nx
from max_cut_utils import cut_value
from algos.local_search import one_flip_local_search
import cvxpy as cp


def _factor_psd_matrix(X, tol=1e-8):
    X = 0.5 * (X + X.T)
    vals, vecs = np.linalg.eigh(X)
    vals = np.maximum(vals, 0.0)
    keep = vals > tol
    if not np.any(keep):
        return np.eye(X.shape[0])
    return vecs[:, keep] @ np.diag(np.sqrt(vals[keep]))


def goemans_williamson_sdp(
    G,
    num_rounds=100,
    seed=0,
    use_local_search=False,
    solver="SCS",
    max_iters=5000,
):
    nodes = list(G.nodes())
    n = len(nodes)
    A = nx.to_numpy_array(G, nodelist=nodes, weight="weight")

    X = cp.Variable((n, n), symmetric=True)

    objective_terms = []
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] != 0:
                objective_terms.append(A[i, j] * (1 - X[i, j]) / 2.0)

    objective = cp.Maximize(cp.sum(objective_terms))
    constraints = [X >> 0, cp.diag(X) == 1]

    problem = cp.Problem(objective, constraints)

    try:
        problem.solve(solver=solver, verbose=False, max_iters=max_iters)
    except TypeError:
        problem.solve(solver=solver, verbose=False)

    if X.value is None:
        raise RuntimeError(f"SDP failed. status={problem.status}")

    V = _factor_psd_matrix(X.value)
    rng = np.random.default_rng(seed)

    best_assignment = None
    best_cut = -1.0

    for _ in range(num_rounds):
        r = rng.normal(size=V.shape[1])
        signs = V @ r
        assignment = {nodes[i]: (1 if signs[i] >= 0 else -1) for i in range(n)}
        val = cut_value(G, assignment)
        if val > best_cut:
            best_cut = val
            best_assignment = assignment

    if use_local_search:
        result = one_flip_local_search(G, initial=best_assignment, seed=seed)
        result["algorithm"] = "sdp_plus_local"
        result["metadata"]["sdp_status"] = problem.status
        result["metadata"]["sdp_objective"] = float(problem.value) if problem.value is not None else None
        result["metadata"]["rounds"] = num_rounds
        return result

    return {
        "algorithm": "sdp_gw",
        "cut_value": best_cut,
        "assignment": best_assignment,
        "metadata": {
            "sdp_status": problem.status,
            "sdp_objective": float(problem.value) if problem.value is not None else None,
            "rounds": num_rounds,
        },
    }
