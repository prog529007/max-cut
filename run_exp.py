import time
import json
import subprocess
import pandas as pd

from graph_generators import (
    erdos_renyi_graph,
    random_regular_graph,
    planted_partition_graph,
)

from algos.local_search import one_flip_local_search
from algos.spectral import spectral_rounding
from algos.sdp_gw import goemans_williamson_sdp
from algos.gurobi import gurobi_exact_maxcut

RESULTS_CSV = "results_all.csv"

def get_cut_value(result):
    if isinstance(result, dict):
        if "cut_value" in result:
            return result["cut_value"]
        if "objective" in result:
            return result["objective"]
        if "obj" in result:
            return result["obj"]
    return result


def get_assignment(result):
    if isinstance(result, dict):
        return result.get("assignment")
    return None

def get_metadata(result):
    if isinstance(result, dict):
        return result.get("metadata", {})
    return {}

def run_algorithm(G, algorithm_name, algorithm_fn):
    start = time.perf_counter()

    try:
        result = algorithm_fn(G)
        runtime = time.perf_counter() - start

        return {
            "algorithm": algorithm_name,
            "cut_value": get_cut_value(result),
            "runtime_sec": runtime,
            "status": "ok",
            "metadata": json.dumps(get_metadata(result), default=str),
        }

    except Exception as e:
        runtime = time.perf_counter() - start

        return {
            "algorithm": algorithm_name,
            "cut_value": None,
            "runtime_sec": runtime,
            "status": "error",
            "metadata": repr(e),
        }


def multi_start_local_search(G, num_starts=10):
    best = None

    for seed in range(num_starts):
        result = one_flip_local_search(G, seed=seed)

        if best is None or result["cut_value"] > best["cut_value"]:
            best = result

    best["algorithm"] = "local_search"

    if "metadata" not in best:
        best["metadata"] = {}

    best["metadata"]["num_starts"] = num_starts
    return best

def spectral_plus_local(G):
    spectral_result = spectral_rounding(G)
    assignment = get_assignment(spectral_result)

    local_result = one_flip_local_search(
        G,
        initial=assignment,
    )

    local_result["algorithm"] = "spectral_plus_local"

    if "metadata" not in local_result:
        local_result["metadata"] = {}

    local_result["metadata"]["spectral_cut_before_local"] = get_cut_value(spectral_result)
    local_result["metadata"]["spectral_metadata"] = get_metadata(spectral_result)

    return local_result

def sdp_plus_local(G):
    sdp_result = goemans_williamson_sdp(G)
    assignment = get_assignment(sdp_result)

    local_result = one_flip_local_search(
        G,
        initial=assignment,
    )

    local_result["algorithm"] = "sdp_plus_local"

    if "metadata" not in local_result:
        local_result["metadata"] = {}

    local_result["metadata"]["sdp_cut_before_local"] = get_cut_value(sdp_result)
    local_result["metadata"]["sdp_metadata"] = get_metadata(sdp_result)

    return local_result


def run_one_graph(G, family, params, seed):
    rows = []
    n = G.number_of_nodes()

    exact_cut = None

    # Gurobi only for small graphs.
    if n <= 75:
        exact_result = run_algorithm(G, "gurobi_exact", gurobi_exact_maxcut)
        rows.append(exact_result)

        if exact_result["status"] == "ok" and exact_result["cut_value"] is not None:
            exact_cut = exact_result["cut_value"]

    algorithms = [
        ("local_search", lambda G: multi_start_local_search(G, num_starts=10)),
        ("spectral", spectral_rounding),
        ("spectral_plus_local", spectral_plus_local),
    ]

    # SDP only for small graphs.
    if n <= 75:
        algorithms.append(("sdp_gw", goemans_williamson_sdp))
        algorithms.append(("sdp_plus_local", sdp_plus_local))

    for name, fn in algorithms:
        rows.append(run_algorithm(G, name, fn))

    valid_cuts = [
        row["cut_value"]
        for row in rows
        if row["status"] == "ok" and row["cut_value"] is not None
    ]

    best_found_cut = max(valid_cuts) if valid_cuts else None

    final_rows = []

    for row in rows:
        exact_ratio = None
        best_found_ratio = None

        if exact_cut is not None and row["cut_value"] is not None and exact_cut > 0:
            exact_ratio = row["cut_value"] / exact_cut

        if best_found_cut is not None and row["cut_value"] is not None and best_found_cut > 0:
            best_found_ratio = row["cut_value"] / best_found_cut

        final_rows.append(
            {
                "family": family,
                "params": json.dumps(params, sort_keys=True),
                "seed": seed,
                "n": n,
                "m": G.number_of_edges(),
                "algorithm": row["algorithm"],
                "cut_value": row["cut_value"],
                "runtime_sec": row["runtime_sec"],
                "status": row["status"],
                "exact_cut": exact_cut,
                "exact_ratio": exact_ratio,
                "best_found_cut": best_found_cut,
                "best_found_ratio": best_found_ratio,
                "metadata": row["metadata"],
            }
        )

    return final_rows


def save_partial(rows):
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)


def main():
    rows = []

    n_values = [30, 50, 75, 100, 150, 200, 300, 500]
    seeds = [0, 1, 2]

    er_p_values = [0.1, 0.3, 0.5]
    regular_d_values = [3, 5, 10]
    planted_params = [(0.1, 0.5), (0.2, 0.6), (0.3, 0.7)]

    # erdos
    for seed in seeds:
        for n in n_values:
            for p in er_p_values:
                print(f"Running ER n={n}, p={p}, seed={seed}")

                G = erdos_renyi_graph(n, p, seed=seed)

                rows.extend(
                    run_one_graph(
                        G,
                        family="erdos_renyi",
                        params={"n": n, "p": p},
                        seed=seed,
                    )
                )

                save_partial(rows)

    # random_regular
    for seed in seeds:
        for n in n_values:
            for d in regular_d_values:
                if d >= n or (n * d) % 2 != 0:
                    continue

                print(f"Running random_regular n={n}, d={d}, seed={seed}")

                G = random_regular_graph(n, d, seed=seed)

                rows.extend(
                    run_one_graph(
                        G,
                        family="random_regular",
                        params={"n": n, "d": d},
                        seed=seed,
                    )
                )

                save_partial(rows)

    # planted partition
    for seed in seeds:
        for n in n_values:
            if n % 2 != 0:
                continue

            for p_in, p_out in planted_params:
                print(
                    f"Running planted_partition n={n}, "
                    f"p_in={p_in}, p_out={p_out}, seed={seed}"
                )

                G = planted_partition_graph(
                    total_n=n,
                    p_in=p_in,
                    p_out=p_out,
                    seed=seed,
                )

                rows.extend(
                    run_one_graph(
                        G,
                        family="planted_partition",
                        params={"n": n, "p_in": p_in, "p_out": p_out},
                        seed=seed,
                    )
                )

                save_partial(rows)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV, index=False)

    print(df.head())
    print(f"\nSaved {len(df)} rows to {RESULTS_CSV}")
    print("Algorithms:", sorted(df["algorithm"].unique()))

    try:
        subprocess.run(
            ["python", "plot_results.py", "--csv", RESULTS_CSV],
            check=True,
        )
        print("Plots generated.")
    except Exception as e:
        print("Results saved, but plotting failed.")
        print(repr(e))


if __name__ == "__main__":
    main()