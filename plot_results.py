import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# GPT help for most of the plotting

def plot_runtime(df, outdir):
    grouped = (
        df.dropna(subset=["runtime_sec"])
        .groupby(["family", "n", "algorithm"], as_index=False)["runtime_sec"]
        .mean()
    )

    for family in grouped["family"].unique():
        sub = grouped[grouped["family"] == family]

        plt.figure(figsize=(9, 6))

        for alg in sorted(sub["algorithm"].unique()):
            s = sub[sub["algorithm"] == alg].sort_values("n")
            plt.plot(s["n"], s["runtime_sec"], marker="o", label=alg)

        plt.xlabel("n")
        plt.ylabel("Average runtime (sec, log scale)")
        plt.yscale("log")
        plt.title(f"Runtime vs n: {family}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"runtime_{family}.png", dpi=200)
        plt.close()


def plot_best_found_quality(df, outdir):
    quality_col = "best_found_ratio"

    if quality_col not in df.columns:
        print(f"Skipping best-found quality plots: missing column {quality_col}")
        return

    df_quality = df[
        (df["algorithm"] != "gurobi_exact")
        & (df["algorithm"] != "ERROR")
        & (df[quality_col].notna())
    ].copy()

    grouped = (
        df_quality
        .groupby(["family", "n", "algorithm"], as_index=False)[quality_col]
        .mean()
    )

    for family in grouped["family"].unique():
        sub = grouped[grouped["family"] == family]

        plt.figure(figsize=(9, 6))

        for alg in sorted(sub["algorithm"].unique()):
            s = sub[sub["algorithm"] == alg].sort_values("n")
            plt.plot(s["n"], s[quality_col], marker="o", label=alg)

        plt.xlabel("n")
        plt.ylabel("Average ratio to best cut found")
        plt.title(f"Quality vs n: {family}")
        plt.ylim(0.80, 1.01)
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"quality_best_found_{family}.png", dpi=200)
        plt.close()


def plot_exact_quality(df, outdir):
    quality_col = "exact_ratio"

    if quality_col not in df.columns:
        print(f"Skipping exact quality plots: missing column {quality_col}")
        return

    df_quality = df[
        (df["algorithm"] != "gurobi_exact")
        & (df["algorithm"] != "ERROR")
        & (df[quality_col].notna())
    ].copy()

    if df_quality.empty:
        print("Skipping exact quality plots: no exact_ratio values found")
        return

    grouped = (
        df_quality
        .groupby(["family", "n", "algorithm"], as_index=False)[quality_col]
        .mean()
    )

    for family in grouped["family"].unique():
        sub = grouped[grouped["family"] == family]

        plt.figure(figsize=(9, 6))

        for alg in sorted(sub["algorithm"].unique()):
            s = sub[sub["algorithm"] == alg].sort_values("n")
            plt.plot(s["n"], s[quality_col], marker="o", label=alg)

        plt.xlabel("n")
        plt.ylabel("Average ratio to exact optimum")
        plt.title(f"Exact quality vs n: {family}")
        plt.ylim(0.80, 1.01)
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"quality_exact_{family}.png", dpi=200)
        plt.close()


def plot_quality_runtime_tradeoff(df, outdir):
    quality_col = "best_found_ratio"

    if quality_col not in df.columns:
        return

    df_tradeoff = df[
        (df["algorithm"] != "gurobi_exact")
        & (df["algorithm"] != "ERROR")
        & (df[quality_col].notna())
        & (df["runtime_sec"].notna())
    ].copy()

    grouped = (
        df_tradeoff
        .groupby(["family", "algorithm"], as_index=False)
        .agg(
            avg_runtime_sec=("runtime_sec", "mean"),
            avg_quality=(quality_col, "mean"),
        )
    )

    for family in grouped["family"].unique():
        sub = grouped[grouped["family"] == family]

        plt.figure(figsize=(9, 6))

        for alg in sorted(sub["algorithm"].unique()):
            s = sub[sub["algorithm"] == alg]
            plt.scatter(s["avg_runtime_sec"], s["avg_quality"], label=alg, s=80)

        plt.xlabel("Average runtime (sec, log scale)")
        plt.ylabel("Average ratio to best cut found")
        plt.xscale("log")
        plt.title(f"Quality/runtime tradeoff: {family}")
        plt.ylim(0.80, 1.01)
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"tradeoff_{family}.png", dpi=200)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results_all.csv")
    parser.add_argument("--outdir", default="results/figures")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)

    if "status" in df.columns:
        df = df[df["status"].fillna("ok") != "error"].copy()

    df = df[df["algorithm"] != "ERROR"].copy()

    plot_runtime(df, outdir)
    plot_best_found_quality(df, outdir)
    plot_exact_quality(df, outdir)
    plot_quality_runtime_tradeoff(df, outdir)

    print(f"Wrote figures to {outdir}")


if __name__ == "__main__":
    main()