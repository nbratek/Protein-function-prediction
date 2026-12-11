"""Extract F-max, S-min and Precision-Recall curves from cafaeval outputs for BP, MF and CC.

Example:
    uv run extract_cafa_results.py -i outputs/cafa_raw -o outputs/cafa_results
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ONTOLOGIES = ("bp", "mf", "cc")
ONTOLOGY_NS = {
    "bp": "biological_process",
    "mf": "molecular_function",
    "cc": "cellular_component",
}
ONTOLOGY_TITLES = {
    "bp": "Biological Process (BP)",
    "mf": "Molecular Function (MF)",
    "cc": "Cellular Component (CC)",
}


def clean_method_name(filename):
    name = Path(str(filename)).name
    for suffix in (".tsv", ".csv", ".gz"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def plot_pr_curve(ont, curve_df, summary_rows, out_png):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    # Linie stałego F1 (izolinie)
    grid = np.linspace(0.01, 1.0, 200)
    for f_iso in np.arange(0.1, 1.0, 0.1):
        denom = 2 * grid - f_iso
        valid = denom > 0
        pr_iso = (f_iso * grid[valid]) / denom[valid]
        mask = pr_iso <= 1.0
        ax.plot(grid[valid][mask], pr_iso[mask], color="lightgray", linestyle="--", linewidth=0.7, zorder=1)

    info_by_method = {row["method"]: row for row in summary_rows}
    for method, grp in curve_df.groupby("method", sort=False):
        grp = grp.sort_values("rc")
        info = info_by_method.get(method)
        label = (
            f"{method} (F-max={info['f_max']:.3f}, S-min={info['s_min']:.2f})"
            if info is not None else method
        )
        line, = ax.plot(grp["rc"], grp["pr"], linewidth=2, label=label, zorder=3)
        if info is not None:
            ax.scatter([info["f_max_rc"]], [info["f_max_pr"]],
                       color=line.get_color(), edgecolors="black", s=55, zorder=4)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {ONTOLOGY_TITLES[ont]}")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def process_ontology(ont, raw_dir, out_dir):
    all_df = pd.read_csv(raw_dir / "evaluation_all.tsv", sep="\t")
    best_f = pd.read_csv(raw_dir / "evaluation_best_f.tsv", sep="\t")
    best_s_path = raw_dir / "evaluation_best_s.tsv"
    best_s = pd.read_csv(best_s_path, sep="\t") if best_s_path.exists() else pd.DataFrame()

    ns = ONTOLOGY_NS[ont]
    if "ns" in all_df.columns:
        all_df = all_df[all_df["ns"] == ns]
    if "ns" in best_f.columns:
        best_f = best_f[best_f["ns"] == ns]
    if not best_s.empty and "ns" in best_s.columns:
        best_s = best_s[best_s["ns"] == ns]

    # Zapis tabeli krzywej Precision-Recall (+ metryk semantycznych)
    keep_cols = [c for c in ["filename", "tau", "pr", "rc", "f", "ru", "mi", "s", "cov"] if c in all_df.columns]
    curve_df = all_df[keep_cols].rename(columns={"filename": "method"}).copy()
    curve_df["method"] = curve_df["method"].map(clean_method_name)
    curve_df.to_csv(out_dir / f"pr_curve_{ont}.tsv", sep="\t", index=False)

    # Wyciągnięcie F-max i S-min dla każdej metody
    best_f = best_f.drop_duplicates(subset=["filename"], keep="first").set_index("filename")
    best_s = (
        best_s.drop_duplicates(subset=["filename"], keep="first").set_index("filename")
        if not best_s.empty else pd.DataFrame()
    )

    summary_rows = []
    for fname, bf in best_f.iterrows():
        bs = best_s.loc[fname] if fname in best_s.index else None
        summary_rows.append({
            "ontology": ont.upper(),
            "method": clean_method_name(fname),
            "f_max": float(bf["f"]),
            "f_max_tau": float(bf["tau"]),
            "f_max_pr": float(bf["pr"]),
            "f_max_rc": float(bf["rc"]),
            "s_min": float(bs["s"]) if bs is not None else np.nan,
            "s_min_tau": float(bs["tau"]) if bs is not None else np.nan,
            "s_min_ru": float(bs["ru"]) if bs is not None and "ru" in bs else np.nan,
            "s_min_mi": float(bs["mi"]) if bs is not None and "mi" in bs else np.nan,
        })

    plot_pr_curve(ont, curve_df, summary_rows, out_dir / f"pr_curve_{ont}.png")
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-i", "--raw-dir", default="outputs/cafa_raw")
    parser.add_argument("-o", "--out-dir", default="outputs/cafa_results")
    args = parser.parse_args()

    raw_root = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for ont in ONTOLOGIES:
        ont_dir = raw_root / ont
        if not (ont_dir / "evaluation_all.tsv").exists():
            print(f"Skipping {ont.upper()}: missing {ont_dir / 'evaluation_all.tsv'}")
            continue
        summary_rows.extend(process_ontology(ont, ont_dir, out_dir))

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "summary_metrics.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)
    print(summary_df.to_string(index=False))
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()