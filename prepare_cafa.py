"""Prepare CAFA-evaluator inputs (OBO, per-ontology ground truth, predictions, and IA).

Example:
    uv run prepare_cafa.py outputs/test_predictions.csv.gz --split test -o outputs/cafa_inputs
"""
import argparse
import gzip
import math
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd

from merge import GO_PATH, read_go
from pfp.data import DATA_DIR, ONTOLOGIES, load_split

ASPECT_ROOTS = {
    "mf": "GO:0003674",
    "bp": "GO:0008150",
    "cc": "GO:0005575",
}


def prepare_obo(obo_gz_path=GO_PATH):
    """2.1: Ensure an uncompressed .obo file exists alongside .obo.gz."""
    obo_gz = Path(obo_gz_path)
    obo_plain = obo_gz.with_suffix("") if obo_gz.suffix == ".gz" else obo_gz
    if not obo_plain.exists():
        if not obo_gz.exists():
            read_go()  # downloads go-basic-<release>.obo.gz via merge.py
        with gzip.open(obo_gz, "rb") as src, open(obo_plain, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"OBO ready: {obo_plain}")
    return obo_plain


def prepare_ground_truth(split, out_dir, data_dir=DATA_DIR):
    """2.2: Export Meeting 2 split (test.tsv / eval.tsv) to headerless 2-col TSVs per ontology."""
    df = load_split(split, data_dir)
    gt_dir = Path(out_dir) / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for ont in ONTOLOGIES:
        path = gt_dir / f"gt_{ont}.tsv"
        n_rows = 0
        with open(path, "w") as fh:
            for acc, terms_str in zip(df["accession"], df[f"go_{ont}"].fillna("")):
                for term in str(terms_str).split(";"):
                    if term:
                        fh.write(f"{acc}\t{term}\n")
                        n_rows += 1
        print(f"Ground truth {ont.upper()}: {n_rows} annotations -> {path}")
        paths[ont] = path
    return paths


def prepare_predictions(pred_csv, go, out_dir, chunksize=500_000):
    """2.3: Convert Meeting 3 CSV(.gz) to per-ontology folders of headerless 3-col TSVs."""
    pred_path = Path(pred_csv)
    method = pred_path.name
    for suffix in (".gz", ".csv", ".tsv"):
        if method.endswith(suffix):
            method = method[: -len(suffix)]

    pred_dirs = {}
    handles = {}
    counts = {ont: 0 for ont in ONTOLOGIES}
    for ont in ONTOLOGIES:
        d = Path(out_dir) / f"predictions_{ont}"
        d.mkdir(parents=True, exist_ok=True)
        pred_dirs[ont] = d
        handles[ont] = open(d / f"{method}.tsv", "w")

    aspect_map = go["aspect"]
    try:
        for chunk in pd.read_csv(pred_path, chunksize=chunksize):
            chunk["_ont"] = chunk["GOterm"].map(aspect_map)
            for ont in ONTOLOGIES:
                sub = chunk[chunk["_ont"] == ont][["ProteinID", "GOterm", "Score"]]
                if not sub.empty:
                    sub.to_csv(handles[ont], sep="\t", header=False, index=False, lineterminator="\n")
                    counts[ont] += len(sub)
    finally:
        for fh in handles.values():
            fh.close()

    for ont in ONTOLOGIES:
        print(f"Predictions {ont.upper()}: {counts[ont]} rows -> {pred_dirs[ont] / f'{method}.tsv'}")
    return pred_dirs


def prepare_ia(go, out_path, data_dir=DATA_DIR):
    """Compute Information Accretion (for S-min) from train.tsv using Wyatt & Radivojac (2013)."""
    train = load_split("train", data_dir)
    rows = []
    for ont, root in ASPECT_ROOTS.items():
        term_to_proteins = defaultdict(set)
        for idx, val in enumerate(train[f"go_{ont}"].dropna()):
            terms = [t for t in str(val).split(";") if t]
            if not terms:
                continue
            # merge.py strips root terms, so restore the root for parent counts of top-level terms
            term_to_proteins[root].add(idx)
            for term in terms:
                term_to_proteins[term].add(idx)

        ont_terms = [t for t in go["parents"] if go["aspect"].get(t) == ont and t not in go["obsolete"]]
        for term in sorted(ont_terms):
            parents = [p for p in go["parents"][term] if go["aspect"].get(p) == ont and p not in go["obsolete"]]
            if not parents:
                ia = 0.0
            else:
                n_term = len(term_to_proteins.get(term, ()))
                if any(p not in term_to_proteins for p in parents):
                    n_parents = 0
                else:
                    n_parents = len(set.intersection(*(term_to_proteins[p] for p in parents)))
                n_parents = max(n_parents, n_term)
                ia = -math.log2((n_term + 1) / (n_parents + 1))
            rows.append((term, ia))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        for term, ia in rows:
            fh.write(f"{term}\t{ia:.6f}\n")
    print(f"IA file: {len(rows)} terms -> {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", help="CSV or CSV.GZ file produced by predict.py")
    parser.add_argument("--split", default="test", choices=["eval", "test"])
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("-o", "--out-dir", default="outputs/cafa_inputs")
    args = parser.parse_args()

    prepare_obo()
    go = read_go()
    prepare_ground_truth(args.split, args.out_dir, args.data_dir)
    prepare_predictions(args.predictions, go, args.out_dir)
    prepare_ia(go, Path(args.out_dir) / "ia.tsv", args.data_dir)


if __name__ == "__main__":
    main()