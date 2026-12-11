from pathlib import Path
import pandas as pd
from pfp.data import DATA_DIR, ONTOLOGIES, load_split, read_fasta

train = load_split("train")
test_ids = [pid for pid, _ in read_fasta(DATA_DIR / "test.fasta")]

rows = []
for ont in ONTOLOGIES:
    n_annotated = (train[f"go_{ont}"].fillna("") != "").sum()
    vocab = pd.read_csv(DATA_DIR / f"vocab_{ont}.tsv", sep="\t")
    scores = vocab["n_train"] / n_annotated
    for pid in test_ids:
        for term, score in zip(vocab["go_id"], scores):
            rows.append((pid, term, round(float(score), 4)))

Path("outputs").mkdir(exist_ok=True)
pd.DataFrame(rows, columns=["ProteinID", "GOterm", "Score"]).to_csv(
    "outputs/naive_test.csv", index=False
)