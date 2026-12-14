import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

os.umask(0o077)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/processed"

df = pd.read_csv(DATA_DIR / "dataset.csv")

counts = df["label"].value_counts()
eligible = counts[counts >= 20].index

baseline = df[df["label"].isin(eligible)].reset_index(drop=True)

outer = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_val_idx, test_idx = next(
    outer.split(
        baseline,
        baseline["label"],
        baseline["thread_id"]
    )
)

train_val = baseline.iloc[train_val_idx].reset_index(drop=True)
test = baseline.iloc[test_idx]

inner = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    inner.split(
        train_val,
        train_val["label"],
        train_val["thread_id"]
    )
)

train = train_val.iloc[train_idx]
val = train_val.iloc[val_idx]

assert not set(train.thread_id) & set(test.thread_id)
assert not set(train.thread_id) & set(val.thread_id)
assert not set(val.thread_id) & set(test.thread_id)

for name, data in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    assert set(data["label"]) == set(eligible), (
        f"{name} is missing a class"
    )

for name, data in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    path = DATA_DIR / f"{name}.csv"
    data.to_csv(path, index=False)
    path.chmod(0o600)

    print(f"\n{name.upper()}: {len(data)} emails")
    print(data["label"].value_counts())

print(f"\nBaseline dataset: {len(baseline)}")
print(f"Deferred emails: {len(df) - len(baseline)}")