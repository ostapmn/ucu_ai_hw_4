import sys

import pandas as pd

sys.path.insert(0, "src")
import common as c

path = sys.argv[1]
sample = pd.read_csv("data/sample_submission.csv", dtype=str, keep_default_na=False)
sub = pd.read_csv(path, dtype=str, keep_default_na=False)
assert list(sub.columns) == ["id", "answer"], sub.columns
assert len(sub) == len(sample) == sub["id"].nunique()
assert (sub["id"] == sample["id"]).all()
bad = sub[sub["answer"].map(lambda x: c.canonical(x) != x)]
assert bad.empty, bad.head()
print("SUBMISSION OK", len(sub), "zeros", int((sub["answer"] == "0").sum()))
