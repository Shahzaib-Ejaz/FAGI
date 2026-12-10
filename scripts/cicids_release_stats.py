"""Facts about the corrected CICIDS2017 release that the paper quotes but the loader does not record:
flows per day file, flows dropped as "Attempted", the label set, and which attack labels the chronological
split tests on without having seen them in training. Writes experiments/results/cicids_release_stats.json.

    python scripts/cicids_release_stats.py [--data_path data/cicids2017_improved/]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/cicids2017_improved/")
    ap.add_argument("--output", default="experiments/results/cicids_release_stats.json")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.data_path, "*.csv")))
    per_day, attempted, labels = {}, 0, {}
    for p in files:
        lab = pd.read_csv(p, usecols=["Label"], low_memory=False)["Label"].astype(str).str.strip()
        per_day[os.path.basename(p)] = int(len(lab))
        att = lab.str.contains("Attempted")
        attempted += int(att.sum())
        for k, v in lab[~att].value_counts().items():
            labels[k] = labels.get(k, 0) + int(v)
    from cicids_folds import CICIDSFolds
    T = CICIDSFolds(args.data_path, protocol="temporal")
    tr, te = T.splits[0]
    seen = set(T.labels[tr]) - {"BENIGN"}
    test_only = sorted(set(T.labels[te]) - seen - {"BENIGN"})
    out = {"files": per_day, "raw_rows": int(sum(per_day.values())), "dropped_attempted": attempted,
           "labels_after_attempted": labels, "n_attack_labels": len([k for k in labels if k != "BENIGN"]),
           "temporal_test_only_attacks": test_only,
           "temporal_test_only_counts": {k: int((T.labels[te] == k).sum()) for k in test_only}}
    with open(os.path.join(ROOT, args.output), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
