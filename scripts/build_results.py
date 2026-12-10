import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")

DATASET_ARCHIVE = {
    "name": "CICIDS2017_improved.zip (corrected release, 5 day files: monday.csv ... friday.csv)",
    "source": "Engelen et al. / Liu et al. (CNS 2022), https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/",
    "sha256": "97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883",
}
# The same experiments on the original MachineLearningCSV release (sha256 c3f26274...7928), kept for the
# comparison in the paper; they were produced by this code before the switch to the corrected release.
ORIGINAL_DIR = os.path.join(RES, "original_cicids2017")

FILES = {
    "exp1": "exp1.json", "exp2": "exp2.json", "exp2_hard": "exp2_hard.json", "exp3": "exp3.json",
    "exp4": "exp4.json", "exp4_hard": "exp4_hard.json",
    "ablation": "ablation.json", "ablation_hard": "ablation_hard.json", "mia_canary": "mia_canary.json",
    "exp5_temporal": "exp5_temporal.json", "robust_checks": "robust_checks.json",
    "extra_controls": "extra_controls.json", "attack_checks": "attack_checks.json",
    "unsw_benchmark": "unsw_benchmark.json",
}


OPTIONAL = {"extra_controls", "attack_checks", "unsw_benchmark"}


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        sys.exit(f"missing {p}; run scripts/run_all.sh first")
    with open(p) as f:
        return json.load(f)


def main():
    out = {"provenance": {"dataset_archive": DATASET_ARCHIVE,
                          "generated_by": "scripts/run_all.sh -> scripts/build_results.py"}}
    for key, fname in FILES.items():
        if key in OPTIONAL and not os.path.exists(os.path.join(RES, fname)):
            print(f"note: {fname} not found; the paper leaves out the sections that use it")
            continue
        d = load(fname)
        d.pop("runs", None)
        out[key] = d
    if os.path.isdir(ORIGINAL_DIR):
        orig = {}
        for name in ("exp1", "exp5_temporal", "robust_checks", "extra_controls"):
            with open(os.path.join(ORIGINAL_DIR, name + ".json")) as f:
                d = json.load(f)
            d.pop("runs", None)
            if name == "robust_checks":
                d = {"fixed_fpr": d["fixed_fpr"], "fixed_fpr_temporal": d["fixed_fpr_temporal"]}
            if name == "extra_controls":
                d = {"pool10": d["pool10"], "pool_only": d["pool_only"]}
            orig[name] = d
        out["original_cicids2017"] = orig
    stats = os.path.join(RES, "cicids_release_stats.json")
    if os.path.exists(stats):
        with open(stats) as f:
            out["cicids_release_stats"] = json.load(f)
    out["provenance"]["cicids_config"] = out["exp1"]["config"]
    out["provenance"]["cicids_config_hash"] = out["exp1"]["config_hash"]
    out["provenance"]["synthetic_config"] = out["exp2"]["config"]
    out["provenance"]["env"] = out["exp1"]["env"]
    with open(os.path.join(RES, "paper_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(RES, "paper_results.json"))


if __name__ == "__main__":
    main()
