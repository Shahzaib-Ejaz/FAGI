module.exports = function ({ TP, TPB, B, AB, M, pct, pp, int, claim, w, FXT, FXCV, AC }) {
  const cv05 = (k) => M(FXCV[k]["fixed_0.01_0.5"]);
  const mt = (k, e) => M(FXT[k][`fixed_0.01_${e}`]);
  const mtKeys = Object.keys(FXT);
  const poolT = mtKeys.filter((k) => k !== "mlp_dp");
  const keys = TP.models.map((m) => m.key);
  const c = (k) => M(TPB[k].clean);
  const r = (k, e) => M(TPB[k][`worst_recall_eps${e}`]);
  const best = keys.reduce((x, k) => (c(k) > c(x) ? k : x), keys[0]);
  const lc = TP.label_counts;
  const absent = Object.entries(lc).filter(([l, v]) => l !== "BENIGN" && v.test === 0).map(([l]) => l);
  const present = Object.entries(lc).filter(([l, v]) => l !== "BENIGN" && v.test > 0).map(([l]) => l);
  const recallOf = (k, l) => (TPB[k].per_class_seed0[l] || {}).recall;
  const few = present.filter((l) => lc[l].train > 0 && lc[l].train < 0.05 * lc[l].test);  // nearly unseen in training
  const drop0 = (k) => M((B[k] || AB[k]).clean) - c(k);
  const minC = Math.min(...keys.map(c)), maxDrop = Math.max(...keys.map(drop0));
  const mt05 = (k) => mt(k, "0.5"), maxMt05 = Math.max(...mtKeys.map(mt05));
  const poolFpr = poolT.map((k) => M(FXT[k].pool_realized_test_fpr));
  const only = TP.labels_only_in_test;
  claim(minC > 0.98, "every model keeps more than 98% clean accuracy on the chronological split");
  claim(maxDrop < 0.02, "no model loses two points of clean accuracy from cross-validation to the chronological split");
  claim(only.every((l) => keys.every((k) => (recallOf(k, l) || 0) < 0.05)), "no model detects the attack labels that occur only in the test portion");
  claim(few.every((l) => keys.every((k) => recallOf(k, l) > 0.95)), "labels nearly absent from training are still detected by every model");
  claim(maxMt05 < 0.25, "at eps_adv=0.5 and a matched rate no model keeps a quarter of attacked flows on the chronological split");
  claim(cv05("fagi_no_dp") - mt05("fagi_no_dp") > 0.2, "FAGI without DP loses more than 20 points of matched recall at 0.5 from CV to the chronological split");
  claim(poolFpr.every((v) => v > 0.005 && v < 0.015), "pool-calibrated thresholds stay within half a point of 1% FPR on the chronological split");

  const intro = `Random cross-validation lets a model see flows from the same attack burst it is tested on {arp}. As a stricter check, we order the stratified sample's flows from each of the five day files by timestamp, train on the first 70% of each day and test on the last 30%, and keep everything else unchanged. The corrected release carries timestamps, so this is a chronological split within each day, which keeps attack bursts apart; it does not hold out whole days. The training portion is split in half into private set and pool (${int(TP.split.private_train)} flows each), and ${int(TP.split.attacked_malicious)} malicious test flows are attacked. ${only.join(" and ")} ${only.length === 1 ? "occurs" : "occur"} only in the test portion; ${absent.length} attack labels (${absent.join(", ")}) occur only in training; ${few.length ? `and ${few.map((l) => `${l} has ${int(lc[l].train)} training flows against ${int(lc[l].test)} test flows`).join(", ")}. ` : ""}Table VI reports one split with ${TPB.fagi.clean.n} seeds.`;

  // Cross-validation per-label matched recall (attack_checks.per_label), reweighted to the test portion's label mix.
  const mixKeys = ["knn", "gnn", "fagi_no_dp", "fagi"];
  const mix = (k) => { let a = 0, n = 0; for (const [l, v] of Object.entries(lc)) { if (l === "BENIGN" || !v.test || !AC.per_label[l]) continue; a += v.test * AC.per_label[l][k]; n += v.test; } return a / n; };
  const easyAbsent = absent.filter((l) => AC.per_label[l] && AC.per_label[l].n >= 500 && mixKeys.every((k) => AC.per_label[l][k] > 0.8));
  const lstE = (x) => (x.length > 1 ? `${x.slice(0, -1).join(", ")} and ${x[x.length - 1]}` : x[0]);
  claim(easyAbsent.length >= 2, "several labels that stay detected under CV are absent from the chronological test portion");
  const testMal = present.reduce((a, l) => a + lc[l].test, 0);
  const top = present.slice().sort((x, y) => lc[y].test - lc[x].test);
  claim(mixKeys.every((k) => mix(k) < 0.25 && mix(k) - mt05(k) > 0 && mix(k) - mt05(k) < 0.08), "reweighted to the test label mix, CV recall at 0.5 is under 25% and within 8 points above the chronological result");
  const body = `Clean detection survives the shift. Every model keeps at least ${pct(minC, 2)}% clean accuracy, no model loses more than ${pp(maxDrop, 0)} points from cross-validation, and ${few.length ? `${few.join(" and ")}, almost absent from training, ${few.length === 1 ? "is" : "are"} still detected by every model` : "the labels that occur in both portions are detected by every model"}; ${only.join(" and ")}, never seen in training, is missed by all of them. Thresholds calibrated on the pool, which comes from the first 70% of each day, also carry over: on the last 30% they flag ${pct(Math.min(...poolFpr), 2)}–${pct(Math.max(...poolFpr), 2)}% of benign flows for a 1% target (the private MLP, which trains on its pool, is left out). Under attack every model keeps at least ${pct(Math.min(...mtKeys.map((k) => mt(k, "0.1"))))}% of attacked flows at ε_{adv} = 0.1 and a matched 1% rate, but at ε_{adv} = 0.5 none keeps more than ${pct(maxMt05)}% (Table VI, last column): FAGI without DP ${pct(mt05("fagi_no_dp"))}%, against ${pct(cv05("fagi_no_dp"))}% under cross-validation, FAGI ${pct(mt05("fagi"))}%, the k-NN vote ${pct(mt05("knn"))}%, the GNN ${pct(mt05("gnn"))}%, and the random forest ${pct(mt05("rf"))}%. Most of this fall is the attack mix, not time. The test portion holds ${int(testMal)} malicious flows, ${pct(lc[top[0]].test / testMal, 0)}% of them ${top[0]}, while ${lstE(easyAbsent)}, which the pool-based models keep detected under cross-validation, do not occur in it at all, and ${top[0]} is among the labels that every pool-based model loses under attack even under cross-validation (Section V-C). Reweighting the cross-validation per-label recall to the test portion's label mix gives ${pct(Math.min(...mixKeys.map(mix)))}–${pct(Math.max(...mixKeys.map(mix)))}% for the k-NN vote and the three graph models, so the chronological split itself costs them only ${pp(Math.min(...mixKeys.map((k) => mix(k) - mt05(k))), 0)}–${pp(Math.max(...mixKeys.map((k) => mix(k) - mt05(k))), 0)} points. The split is therefore as much a test of which attack types appear late in each day as of time, and with one split and three seeds Table VI is descriptive; we do not rank models that differ by a point or two.`;

  return { maxMt05,
    intro, body,
    short: `On a chronological split that tests on the last part of each day, clean accuracy holds above ${Math.floor(100 * minC)}%, but at ε_{adv} = 0.5 no model keeps more than ${pct(maxMt05)}% of attacked flows detected, mostly because the attacks late in each day are the hard ones.`,
    abstract: `On a chronological split that tests on the last part of each day, clean accuracy holds above ${Math.floor(100 * minC)}%, but at ε_{adv} = 0.5 no model keeps more than ${pct(maxMt05)}% of attacked flows detected at a matched 1% false-positive rate, mostly because the attacks late in each day are the hard ones.`,
    discussion: `On the chronological split clean detection carries over to later traffic, and robustness at ε_{adv} = 0.5 is low, but mostly because the late attacks are the hard ones: reweighted to the same attack mix, cross-validation predicts nearly the same numbers.`,
  };
};
