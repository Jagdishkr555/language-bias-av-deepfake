"""FakeAVCeleb listening check: is the false-alarm excess about the spoken language or the accent?

Inputs (in <results folder>/fakeavceleb/):
  fav_scored.csv          detector scores per clip (written by notebooks/fakeavceleb-check.ipynb)
  fav_lid.csv             Whisper large-v3 language identification (notebooks/fakeavceleb-lid.ipynb)
  listening_answers.csv   our verdict after listening to every clip Whisper called non-English
                          (columns: clip_id, whisper_guess, my_language, note)

Groups (real clips only):
  EN           Whisper p(English) > 0.9
  STRICT nonEN listened, and no English is spoken (German, Korean, Mandarin, or "not English, not sure which")
  MIXED        listened, English mixed with another language
  ACCENTED-EN  listened, English (Whisper was wrong)

For each score the threshold is the 95th percentile of EN clips (5% false positives on English);
higher score = more likely fake. Intervals: 2000-replicate clip bootstrap (seed 1247) with the
threshold re-set in every replicate, plus exact Clopper-Pearson intervals and two-sided Fisher tests.

Usage: python fakeavceleb_listening_check.py <results folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, fisher_exact
from sklearn.metrics import roc_auc_score

ROOT = Path(sys.argv[1]) / "fakeavceleb"
SCORES = ["nf_sparsity", "nf_magnitude", "avh"]
N_BOOT = 2000
SEED = 1247
P_EN = 0.9

sc = pd.read_csv(ROOT / "fav_scored.csv")
lid = pd.read_csv(ROOT / "fav_lid.csv")
ans = pd.read_csv(ROOT / "listening_answers.csv")

real = sc[sc.label == 0].merge(lid[["clip_id", "p_en"]], on="clip_id").merge(
    ans[["clip_id", "my_language"]], on="clip_id", how="left")
en = real[(real.p_en > P_EN) & real.my_language.isna()]
listened = real[real.my_language.notna()]
is_mixed = listened.my_language.str.startswith("Mixed")
is_en = listened.my_language == "English"
groups = {
    "STRICT nonEN": listened[~is_mixed & ~is_en],
    "nonEN+MIXED": listened[~is_en],
    "ACCENTED-EN": listened[is_en],
}
EA = "Asian (East)"


def fpr_stats(e, n, rng):
    """FPR of EN and of group n at the EN 95th-percentile threshold, AUC, and bootstrap CIs."""
    thr = np.quantile(e, 0.95)
    fe, fn = (e > thr).mean(), (n > thr).mean()
    y = np.r_[np.zeros(len(e)), np.ones(len(n))]
    auc = roc_auc_score(y, np.r_[e, n])
    boot_d, boot_a = [], []
    for _ in range(N_BOOT):
        eb = rng.choice(e, len(e))
        nb = rng.choice(n, len(n))
        t = np.quantile(eb, 0.95)
        boot_d.append((nb > t).mean() - (eb > t).mean())
        boot_a.append(roc_auc_score(y, np.r_[eb, nb]))
    ci = lambda v: np.nanpercentile(v, [2.5, 97.5])
    return thr, fe, (n > thr).sum(), fn, auc, ci(boot_a), fn - fe, ci(boot_d)


rng = np.random.default_rng(SEED)
for name, g in groups.items():
    print(f"\n## {name} ({len(g)}) {g.race.value_counts().to_dict()}")
    for sub, sel_e, sel_n in [
        ("ALL", en, g),
        ("EAST-ASIAN", en[en.race == EA], g[g.race == EA]),
        ("NON-EAST-ASIAN", en[en.race != EA], g[g.race != EA]),
    ]:
        if len(sel_n) == 0:
            continue
        for s in SCORES:
            e, n = sel_e[s].to_numpy(), sel_n[s].to_numpy()
            thr, fe, k, fn, auc, auc_ci, d, d_ci = fpr_stats(e, n, rng)
            print(f"{sub} {s}: nEN={len(e)} nN={len(n)} AUC={auc:.3f} [{auc_ci[0]:.3f},{auc_ci[1]:.3f}]  "
                  f"FPR EN={fe:.3f} N={k}/{len(n)}={fn:.3f} diff={d:+.3f} CI [{d_ci[0]:.3f},{d_ci[1]:.3f}]")

# per-clip table for the listened clips (sparsity)
thr = np.quantile(en.nf_sparsity, 0.95)
print(f"\nsparsity thr {thr:.4f}")
tab = listened.assign(flag=listened.nf_sparsity > thr)[["clip_id", "race", "my_language", "nf_sparsity", "flag"]]
print(tab.sort_values(["my_language", "clip_id"]).to_string(index=False))


def clopper_pearson(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return 100 * lo, 100 * hi


k_en, n_en = int((en.nf_sparsity > thr).sum()), len(en)
print(f"\n## exact (Clopper-Pearson) CIs and Fisher tests vs English {k_en}/{n_en}, sparsity")
lo, hi = clopper_pearson(k_en, n_en)
print(f"EN {k_en}/{n_en}={100 * k_en / n_en:.1f}% [{lo:.1f}, {hi:.1f}]")
mixed = listened[is_mixed]
for label, g in [
    ("strict nonEN", groups["STRICT nonEN"]),
    ("nonEN+mixed", groups["nonEN+MIXED"]),
    ("mixed only", mixed),
    ("accented EN", groups["ACCENTED-EN"]),
    ("EA strict", groups["STRICT nonEN"].query("race == @EA")),
    ("EA accented EN", groups["ACCENTED-EN"].query("race == @EA")),
]:
    k, n = int((g.nf_sparsity > thr).sum()), len(g)
    lo, hi = clopper_pearson(k, n)
    p = fisher_exact([[k, n - k], [k_en, n_en - k_en]])[1]
    print(f"{label} {k}/{n}={100 * k / n:.1f}% [{lo:.1f}, {hi:.1f}] Fisher p={p:.2g}")
