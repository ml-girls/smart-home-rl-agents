"""Pick the Stage-2 recipe from Stage-1 dev results; prints shell assignments (BENV, TENV, TEMP, NAMES).
Rule: start from r0 and add every single-factor change whose dev success beats r0 (best of each conflicting pair);
if none beats r0, use the best single run (r0 allowed)."""
import json, os

RECIPES = {  # name: (builder env, trainer env, rollout temperature)
    "r1_reward": ("REWARD=eq1", "", None),
    "r2_drgrpo": ("ADV=dr", "LOSS_NORM=const NORM_C=1000", None),
    "r3a_kl0": ("", "BETA=0", None),
    "r3b_kl01": ("", "BETA=0.1", None),
    "r4_cliphigh": ("", "CLIP_HI=0.28", None),
    "r5_dynsamp": ("SELECT=informative", "", None),
    "r6_curric": ("SELECT=hard", "", None),
    "r7_explore": ("", "ENT_COEF=0.005", "1.2"),
    "r8_posboost": ("POS_BOOST=0.5", "", None),
    "r9_turncred": ("KAPPA=0.5", "", None),
}
PAIRS = [("r3a_kl0", "r3b_kl01"), ("r5_dynsamp", "r6_curric")]
B0 = "REWARD=bin ADV=grpo KAPPA=0 SELECT=random POS_BOOST=0"

def score(n):
    p = "results/metrics_pscr_%s_dev.json" % n
    if not os.path.exists(p): return None
    m = json.load(open(p))["qt4-1"]; return (m["S"], m["Rbar"])

base = score("r0_base"); sc = {n: score(n) for n in RECIPES}; sc = {n: s for n, s in sc.items() if s}
chosen = []
if base:
    chosen = [n for n, s in sc.items() if s[0] > base[0]]
    for a, b in PAIRS:
        if a in chosen and b in chosen: chosen.remove(a if sc[a] < sc[b] else b)
if not chosen:
    allv = dict(sc); 
    if base: allv["r0_base"] = base
    best = max(allv, key=lambda n: allv[n]) if allv else "r0_base"
    chosen = [] if best == "r0_base" else [best]
benv = " ".join([B0] + [RECIPES[n][0] for n in chosen if RECIPES[n][0]])
tenv = " ".join(RECIPES[n][1] for n in chosen if RECIPES[n][1])
temp = next((RECIPES[n][2] for n in chosen if RECIPES[n][2]), "1.0")
names = ",".join(chosen) or "r0_base"
open(os.path.expanduser("~/logs/stage2_recipe.txt"), "w").write(
    "stage2 recipe: %s\nbase r0 dev (S,Rbar): %s\nbuilder env: %s\ntrainer env: %s\nrollout temperature: %s\n" % (names, base, benv, tenv, temp))
print("BENV='%s'; TENV='%s'; TEMP='%s'; NAMES='%s'" % (benv, tenv, temp, names))
