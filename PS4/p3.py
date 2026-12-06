import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

SEED = 0
N_BOOT = 1000
GB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.1, random_state=SEED)

def fairness_stats(s, y, z):
    dp = s[z == 1].mean() - s[z == 0].mean()
    eo = s[(z == 1) & (y == 1)].mean() - s[(z == 0) & (y == 1)].mean()
    r = np.abs(y - s)
    pp = r[z == 1].mean() - r[z == 0].mean()
    return dp, eo, pp

def evaluate(name, s, y, z, rng):
    acc = np.mean((s >= 0.5) == y)
    dp, eo, pp = fairness_stats(s, y, z)
    n = len(y)
    boot = np.array([fairness_stats(s[i], y[i], z[i]) for i in (rng.integers(0, n, n) for _ in range(N_BOOT))])
    se = boot.std(0, ddof=1)
    return dict(classifier=name, accuracy=acc, DP=dp, DP_se=se[0], EO=eo, EO_se=se[1], PP=pp, PP_se=se[2])

def run(df, sens):
    y = df["income"].to_numpy().astype(int)
    z = df[sens].to_numpy().astype(int)
    X = df.drop(columns=["income"]).astype(float)
    Xtr, Xte, ytr, yte, ztr, zte = train_test_split(X, y, z, test_size=0.2, stratify=y, random_state=SEED)

    ftu = GradientBoostingClassifier(**GB_PARAMS).fit(Xtr.drop(columns=[sens]), ytr)
    s_ftu = ftu.predict_proba(Xte.drop(columns=[sens]))[:, 1]

    full = GradientBoostingClassifier(**GB_PARAMS).fit(Xtr, ytr)
    s_full = full.predict_proba(Xte)[:, 1]
    s_by_z = []
    for v in (0, 1):
        Xv = Xte.copy()
        Xv[sens] = v
        s_by_z.append(full.predict_proba(Xv)[:, 1])
    s_inv = np.mean(s_by_z, axis=0) 

    rng = np.random.default_rng(SEED)
    rows = [evaluate(n, s, yte, zte, rng) for n, s in
            [("FTU", s_ftu), ("aware f(x,z)", s_full), ("f_inv", s_inv)]]
    out = pd.DataFrame(rows)
    out.insert(0, "sensitive", sens)
    scores = dict(FTU=s_ftu, f_inv=s_inv)
    return out, scores, zte, yte

def main():
    df = pd.read_csv(os.path.join(HERE, "fairness_data.csv"))
    print(f"n = {len(df)}, P(Y=1) = {df.income.mean():.3f}")
    print(df.groupby("Z").income.mean().rename("P(Y=1|Z)"))
    print(df.groupby("sex").income.mean().rename("P(Y=1|sex)"))

    res_z, sc_z, z_z, y_z = run(df, "Z")
    res_s, sc_s, z_s, y_s = run(df.drop(columns=["Z"]), "sex")

    res = pd.concat([res_z, res_s]).round(4)
    res.to_csv(os.path.join(RES, "p3_results.csv"), index=False)
    print(res.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    names = ["FTU", "aware f(x,z)", "f_inv"]
    colors = ["#4C72B0", "#8C8C8C", "#55A868"]
    width = 0.25
    for ax, stat in zip(axes, ["DP", "EO", "PP"]):
        for k, (nm, c) in enumerate(zip(names, colors)):
            vals, ses = [], []
            for r in (res_z, res_s):
                row = r[r.classifier == nm].iloc[0]
                vals.append(row[stat])
                ses.append(row[stat + "_se"])
            ax.bar(np.arange(2) + (k - 1) * width, vals, width, yerr=2 * np.array(ses), capsize=3,
                   color=c, label=nm.replace("f_inv", r"$f^{\mathrm{inv}}$"))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(2), ["synthetic $Z$", "sex"])
        ax.set_title(stat)
    axes[0].legend(fontsize=8)
    fig.suptitle("Test-set fairness statistics ($\\pm 2$ bootstrap s.e.)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p3_fairness_stats.png"), dpi=150)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    bins = np.linspace(0, 1, 41)
    for i, (sc, zz, lab) in enumerate([(sc_z, z_z, "Z"), (sc_s, z_s, "sex")]):
        for j, key in enumerate(["FTU", "f_inv"]):
            ax = axes[i, j]
            for v, c in [(0, "#4C72B0"), (1, "#C44E52")]:
                ax.hist(sc[key][zz == v], bins=bins, density=True, alpha=0.5, color=c, label=f"{lab}={v}")
            ax.set_yscale("log")
            title = "FTU" if key == "FTU" else r"$f^{\mathrm{inv}}$"
            ax.set_title(f"{title}, sensitive attribute {lab}")
            ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel(r"predicted probability $\sigma(\hat f(x))$")
    for ax in axes[:, 0]:
        ax.set_ylabel("density (log scale)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p3_score_hist.png"), dpi=150)

if __name__ == "__main__":
    main()
