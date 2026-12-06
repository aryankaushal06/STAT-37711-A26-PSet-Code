import os
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

RANDOM_SEED = 42
B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
URL = "https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/"
COLS = ["treatment", "age", "education", "black", "hispanic", "married", "nodegree", "RE74", "RE75", "RE78"]

NB_EST, NB_HALF = 1300.9807431649592, 1622.6924287596182

def read(name):
    path = os.path.join(DATA, name)
    src = path if os.path.exists(path) else URL + name
    return pd.read_csv(src, header=None, sep=r"\s\s", names=COLS, engine="python")

def load_lalonde():
    df = pd.concat([read("psid_controls.txt"), read("nswre74_treated.txt")]).reset_index(drop=True)
    df = df.drop(["nodegree"], axis=1)
    df["pos74"] = (df["RE74"] > 0).astype(int)
    df["pos75"] = (df["RE75"] > 0).astype(int)
    df["treatment"] = df["treatment"].astype(int)
    X = df.drop(columns=["RE78", "treatment"])
    return X, df["treatment"].to_numpy(), df["RE78"].to_numpy()

def make_Q_model(seed=RANDOM_SEED):
    return RandomForestRegressor(random_state=seed, n_estimators=500, max_depth=None, n_jobs=-1)

def with_a(X, a):
    Xa = X.copy()
    Xa["A"] = a
    return Xa

def att_plugin(X, A, Y, seed=RANDOM_SEED):
    q = make_Q_model(seed).fit(with_a(X, A), Y)
    Xt = X[A == 1]
    q1 = q.predict(with_a(Xt, 1))
    q0 = q.predict(with_a(Xt, 0))
    return np.mean(q1 - q0), np.mean(Y[A == 1] - q0)

def att_plugin_crossfit(X, A, Y, n_splits=10):
    q0 = np.full(len(Y), np.nan)
    q1 = np.full(len(Y), np.nan)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    XA = with_a(X, A)
    for tr, te in kf.split(XA):
        q = make_Q_model().fit(XA.iloc[tr], Y[tr])
        q0[te] = q.predict(with_a(X.iloc[te], 0))
        q1[te] = q.predict(with_a(X.iloc[te], 1))
    t = A == 1
    return np.mean(q1[t] - q0[t]), np.mean(Y[t] - q0[t])

def main():
    X, A, Y = load_lalonde()
    n, n1 = len(Y), A.sum()
    naive = Y[A == 1].mean() - Y[A == 0].mean()
    tau, tau_y = att_plugin(X, A, Y)
    tau_cf, tau_cf_y = att_plugin_crossfit(X, A, Y)

    rng = np.random.default_rng(RANDOM_SEED)
    boots = []
    t0 = time.time()
    for b in range(B):
        idx = rng.integers(0, n, n)
        Xb = X.iloc[idx].reset_index(drop=True)
        boots.append(att_plugin(Xb, A[idx], Y[idx], seed=b)[0])
        if (b + 1) % 50 == 0:
            print(f"bootstrap {b + 1}/{B} ({time.time() - t0:.0f}s)", flush=True)
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = boots.std(ddof=1)
    nb_lo, nb_hi = NB_EST - NB_HALF, NB_EST + NB_HALF

    np.savetxt(os.path.join(RES, "p2_bootstrap.txt"), boots)
    lines = [
        f"n = {n}, treated n1 = {n1}",
        f"naive difference in means      : {naive:.2f}",
        f"plug-in ATT (Q1-Q0 on treated) : {tau:.2f}",
        f"plug-in ATT (Y-Q0 on treated)  : {tau_y:.2f}",
        f"cross-fit plug-in (Q1-Q0)      : {tau_cf:.2f}",
        f"cross-fit plug-in (Y-Q0)       : {tau_cf_y:.2f}",
        f"bootstrap B = {B}: mean {boots.mean():.2f}, sd {se:.2f}",
        f"95% percentile CI  : [{lo:.2f}, {hi:.2f}] width {hi - lo:.2f}",
        f"95% normal CI      : [{tau - 1.96 * se:.2f}, {tau + 1.96 * se:.2f}]",
        f"notebook AIPTW     : {NB_EST:.2f}, CI [{nb_lo:.2f}, {nb_hi:.2f}] width {nb_hi - nb_lo:.2f}",
    ]
    with open(os.path.join(RES, "p2_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(boots, bins=40, color="#4C72B0", alpha=0.75, label=f"bootstrap replicates ($B={B}$)")
    ax.axvline(tau, color="k", lw=2, label=f"plug-in estimate {tau:.0f}")
    ax.axvspan(lo, hi, color="#4C72B0", alpha=0.15, label=f"plug-in 95% CI [{lo:.0f}, {hi:.0f}]")
    ax.errorbar(NB_EST, ax.get_ylim()[1] * 0.9, xerr=NB_HALF, fmt="o", color="#C44E52", capsize=5,
                label=f"notebook AIPTW {NB_EST:.0f} $\\pm$ {NB_HALF:.0f}")
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel(r"$\hat\tau^{\mathrm{ATT}}$ (1978 earnings, dollars)")
    ax.set_ylabel("Count")
    ax.set_title("Bootstrap distribution of the plug-in ATT estimator (LaLonde, PSID controls)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "p2_bootstrap.png"), dpi=150)

if __name__ == "__main__":
    main()
