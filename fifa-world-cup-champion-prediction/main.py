import sys
import os

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import roc_auc_score


base = os.path.dirname(os.path.abspath(__file__))
datadir = os.path.join(base, "data")
modeldir = os.path.join(base, "models")
reportdir = os.path.join(base, "reports")

contmap = {
    "South America": 0,
    "Europe": 1,
    "North America": 2,
    "Africa": 3,
    "Asia": 4,
    "Oceania": 5,
}

featcols = [
    "world_cup_appearances_before",
    "fifa_ranking",
    "won_previous_world_cup",
    "runner_up_before",
    "host_nation",
    "continent_code",
    "ranking_score",
    "experience_score",
    "momentum_score",
    "host_advantage",
]

groundnames = {
    "world_cup_appearances_before": "prior world cup apps",
    "fifa_ranking": "fifa rank",
    "won_previous_world_cup": "defending champ",
    "runner_up_before": "last runner up",
    "host_nation": "host",
    "continent_code": "continent",
    "ranking_score": "1/rank score",
    "experience_score": "exp score",
    "momentum_score": "momentum",
    "host_advantage": "host x rank",
}


def load_history():
    p = os.path.join(datadir, "world_cup_results.csv")
    if not os.path.isfile(p):
        print("missing file", p)
        sys.exit(1)
    return pd.read_csv(p)


def load_teams(yr):
    p = os.path.join(datadir, "teams_%d.csv" % yr)
    if not os.path.isfile(p):
        print("missing file", p)
        sys.exit(1)
    return pd.read_csv(p)


def add_continent(df):
    out = df.copy()
    codes = []
    i = 0
    while i < len(out):
        c = out.iloc[i]["continent"]
        if c not in contmap:
            print("bad continent", c)
            sys.exit(1)
        codes.append(contmap[c])
        i = i + 1
    out["continent_code"] = codes
    return out


def rank_scores(df):
    s = []
    i = 0
    while i < len(df):
        r = int(df.iloc[i]["fifa_ranking"])
        if r < 1:
            r = 1
        s.append(1.0 / float(r))
        i = i + 1
    return s


def exp_scores(df):
    mx = 1
    i = 0
    while i < len(df):
        a = int(df.iloc[i]["world_cup_appearances_before"])
        if a > mx:
            mx = a
        i = i + 1
    s = []
    i = 0
    while i < len(df):
        a = int(df.iloc[i]["world_cup_appearances_before"])
        s.append(float(a) / float(mx))
        i = i + 1
    return s


def mom_scores(df):
    s = []
    i = 0
    while i < len(df):
        w = int(df.iloc[i]["won_previous_world_cup"])
        u = int(df.iloc[i]["runner_up_before"])
        s.append(w * 2 + u)
        i = i + 1
    return s


def make_features(df):
    w = df.copy()
    w["ranking_score"] = rank_scores(w)
    w["experience_score"] = exp_scores(w)
    w["momentum_score"] = mom_scores(w)
    ha = []
    i = 0
    while i < len(w):
        h = int(w.iloc[i]["host_nation"])
        ha.append(float(h) * w.iloc[i]["ranking_score"])
        i = i + 1
    w["host_advantage"] = ha
    x = pd.DataFrame()
    j = 0
    while j < len(featcols):
        x[featcols[j]] = w[featcols[j]].values
        j = j + 1
    return x


def make_labels(df):
    y = []
    i = 0
    while i < len(df):
        y.append(int(df.iloc[i]["is_champion"]))
        i = i + 1
    return pd.Series(y)


def build_models():
    m = {}
    m["logit"] = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])
    m["forest"] = Pipeline([
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=4, random_state=42)),
    ])
    m["boost"] = Pipeline([
        ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)),
    ])
    return m


def score_model(mdl, x, y, groups):
    logo = LeaveOneGroupOut()
    pr = cross_val_predict(mdl, x, y, cv=logo, groups=groups, method="predict_proba")
    p1 = pr[:, 1]
    ok = 0
    i = 0
    while i < len(p1):
        pred = 1
        if p1[i] < 0.5:
            pred = 0
        if pred == int(y.iloc[i]):
            ok = ok + 1
        i = i + 1
    acc = float(ok) / float(len(p1))
    auc = float(roc_auc_score(y, p1))
    return auc, acc


def pick_best(res):
    best = None
    bestauc = -1.0
    for name in res:
        if res[name][0] > bestauc:
            bestauc = res[name][0]
            best = name
    return best


def ensure_dir(d):
    if not os.path.isdir(d):
        os.makedirs(d)


def do_train():
    raw = add_continent(load_history())
    x = make_features(raw)
    y = make_labels(raw)
    groups = raw["year"].values

    models = build_models()
    res = {}
    for name in models:
        print("trying", name)
        auc, acc = score_model(models[name], x, y, groups)
        res[name] = (auc, acc)
        models[name].fit(x, y)
        print("  auc", auc, "acc", acc)

    winner = pick_best(res)
    print("picked", winner)

    ensure_dir(modeldir)
    joblib.dump(models[winner], os.path.join(modeldir, "wcup.model"))
    fp = open(os.path.join(modeldir, "winner.txt"), "w")
    fp.write(winner)
    fp.close()
    print("saved model")


def do_predict(yr, topn):
    mp = os.path.join(modeldir, "wcup.model")
    if not os.path.isfile(mp):
        print("run train first")
        sys.exit(1)

    mdl = joblib.load(mp)
    teams = add_continent(load_teams(yr))
    x = make_features(teams)
    pr = mdl.predict_proba(x)[:, 1]

    rows = []
    i = 0
    while i < len(teams):
        rows.append({
            "team": teams.iloc[i]["team"],
            "fifa_ranking": int(teams.iloc[i]["fifa_ranking"]),
            "prob": float(pr[i]),
            "pct": round(float(pr[i]) * 100.0, 2),
        })
        i = i + 1

    df = pd.DataFrame(rows)
    df = df.sort_values("prob", ascending=False).reset_index(drop=True)

    rnk = []
    i = 0
    while i < len(df):
        rnk.append(i + 1)
        i = i + 1
    df["rank"] = rnk

    ensure_dir(reportdir)
    outp = os.path.join(reportdir, "predictions_%d.csv" % yr)
    df.to_csv(outp, index=False)

    print("")
    print("world cup", yr)
    print("-" * 40)
    n = topn
    if n > len(df):
        n = len(df)
    i = 0
    while i < n:
        print(" %2d  %-16s  %5.2f%%  rank %d" % (
            df.iloc[i]["rank"],
            df.iloc[i]["team"],
            df.iloc[i]["pct"],
            df.iloc[i]["fifa_ranking"],
        ))
        i = i + 1
    print("")
    print(outp)


def get_weights(mdl):
    clf = mdl.named_steps["clf"]
    w = []
    if hasattr(clf, "coef_"):
        c = clf.coef_[0]
        i = 0
        while i < len(c):
            v = float(c[i])
            if v < 0:
                v = -v
            w.append(v)
            i = i + 1
    elif hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
        i = 0
        while i < len(imp):
            w.append(float(imp[i]))
            i = i + 1
    else:
        print("cant read weights")
        sys.exit(1)
    return w


def do_graph(yr):
    mp = os.path.join(modeldir, "wcup.model")
    if not os.path.isfile(mp):
        print("run train first")
        sys.exit(1)

    mdl = joblib.load(mp)
    weights = get_weights(mdl)

    pairs = []
    i = 0
    while i < len(featcols):
        nm = featcols[i]
        if nm in groundnames:
            lbl = groundnames[nm]
        else:
            lbl = nm
        pairs.append((lbl, weights[i]))
        i = i + 1

    pairs.sort(key=lambda t: t[1], reverse=True)

    lbls = []
    vals = []
    i = 0
    while i < len(pairs):
        lbls.append(pairs[i][0])
        vals.append(pairs[i][1])
        i = i + 1

    fig = plt.figure(figsize=(9, 7))
    fig.suptitle("world cup pick grounds %d" % yr)

    ax = fig.add_subplot(2, 1, 1)
    yp = np.arange(len(lbls))
    ax.barh(yp, vals, color="#804000")
    ax.set_yticks(yp)
    ax.set_yticklabels(lbls, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("weight")

    wname = "?"
    wp = os.path.join(modeldir, "winner.txt")
    if os.path.isfile(wp):
        fp = open(wp, "r")
        wname = fp.read().strip()
        fp.close()

    txt = "inputs from csv only\n"
    txt = txt + "trained on 1930-2022 semifinal rows\n"
    txt = txt + "model: " + wname + "\n\n"
    txt = txt + "top grounds:\n"
    txt = txt + "1 " + pairs[0][0] + "\n"
    txt = txt + "2 " + pairs[1][0] + "\n"
    txt = txt + "3 " + pairs[2][0] + "\n"

    ax2 = fig.add_subplot(2, 1, 2)
    ax2.axis("off")
    ax2.text(0.05, 0.95, txt, transform=ax2.transAxes, fontsize=9,
             verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    ensure_dir(reportdir)
    outp = os.path.join(reportdir, "grounds_%d.png" % yr)
    plt.savefig(outp, dpi=100)
    plt.close()
    print(outp)


def main():
    if len(sys.argv) < 2:
        print("usage:")
        print("  python main.py train")
        print("  python main.py predict [year] [top]")
        print("  python main.py graph [year]")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "train":
        do_train()
    elif cmd == "predict":
        yr = 2026
        topn = 10
        if len(sys.argv) > 2:
            yr = int(sys.argv[2])
        if len(sys.argv) > 3:
            topn = int(sys.argv[3])
        do_predict(yr, topn)
        do_graph(yr)
    elif cmd == "graph":
        yr = 2026
        if len(sys.argv) > 2:
            yr = int(sys.argv[2])
        do_graph(yr)
    else:
        print("unknown cmd", cmd)
        sys.exit(1)


if __name__ == "__main__":
    main()
