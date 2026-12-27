"""Statistical Silence Watch: data ages, forecasts and tests from UN Comtrade release dates.

    python src/ssw.py fetch     download the current availability records (keeps a dated snapshot)
    python src/ssw.py build     compute the index, the back-test and the website data
"""
import csv, datetime as dt, gzip, json, sys, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, SITE, SNAP = ROOT / "data", ROOT / "docs", ROOT / "data" / "snapshots"
URL = "https://comtradeapi.un.org/public/v1/getDA/C/{}/HS"
COLS = ["iso3", "freq", "period", "first_released", "last_released"]
START, TRAIN0 = 2003 * 12 + 1, 2007 * 12 + 12          # month number = year*12 + month
NAMES = ["age", "excess_age", "past_silence", "monthly_share", "month_sin", "month_cos"]


def mnum(y, m): return y * 12 + m
def label(n): return f"{(n - 1) // 12}-{(n - 1) % 12 + 1:02d}"


def fetch():
    rows = []
    for f in "MA":
        with urllib.request.urlopen(URL.format(f), timeout=180) as r:
            d = json.load(r)
        if d.get("error") or len(d["data"]) < 1000 or d["count"] != len(d["data"]):
            raise SystemExit(f"Unexpected or incomplete answer from UN Comtrade ({f})")
        rows += [[x["reporterISO"], f, x["period"], x["firstReleased"][:10], x["lastReleased"][:10]] for x in d["data"]]
    save_snapshot(rows, dt.datetime.now(dt.timezone.utc).date())


def save_snapshot(rows, day):
    SNAP.mkdir(parents=True, exist_ok=True)
    with gzip.open(SNAP / f"availability_{day}.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(sorted(rows, key=lambda r: (r[0], r[1], str(r[2]))))


def load():
    path = sorted(SNAP.glob("availability_*.csv.gz"))[-1]
    day = dt.date.fromisoformat(path.name[13:23])
    with gzip.open(path, "rt") as f: rel = list(csv.DictReader(f))
    with open(DATA / "countries.csv", encoding="utf-8") as f: countries = list(csv.DictReader(f))
    return day, rel, countries


def ages(rel, iso, end):
    """Data age and monthly coverage at each month end from START to end, using only releases by then."""
    pos, T = {c: i for i, c in enumerate(iso)}, end - START + 1
    fresh = np.full((len(iso), T), -1.0)
    mon = [[] for _ in iso]
    for r in rel:
        i = pos.get(r["iso3"])
        if i is None: continue
        y, m = int(r["first_released"][:4]), int(r["first_released"][5:7])
        p = int(r["period"]); per = mnum(p // 100, p % 100) if r["freq"] == "M" else mnum(p, 12)
        k = max(mnum(y, m) - START, 0)
        if k >= T: continue
        fresh[i, k] = max(fresh[i, k], per)
        if r["freq"] == "M": mon[i].append((k, per))
    fresh = np.maximum.accumulate(fresh, axis=1)
    now = np.arange(START, end + 1)
    age = np.where(fresh > 0, now - fresh, np.nan)
    share = np.zeros_like(age)
    for i, L in enumerate(mon):
        for k, per in L:                               # month `per` counts while it is within the last 12
            a, b = max(k, per - START), min(T, per - START + 12)
            if b > a: share[i, a:b] += 1 / 12
    return age, share


def features(age, share, silent_at):
    C, T = age.shape
    X = np.full((C, T, 6), np.nan)
    X[:, :, 0] = age
    lags = np.stack([np.pad(age, ((0, 0), (12 * k, 0)), constant_values=np.nan)[:, :T] for k in (1, 2, 3)])
    n = (~np.isnan(lags)).sum(0)
    usual = np.where(n > 0, np.nansum(lags, 0) / np.maximum(n, 1), age)
    X[:, :, 1] = age - usual
    sil = np.where(np.isnan(age), 0, age >= silent_at); known = ~np.isnan(age)
    cs = np.pad(np.cumsum(sil, 1), ((0, 0), (1, 0))); ck = np.pad(np.cumsum(known, 1), ((0, 0), (1, 0)))
    for t in range(T):
        a = max(0, t - 60)
        X[:, t, 2] = (cs[:, t] - cs[:, a]) / np.maximum(ck[:, t] - ck[:, a], 1)
    X[:, :, 3] = share
    m = (np.arange(T) + START - 1) % 12
    X[:, :, 4], X[:, :, 5] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    return X


def outcome(age, silent_at):
    C, T = age.shape
    y = np.full((C, T), np.nan)
    for t in range(T - 12): y[:, t] = (age[:, t + 1:t + 13] >= silent_at).any(1)
    return y


def fit(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]; b = np.zeros(Z.shape[1])
    P = lam * np.eye(len(b)); P[0, 0] = 0
    for _ in range(100):
        p = 1 / (1 + np.exp(-Z @ b))
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + P, Z.T @ (y - p) - P @ b)
        b += step
        if np.abs(step).max() < 1e-9: break
    return mu, sd, b


def predict(model, X):
    mu, sd, b = model
    return 1 / (1 + np.exp(-np.c_[np.ones(len(X)), (X - mu) / sd] @ b))


def auc(y, p):
    o = np.argsort(p, kind="mergesort"); s = p[o]
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y[o] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def avg_precision(y, p):
    o = np.argsort(-p, kind="mergesort"); yy, pp = y[o], p[o]
    last = np.r_[np.diff(pp) != 0, True]
    tp = np.cumsum(yy)[last]; n = np.arange(1, len(yy) + 1)[last]
    return float((np.diff(np.r_[0, tp]) * tp / n).sum() / yy.sum())


def backtest(age, share, silent_at, first=mnum(2015, 12), draws=1000):
    T = age.shape[1]; X = features(age, share, silent_at); y = outcome(age, silent_at)
    ok = (~np.isnan(age)) & (age < silent_at)
    rows = []
    for t0 in range(first - START, T - 12, 12):
        tr = ok.copy(); tr[:, :TRAIN0 - START] = False; tr[:, t0 - 11:] = False   # outcome known by t0
        te = ok.copy(); te[:, :t0] = False; te[:, min(t0 + 12, T - 12):] = False
        ci, ti = np.where(te); Xt, yt = X[tr], y[tr]
        B = [0, 4, 5]
        pc, pb = predict(fit(Xt, yt), X[te]), predict(fit(Xt[:, B], yt), X[te][:, B])
        rows += list(zip(ci, ti, y[te], pc, pb, [yt.mean()] * len(ci)))
    R = np.array(rows, float); c, yy = R[:, 0].astype(int), R[:, 2]
    out = {"n": len(R), "events": int(yy.sum()), "countries": len(set(c)), "from": label(first), "to": label(int(R[:, 1].max()) + START)}
    for k, name in ((3, "index"), (4, "age_rule"), (5, "base_rate")):
        p = R[:, k]
        out[name] = {"auc": float(auc(yy, p)), "avg_precision": avg_precision(yy, p), "brier": float(((p - yy) ** 2).mean())}
    rng = np.random.default_rng(20261226); groups = [np.where(c == i)[0] for i in np.unique(c)]
    dif = []
    for _ in range(draws):
        s = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]); a = yy[s]
        dif.append([auc(a, R[s, 3]) - auc(a, R[s, 4]), avg_precision(a, R[s, 3]) - avg_precision(a, R[s, 4]),
                    ((R[s, 3] - a) ** 2).mean() - ((R[s, 4] - a) ** 2).mean()])
    if draws:
        q = np.percentile(dif, [2.5, 97.5], axis=0)
        out["index_minus_age_rule_95ci"] = {k: [float(q[0, i]), float(q[1, i])] for i, k in enumerate(("auc", "avg_precision", "brier"))}
    return out, R


RULE = [0, 4, 5]                      # the published rule: data age and calendar month


def level(p): return "High" if p >= .5 else "Elevated" if p >= .2 else "Low"


def onsets(age, first):
    T = age.shape[1]
    return [(i, t) for i in range(len(age)) for t in range(max(1, first - START), T) if age[i, t] >= 24 and age[i, t - 1] < 24]


def build():
    day, rel, countries = load()
    end = mnum(day.year, day.month) - 1                 # latest completed month
    iso = [c["iso3"] for c in countries]; pop = np.array([float(c["population"] or 0) for c in countries])
    age, share = ages(rel, iso, end); T = age.shape[1]; t = T - 1
    today_age, _ = ages(rel, iso, end + 1)              # adds what arrived since the month end
    X, y = features(age, share, 24), outcome(age, 24)
    lit = (~np.isnan(age)) & (age < 24)
    tr = lit & ~np.isnan(y); tr[:, :TRAIN0 - START] = False
    prob = np.full(len(iso), np.nan); now = lit[:, t]
    prob[now] = predict(fit(X[tr][:, RULE], y[tr]), X[now, t][:, RULE])

    test, R = backtest(age, share, 24)
    robust = {"silent_at_30": backtest(age, share, 30)[0], "silent_at_36": backtest(age, share, 36)[0],
              "tests_from_2019": backtest(age, share, 24, mnum(2019, 12))[0]}
    lev = {}
    for name in ("Low", "Elevated", "High"):
        q = np.array([level(p) == name for p in R[:, 4]])
        lev[name] = {"forecasts": int(q.sum()), "went_silent": int(R[q, 2].sum()), "rate": float(R[q, 2].mean())}
    pred = {(int(r[0]), int(r[1])): level(r[4]) for r in R}
    on = onsets(age, mnum(2016, 12)); lead = {}
    for L in (3, 6, 9, 12):
        v = [pred[(i, k - L)] for i, k in on if (i, k - L) in pred]
        lead[L] = {"n": len(v), "high": v.count("High"), "elevated_or_high": len(v) - v.count("Low")}
    brief = lasting = 0
    for i, k in on:
        e = k
        while e < T and age[i, e] >= 24: e += 1
        brief += e < T and e - k <= 6; lasting += e - k > 24
    test.update(levels=lev, lead_months=lead, silences={"n": len(on), "ended_within_6_months": brief, "longer_than_24_months": lasting})

    # What happened to countries exactly one month short of silence at the same time of year?
    edge = [(i, k) for i in range(len(iso)) for k in range(mnum(2010, 1) - START, T - 1)
            if age[i, k] == 23 and (k - t) % 12 == 0]
    test["one_month_short_same_month"] = {"n": len(edge), "silent_next_month": int(sum(age[i, k + 1] >= 24 for i, k in edge))}

    sil = np.nan_to_num(age, nan=-1) >= 24
    trend = [{"month": label(START + k), "silent": int(sil[:, k].sum()), "scored": int((~np.isnan(age[:, k])).sum())}
             for k in range(mnum(2008, 1) - START, T)]
    out = []
    for i, c in enumerate(countries):
        a = age[i, t]; known = not np.isnan(a)
        k = t
        while known and k >= 0 and age[i, k] >= 24: k -= 1       # start of the current silence, as seen at the time
        status = "Never reported" if not known else "Silent" if a >= 24 else level(prob[i])
        last = START + t - int(a) if known else None
        out.append({"iso3": c["iso3"], "name": c["name"], "region": c["region"], "population": int(pop[i]),
                    "status": status, "age": int(a) if known else None, "latest_period": label(last) if known else None,
                    "silent_from": None if not known else label(last + 24) if a < 24 else label(START + k + 1) if k >= 0 else "before 2003",
                    "monthly": round(12 * share[i, t]) if known else 0,
                    "arrived_since": bool(known and today_age[i, -1] < a + 1),
                    "history": [None if np.isnan(v) else int(v) for v in age[i, mnum(2012, 12) - START:]]})
    result = {"month": label(end), "data_date": str(day), "history_from": "2012-12",
              "silent": int(sil[:, t].sum()), "silent_population": int(pop[sil[:, t]].sum()),
              "never": int(np.isnan(age[:, t]).sum()), "scored": int((~np.isnan(age[:, t])).sum()),
              "trend": trend, "test": test, "countries": out}
    (DATA / "test_results.json").write_text(json.dumps({"main": test, "robustness": robust}, indent=1))
    fields = ["iso3", "name", "region", "population", "status", "age", "latest_period", "silent_from", "monthly"]
    for path in (DATA / "latest.csv", SITE / "latest.csv"):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields, extrasaction="ignore"); w.writeheader(); w.writerows(out)
    with open(DATA / "history.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["iso3", "month", "data_age_months", "silent"])
        for i, code in enumerate(iso):
            w.writerows([code, label(START + k), int(age[i, k]), int(sil[i, k])] for k in range(T) if not np.isnan(age[i, k]))
    log = DATA / "forecast_log.csv"                     # past rows are never changed
    old = log.read_text().splitlines() if log.exists() else ["month,data_date,iso3,status,data_age_months"]
    if not any(l.startswith(label(end) + ",") for l in old[1:]):
        old += [f"{label(end)},{day},{c['iso3']},{c['status']},{'' if c['age'] is None else c['age']}" for c in out]
        log.write_text("\n".join(old) + "\n")
    html = (ROOT / "src" / "page.html").read_text(encoding="utf-8")
    (SITE / "index.html").write_text(html.replace("/*DATA*/null", json.dumps(result, separators=(",", ":")).replace("<", "\\u003c")), encoding="utf-8")
    return result


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch": fetch()
    elif cmd == "build":
        r = build(); print(r["month"], "silent:", r["silent"], "| scored:", r["scored"], "| never reported:", r["never"])
    else: raise SystemExit(__doc__)
