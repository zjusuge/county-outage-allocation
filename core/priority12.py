"""Generate lists from forecast-time inputs. Python 3.10+, standard library only.
No saved ballot, selected county, policy outcome or reference list is read.
Use the separate historical feedback file only for eligible prior years.
"""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import fmean, pstdev, stdev
from math import sin, cos, radians, asin, sqrt, exp
import csv

MODELS = ("MORE-SCR", "LR", "SVM", "Ridge", "GB", "RF", "MLP", "DT", "NB")
BATCH = "ABCDEFGHIJKL"
C = range(11)
LISTS = tuple(combinations(C, 3))
CAPS = tuple(i / 20 for i in range(9))


def rows(inputs, name):
    with (inputs / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save(results, name, data):
    results.mkdir(exist_ok=True)
    with (results / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def grouped(inputs, name):
    d = defaultdict(list)
    for r in rows(inputs, name):
        d[r["id"]].append(r)
    return d


def zscore(x, floor):
    m, s = fmean(x), max(floor, pstdev(x))
    return [(v - m) / s for v in x]


def rank(x):
    return sorted(C, key=lambda k: (-x[k], k))


def best(u):
    ideal = [max(v) for v in zip(*u)]
    losses = [sum((a - b) ** 2 for a, b in zip(ideal, row)) for row in u]
    return min(range(len(u)), key=losses.__getitem__)


def distance(a, b):
    p, q = map(radians, a)
    s, t = map(radians, b)
    return 12742 * asin(
        sqrt(min(1.0, sin((p - s) / 2) ** 2 + cos(p) * cos(s) * sin((q - t) / 2) ** 2))
    )


def show(v, x):
    return "|".join(v["codes"][k] for k in sorted(x))


def init_storm(i, d, region, forest, reviews):
    """Rebuild the 12 batch reference choices and model-specific fallbacks."""
    d = sorted(d, key=lambda x: x["code"])

    def vector(key):
        return [float(r[key]) for r in d]

    codes = [q["code"] for q in d]
    g = set(rank(vector("age"))[:3])
    v = dict(
        id=i,
        storm=d[0]["storm"],
        codes=codes,
        g=g,
        cutoff=d[0]["cutoff"],
        hours=vector("hours"),
        tol=vector("tolerance")[0],
        lag=None,
        med=None,
        weak={},
        fixed={},
        risk={},
        ballots=[],
    )
    if d[0]["lag"]:
        assert all(
            q["stamp"] and q["stamp"] < "".join(c for c in q["cutoff"] if c.isdigit()) for q in d
        )
        v.update(lag=int(float(d[0]["lag"])), med=(vector("latest"), vector("q25")))
    wind = zscore(vector("wind_T"), 0.05)
    pair = zscore(vector("pair"), 0.07)
    logistic = vector("logistic")
    xy = list(zip(vector("lat"), vector("lon")))
    aux_top = set(rank(logistic)[:3])
    feasible = [s for s in LISTS if g.intersection(s)]
    f = len(feasible) / len(LISTS)
    bonus = [
        f**1.5 * len(aux_top.intersection(s)) * (0.5 + 1.5 / (1 + exp(12 * (max(logistic) - 0.5))))
        for s in feasible
    ]
    ballot = {m: [] for m in MODELS}
    assert len(feasible) == 109 and len(set(codes)) == 11
    screen = any(float(q["peak"]) >= 1000 and float(q["rain_hi"]) > 0 for q in region)
    for m in MODELS:
        x = [float(q[m]) for q in region]
        v["weak"][m] = (
            max(x) < 0.5 and sum(x) >= 1 and sum(float(q["aux"]) for q in region) >= 1 and screen
        )
        v["risk"][m] = [[float(reviews[i, c, t][m]) for c in codes] for t in BATCH]
    for t in BATCH:
        raw = [forest[i, c, t] for c in codes]
        scores = [zscore([float(a["fit" + str(j)]) for a in raw], 0.07) for j in range(1, 5)]
        u = [
            tuple(
                sum(0.6 * b[k] + 0.4 * pair[k] + 0.30 * (1 - f) ** 2 * wind[k] for k in s)
                for b in scores
            )
            for s in feasible
        ]
        a = best(u)
        b = best([tuple(y + r for y in x) for x, r in zip(u, bonus)])
        sd = stdev(x - y for x, y in zip(u[a], u[b]))
        base = feasible[b if bonus[b] - bonus[a] > sd else a]
        for m in MODELS:
            picked = base
            fallback = ""
            if v["weak"][m]:
                p = [float(q[m]) for q in raw]
                order = rank(p)
                s = [next(k for k in order if k in g)]
                if order[0] not in s:
                    s.append(order[0])
                while len(s) < 3:

                    def weight(k):
                        return p[k] * min(distance(xy[k], xy[j]) for j in s)

                    s.append(max((k for k in C if k not in s), key=weight))
                fallback = show(v, s)
                if (
                    sum(v["hours"][k] for k in s) + 1e-7
                    >= sum(v["hours"][k] for k in base) - v["tol"]
                ):
                    picked = tuple(sorted(s))
            ballot[m].append(picked)
            v["ballots"].append(
                dict(
                    id=i,
                    model=m,
                    batch=t,
                    initial=show(v, feasible[a]),
                    augmented=show(v, feasible[b]),
                    bonus_change=round(bonus[b] - bonus[a], 10),
                    sd=round(sd, 10),
                    base=show(v, base),
                    weak=int(v["weak"][m]),
                    fallback=fallback,
                    reference=show(v, picked),
                )
            )
    for m in MODELS:
        freq = Counter(ballot[m])
        v["fixed"][m] = min(freq, key=lambda s: (-freq[s], s))
    v["mean"] = {m: [fmean(a) for a in zip(*x)] for m, x in v["risk"].items()}
    v["panel"] = [[fmean(x) for x in zip(*b)] for b in zip(*v["risk"].values())]
    return v


def prepare(inputs):
    d = grouped(inputs, "decision_inputs")
    reg = grouped(inputs, "reference_region")

    def batches(name):
        return {(r["id"], r["code"], r["batch"]): r for r in rows(inputs, name)}

    a, b = batches("reference_batches"), batches("review_batches")
    assert len(a) == len(b) == 2640
    return [
        init_storm(i, d[i], reg[i], a, b) for i in sorted(d, key=lambda j: (d[j][0]["cutoff"], j))
    ]


def diff(x, a, b):
    return sum(x[k] for k in a) - sum(x[k] for k in b)


def fmt(x):
    return "" if x is None else round(x, 10)


def reasons(*pairs):
    return "|".join(s for s, test in pairs if not test)


def cross(v, m, cap, enabled, logs, scope):
    """Order cross-group exchanges. Keep the menu for prior-year feedback."""
    g = v["g"]
    start = v["fixed"][m]
    mu, r = v["mean"][m], v["risk"][m]
    lead = rank(mu)[0]
    q = v["med"][1] if v["med"] else [0.0] * 11
    menu = []
    for x in start:
        for y in C:
            if y in start or (x in g) == (y in g):
                continue
            s = tuple(sorted(set(start) - {x} | {y}))
            up = y in g
            h = int(mu[y] >= 0.5) - int(mu[x] >= 0.5)
            o = int(mu[y] >= 0.5 and up) - int(mu[x] >= 0.5 and not up)
            H = min(p[y] - p[x] for p in r)
            O = min(p[y] * up - p[x] * (not up) for p in r)
            main, second = (O, H) if up else (H, O)
            loss = max(0.0, -second)
            dd = (mu[y] * q[y] - mu[x] * q[x]) / max(max(q), 1e-12)
            guard = reasons(
                ("leader", not v["weak"][m] or x != lead),
                ("burden", v["hours"][y] + v["tol"] + 1e-7 >= v["hours"][x]),
                ("places", len(g.intersection(s)) <= 2),
                ("gain", main > 1e-10),
                ("alerts", min(h, o) >= 0 and (o if up else h) > 0),
            )
            if not guard:
                menu.append(
                    (
                        (0 if up else 1, -round(main, 12), -round(dd, 12), -round(second, 12), s),
                        loss,
                        s,
                    )
                )
            logs.append(
                dict(
                    **scope,
                    proposal=show(v, s),
                    direction="add" if up else "release",
                    change_alerts=h,
                    change_priority_alerts=o,
                    min_dH=fmt(H),
                    min_dO=fmt(O),
                    scaled_record_change=fmt(dd),
                    cap=fmt(cap),
                    active=int(enabled),
                    failed="|".join(
                        z
                        for z in [
                            guard,
                            "inactive" if not enabled else "",
                            "loss" if loss > cap + 1e-10 else "",
                        ]
                        if z
                    ),
                )
            )
    menu.sort()
    return [s for key, pay, s in menu if enabled and pay <= cap + 1e-10], menu


def estimate(past):
    """A year may use only the previously eligible, active menus."""
    if not past:
        return 0.20

    def smooth(h):
        if not h:
            return 0.20
        feasible = []
        for j, c in enumerate(CAPS):
            annual = defaultdict(lambda: [0, 0])
            bad = 0
            for i, a in h.items():
                u, v = a[j]
                annual[i[-4:]][0] += u
                annual[i[-4:]][1] += v
                bad += int(min(u, v) < 0)
            x, o = map(sum, zip(*annual.values()))
            if min(map(min, annual.values())) >= 0 and x + o > 0:
                feasible.append((-x - o, -min(x, o), bad, c))
        raw = min(feasible)[3] if feasible else 0.0
        return (raw * len(h) + 1) / (len(h) + 5)

    caps = [smooth(past)] + [
        smooth({k: z for k, z in past.items() if k[-4:] != yr})
        for yr in sorted({k[-4:] for k in past})
    ]
    return max(caps) if max(caps) < 0.2 - 1e-10 else min(caps) if min(caps) > 0.2 + 1e-10 else 0.2


def feedback(v, m, menu, y):
    base = v["fixed"][m]
    out = []
    for cap in CAPS:
        s = next((s for key, pay, s in menu if pay <= cap + 1e-10), base)
        out.append((diff(y, s, base), diff(y, v["g"].intersection(s), v["g"].intersection(base))))
    return out


def second(v, m, base, logs, repairs, scope):
    """Evaluate the medical proposal, then priority expansion and the Paired12 check."""
    if v["med"] is None:
        return base, base, "no records", "no records", None, None, None
    g = v["g"]
    r, mu = v["risk"][m], v["mean"][m]
    votes = [[int(x >= 0.5) for x in p] for p in v["mean"].values()]
    alerts = [int(x >= 0.5) for x in mu]
    raw = v["med"]
    current = v["lag"] <= 12
    ref = v["fixed"][m]

    def weighted(batch):
        return [[x * y for x, y in zip(b, col)] for col in raw for b in batch]

    panel = weighted(v["panel"])
    focal = weighted(r)

    def totals(s, z):
        return [sum(p[k] for k in s) for p in z]

    def retained(x, y):
        return min(a / max(1.0, b) for a, b in zip(x, y))

    pbase, pref = totals(base, panel), totals(ref, panel)
    fbase = totals(base, focal)
    medical, priority = [], []

    def metrics(s, b):
        add = sorted(set(s) - set(b))
        sub = sorted(set(b) - set(s))
        ag, sg = g.intersection(add), g.intersection(sub)
        guard = reasons(
            ("burden", diff(v["hours"], add, sub) >= -v["tol"] - 1e-7),
            ("leader", not v["weak"][m] or rank(mu)[0] not in sub),
        )
        hv = [diff(a, add, sub) for a in votes]
        ov = [diff(a, ag, sg) for a in votes]
        support = sum(
            h >= 0 and o >= 0 and all(a[q] for q in add) for h, o, a in zip(hv, ov, votes)
        )
        peer = sum(h >= 0 and o > 0 for h, o in zip(hv, ov))
        H, O = diff(alerts, add, sub), diff(alerts, ag, sg)
        mh, mo = min(diff(a, add, sub) for a in r), min(diff(a, ag, sg) for a in r)
        dh = fmean(diff(a, add, sub) for a in v["mean"].values())
        do = fmean(diff(a, ag, sg) for a in v["mean"].values())
        generic = reasons(
            ("alerts", H >= 0 and O >= 0),
            ("loss", min(mh, mo) >= -0.20 - 1e-8),
            ("votes", support >= 6),
        )
        return add, sub, guard, generic, support, peer, H, O, mh, mo, dh, do

    for s in LISTS:
        n = len(set(s) - set(base))
        seats = len(g.intersection(s)) - len(g.intersection(base))
        if n not in (1, 2) or seats < 0 or (n == 2 and seats == 0):
            continue
        add, sub, guard, generic, support, peer, H, O, mh, mo, dh, do = metrics(s, base)
        share = retained(totals(s, panel), pbase)
        ratio = gain = doubled = None
        medfail = "requires one exchange"
        if n == 1:
            new, lost = totals(add, focal), totals(sub, focal)
            gain = fmean(a - b for a, b in zip(new, lost)) / max(1.0, fmean(fbase))
            ratio = retained(new, lost)
            doubled = int(all(x[add[0]] >= 2 * x[sub[0]] for x in raw))
            medfail = reasons(
                ("overall", dh >= -0.2 - 1e-8),
                ("raw", all(x[add[0]] >= x[sub[0]] for x in raw)),
                ("ratio", ratio >= 1.10),
                ("gain", all(a > b for a, b in zip(new, lost))),
            )
            medfail = "|".join(k for k in (guard, generic, medfail) if k)
            if not medfail:
                medical.append(((-O, -H, -round(gain, 8), -support, -round(mh, 8), s), s, doubled))
        pfail = reasons(
            ("places", seats > 0),
            ("votes", peer >= 6),
            ("overall", dh >= -0.20 - 1e-9),
            ("priority", do > 0),
            ("retention", share >= (0.90 if current else 0) - 1e-8),
        )
        pfail = "|".join(k for k in (guard, pfail) if k)
        if not pfail:
            priority.append(((-round(do, 8), -round(share, 8), n, s), s))
        logs.append(
            dict(
                **scope,
                proposal=show(v, s),
                swaps=n,
                extra_places=seats,
                alerts=H,
                priority_alerts=O,
                min_dH=fmt(mh),
                min_dO=fmt(mo),
                mean_dH=fmt(dh),
                mean_dO=fmt(do),
                medical_votes=support,
                priority_votes=peer,
                medical_ratio=fmt(ratio),
                relative_gain=fmt(gain),
                double_raw="" if doubled is None else doubled,
                retention=fmt(share),
                test_retention=int(current),
                medical_failed=medfail,
                priority_failed=pfail,
            )
        )
    # Only the highest-ranked medical proposal is tested for a doubling.
    top = min(medical) if medical else None
    if top and top[2]:
        s, way = top[1], "medical"
    elif priority:
        s, way = min(priority)[1], "priority"
    else:
        s, way = base, "unchanged"
    before = totals(s, panel)
    retention = retained(before, pref)
    check = "waived" if not current else "passed"
    paired = s
    if current and retention < 0.9 - 1e-9:
        eligible = []
        for t in LISTS:
            if len(set(t) - set(s)) != 1 or len(g.intersection(t)) != len(g.intersection(s)):
                continue
            add, sub, guard, generic, support, _, H, O, mh, mo, _, _ = metrics(t, s)
            ct = totals(t, panel)
            rb, rf = retained(ct, before), retained(ct, pref)
            dh = diff(mu, add, sub)
            fails = reasons(
                ("retention", min(rb, rf) >= 0.9 - 1e-9),
                ("burden", diff(v["hours"], add, sub) >= -v["tol"] - 1e-8),
                ("loss", min(mh, mo) >= -0.2 - 1e-9),
            )
            failed = "|".join(k for k in (guard, generic, fails) if k)
            if not failed:
                eligible.append((-round(min(rb, rf), 10), -round(dh, 10), t))
            repairs.append(
                dict(
                    **scope,
                    proposal=show(v, t),
                    votes=support,
                    ratio_proposed=fmt(rb),
                    ratio_reference=fmt(rf),
                    expected_gain=fmt(dh),
                    failed=failed,
                )
            )
        paired, check = (min(eligible)[-1], "repaired") if eligible else (ref, "reverted")
    return s, paired, way, check, retention, top[1] if top else None, top[2] if top else None


def generate(root):
    """Construct the ballots and reviews from forecast-time data and prior-year feedback."""
    inputs, results = root / "inputs", root / "results"
    storms = prepare(inputs)
    # The outcome history is accessible only through the earlier-year update below.
    prior = grouped(inputs, "feedback")
    selections, trace, first_log, second_log, repair_log, annual = [], [], [], [], [], []
    for sample in ("Annual", "Replay"):
        years = range(2020 if sample == "Annual" else 2024, 2026)
        events = [v for v in storms if int(v["id"][-4:]) in years]
        for m in MODELS:
            pending = {}
            for year in years:
                now = [v for v in events if int(v["id"][-4:]) == year]
                deadline = min(v["cutoff"] for v in now).replace(" ", "T") + "Z"
                history = {}
                active = False
                seen = []
                for i, (old, menu, was_active) in sorted(pending.items()):
                    assert int(i[-4:]) < year
                    x = sorted(prior[i], key=lambda q: q["code"])
                    assert [q["code"] for q in x] == old["codes"]
                    if sample == "Replay" and max(q["released"] for q in x) >= deadline:
                        continue
                    seen.append(i)
                    active |= {q["event"] for q in x if q["event"]} == {"0", "1"}
                    if was_active:
                        history[i] = feedback(old, m, menu, [int(q["event"] or 0) for q in x])
                cap = estimate(history)
                annual.append(
                    dict(
                        sample=sample,
                        year=year,
                        model=m,
                        eligible="|".join(seen),
                        active=int(active),
                        cap=fmt(cap),
                    )
                )
                for v in now:
                    i = v["id"]
                    scope = dict(sample=sample, id=i, model=m)
                    start = v["fixed"][m]
                    choices, menu = cross(v, m, cap, active, first_log, scope)
                    base = choices[0] if choices else start
                    s, b, way, check, ret, top, ok = second(
                        v, m, base, second_log, repair_log, scope
                    )
                    trace.append(
                        dict(
                            **scope,
                            storm=v["storm"],
                            weak=int(v["weak"][m]),
                            reference=show(v, start),
                            active=int(active),
                            cap=fmt(cap),
                            first=show(v, base),
                            medical_leader=show(v, top) if top else "",
                            doubled=ok if ok is not None else "",
                            route=way,
                            Priority12=show(v, s),
                            reference_retention=fmt(ret),
                            check=check,
                            Paired12=show(v, b),
                        )
                    )
                    for label, roster in zip(
                        ("Reference", "First review", "Priority12", "Paired12"), (start, base, s, b)
                    ):
                        selections.append(dict(**scope, rule=label, counties=show(v, roster)))
                    pending[i] = (v, menu, active)
    assert len(selections) == 936 and len(trace) == 234
    save(results, "reference_ballots", [r for v in storms for r in v["ballots"]])
    save(results, "year_settings", annual)
    save(results, "first_proposals", first_log)
    save(results, "second_proposals", second_log)
    if repair_log:
        save(results, "paired_proposals", repair_log)
    save(results, "selection_trace", trace)
    save(results, "selections", selections)
    print("Rebuilt", len(selections), "lists from reference scores and review probabilities.")
    return selections
