"""Multithreshold Outage Risk Ensemble with Sequential Count Reconciliation."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit, expit
from scipy.optimize import brentq, minimize
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

BASE = [
    "wind",
    "wind_sd",
    "wind_hi",
    "wind_dose",
    "wind15",
    "wind20",
    "wind_T",
    "wind_up",
    "regional",
    "wind_relative",
    "vmax_T",
    "distance_min",
    "distance_t",
    "hours_to_pass",
    "forward_speed",
    "side",
    "along",
    "envelope",
    "radius34",
    "duration34",
    "duration50",
    "duration64",
    "wsp34",
    "wsp50",
    "wsp64",
    "rain_hi",
    "rain_mean",
    "log_population",
    "log_wind",
    "load_wind",
    "log_distance",
    "pressure",
    "shore_log",
    "dispersion",
    "near_sea",
    "settled_density",
    "exp34",
    "exp50",
    "exp64",
    "dose34",
    "dose50",
    "dose64",
    "n34",
    "n50",
    "n64",
    "local_intensity",
    "tail_speed",
    "approach",
    "track_right",
    "exp_index",
    "pre_rain",
    "post_rain",
    "peak_rain",
    "total_rain",
    "early_wind",
    "wind_full",
    "rain_spread",
    "wet_load",
    "burst",
    "early_diff",
    "wind_wet",
    "wind_land",
    "wind_right",
    "log_speed",
    "pop_wind",
    "pop_wsp",
    "rain_pop",
    "wind_load",
    "wind_tilt",
    "track_margin",
    "aloft",
    "shear_proxy",
    "aloft_post",
    "aloft_rms",
    "aloft_spread",
    "aloft_jump",
    "aloft_dose",
    "aloft_rain",
    "aloft_exposure",
]
ALL = [
    "wind",
    "wind_sd",
    "wind_hi",
    "wind_dose",
    "wind15",
    "wind20",
    "wind_T",
    "wind_up",
    "regional",
    "wind_relative",
    "vmax_T",
    "distance_min",
    "distance_t",
    "hours_to_pass",
    "forward_speed",
    "side",
    "along",
    "envelope",
    "radius34",
    "duration34",
    "duration50",
    "duration64",
    "wsp34",
    "wsp50",
    "wsp64",
    "rain_hi",
    "rain_mean",
    "log_population",
    "log_wind",
    "load_wind",
    "log_distance",
    "pressure",
    "shore_log",
    "dispersion",
    "near_sea",
    "settled_density",
    "exp34",
    "exp50",
    "exp64",
    "dose34",
    "dose50",
    "dose64",
    "n34",
    "n50",
    "n64",
    "local_intensity",
    "tail_speed",
    "approach",
    "track_right",
    "exp_index",
    "pre_rain",
    "post_rain",
    "peak_rain",
    "total_rain",
    "early_wind",
    "wind_full",
    "rain_spread",
    "wet_load",
    "burst",
    "early_diff",
    "wind_wet",
    "wind_land",
    "wind_right",
    "log_speed",
    "pop_wind",
    "pop_wsp",
    "rain_pop",
    "wind_load",
    "wind_tilt",
    "track_margin",
    "aloft",
    "shear_proxy",
    "aloft_post",
    "aloft_rms",
    "aloft_spread",
    "aloft_jump",
    "aloft_dose",
    "aloft_rain",
    "aloft_exposure",
    "rev_dist",
    "rev_start",
    "rev_time",
    "rev_intensity",
    "rev_wind",
    "mem_rank",
    "mem_disp",
    "mem_top",
    "mem_flip",
    "mem_time",
]
MINI = [
    "log_population",
    "settled_density",
    "wind",
    "wind_up",
    "wsp34",
    "aloft",
    "aloft_rms",
    "aloft_post",
    "track_right",
    "post_rain",
    "peak_rain",
    "wet_load",
    "duration34",
    "shore_log",
    "local_intensity",
]


def engineering(df):
    x = df.copy()
    lp = x.log_population - 11
    w = x.wind
    a = x.aloft
    rain = x.post_rain
    reporting = {}
    burden = {
        "terrain": x.settled_density - lp,
        "load": lp + np.log1p(w) * 4,
        "gust": lp + np.log1p(a) * 6,
        "log_exposure": lp + np.log(x.wsp34 + 0.03),
        "aloft_peak": a + 2 * lp,
        "wind_count": w + lp,
        "burst_load": rain + lp,
        "gust_rain": a + 2 * rain,
        "combined": a + 1.5 * lp + rain,
        "shear": a - w,
        "tilt": a / (w + 2),
        "disp_load": lp - x.dispersion,
        "early_load": np.log1p(x.wind_T) + lp / 4,
        "track_load": x.track_right + lp / 4,
    }
    return x.assign(**reporting, **burden), list(reporting), list(burden)


def prep(train, test, cols):
    t = train[cols]
    v = test[cols]
    med = t.median().fillna(0.0)
    sc = StandardScaler()
    a = sc.fit_transform(t.fillna(med))
    b = sc.transform(v.fillna(med))
    return np.clip(a, -5, 5), np.clip(b, -5, 5)


def standard(tr, te, c):
    X, V = prep(tr, te, c)
    return np.clip(X, -3.5, 3.5), np.clip(V, -3.5, 3.5)


SEED = 261212

LEVELS = [100, 300, 1000, 3000, 10000]
SPEC = dict(l2=36.0, aux=0.4, shift=9.0, quota=0.0, count=0.35)
CONFIG = dict(n_estimators=176, max_features=0.27, min_samples_leaf=5, random_state=SEED, n_jobs=1)


def fit(X, V, y, g, sets, cfg, check=False):
    n, p = X.shape
    sizes = np.bincount(g)
    ng = len(sizes)
    aux = cfg["aux"]
    weight = np.array([aux, aux, 1.0, aux, aux]) / (1 + 4 * aux)
    lam = cfg["l2"]
    sigma = cfg["shift"]
    gamma = cfg["quota"]
    eta = cfg["count"]
    F, start, idx, target, omega = sets

    def obj(w):
        beta = w[:p]
        xi = w[p : p + 5]
        delta = w[p + 5 : p + 5 + ng]
        adj = w[p + 5 + ng :]
        z = X @ beta
        L = (z + (delta[g] if sigma else 0))[:, None] + xi
        loss = ((np.logaddexp(0.0, L) - y * L) @ weight).sum()
        err = (expit(L) - y) * weight
        row = err.sum(1)
        gb = X.T @ row
        gx = err.sum(0)
        if sigma:
            loss += sigma / 2 * (delta @ delta)
            gd = np.bincount(g, weights=row) + sigma * delta
        else:
            gd = np.zeros(ng)
        if eta:
            prob = expit(z + xi[2])
            dif = np.bincount(g, weights=prob - y[:, 2])
            loss += eta * (dif**2 / sizes).sum()
            t = 2 * eta * (dif / sizes)[g] * prob * (1 - prob)
            gb += X.T @ t
            gx[2] += t.sum()
        ga = np.zeros(p)
        if gamma:
            score = F @ (beta + adj)
            shift = score - np.maximum.reduceat(score, start)[idx]
            den = np.add.reduceat(np.exp(shift), start)
            lp = shift - np.log(den)[idx]
            loss -= gamma * ((omega * target) @ lp)
            ga = gamma * (F.T @ (omega * (np.exp(lp) - target)))
            gb += ga
        loss += lam / 2 * (beta @ beta + 1.75 * (adj @ adj)) + 0.002 * (xi @ xi)
        gradient = np.r_[gb + lam * beta, gx + 0.004 * xi, gd, ga + 1.75 * lam * adj]
        return loss, gradient

    w0 = np.r_[np.zeros(p), logit(np.clip(y.mean(0), 0.02, 0.98)), np.zeros(ng + p)]
    if check:
        rng = np.random.default_rng(3901)
        for trial in range(2):
            t = w0 + rng.standard_normal(len(w0)) * 0.05
            a = rng.standard_normal(len(t))
            eps = 1e-6
            num = (obj(t + a * eps)[0] - obj(t - a * eps)[0]) / (2 * eps)
            assert np.isclose(num, a @ obj(t)[1], rtol=1.0e-6, atol=1.0e-4)
    res = minimize(obj, w0, method="L-BFGS-B", jac=True, options=dict(ftol=5e-10, maxiter=350))
    assert res.success, res.message
    w = res.x
    if aux:
        assert (np.diff(w[p : p + 5]) < 0).all()
    theta = w[:p]
    adj = w[-p:]
    return expit(V @ theta + w[p + 2]), expit(V @ (theta + adj) + w[p + 2]), res.nit


def project(v, group, total):
    """KL projection toward the predicted reference total within each full forecast footprint."""
    q = np.empty_like(v)
    for f in np.unique(group):
        a = group == f
        target = total[a].sum()
        root = brentq(lambda b: expit(v[a] + b).sum() - target, -100, 100, xtol=1e-12)
        q[a] = expit(v[a] + root)
        assert abs(q[a].sum() - target) < 1e-8
    return q


def link(x):
    return logit(np.clip(x, 0.008, 0.992))


def tree(X, V, y, g, ordinal=True, center=True, weight=True, extra=False):
    """Split simultaneously on absolute and within-storm severity at several thresholds."""
    h = np.bincount(g)
    mean = np.stack([np.bincount(g, weights=k) / h for k in y.T], 1)
    diff = y - mean[g]
    scale = np.sqrt([0.25, 0.5, 1.0, 0.5, 0.25]) if ordinal else np.array([0, 0, 1.0, 0, 0])
    objectives = np.c_[y * scale, diff * scale * 0.9] if center else y * scale
    sw = 1.0 / np.sqrt(h[g]) if weight else np.ones(len(g))
    est = (ExtraTreesRegressor if extra else RandomForestRegressor)(**CONFIG).fit(
        X, objectives, sample_weight=sw
    )
    z = est.predict(V)
    return z[:, 2], z[:, 7] / 0.9 if center else z[:, 2]


def mix(a, f, r, group, alpha=0.5, b=0.25, contrast=0.2):
    # Pooled probability determines the count. Forecast-time assignment never uses the scored subset.
    total = (1 - alpha) * a + alpha * f
    z = (1 - alpha) * link(a) + alpha * link(f)
    score = (1 - b) * z + b * 5.0 * r
    out = project(score, group, total)
    priority = expit((1 - contrast) * link(out) + contrast * 5.0 * r)
    return out, priority


W = "wind_hi wind_dose wind_T wind_right wind_land wind_relative wind_full wind_sd wind_up aloft aloft_post aloft_jump aloft_rms aloft_dose aloft_rain aloft_spread shear_proxy pre_rain post_rain total_rain peak_rain wet_load wsp34 wsp50 wsp64 track_right local_intensity dose34 dose50 track_margin hours_to_pass approach forward_speed vmax_T rain_hi rain_mean shore_log near_sea dispersion customers_per_circuit strict_saidi strict_saifi circuit_coverage prior_fraction prior_continuity".split()
MONO = "wind_hi wind_dose wind_T wind_full wind_land aloft aloft_post aloft_rms aloft_dose aloft_rain pre_rain post_rain total_rain peak_rain wet_load wsp34 wsp50 wsp64 local_intensity dose34 dose50 track_margin rain_hi rain_mean".split()
LOCAL = "wind_hi wind_land aloft aloft_post aloft_rms aloft_dose aloft_rain shear_proxy pre_rain post_rain wet_load wsp34 wsp50 track_right local_intensity dose34 rain_mean shore_log dispersion prior_fraction".split()
BOOST = dict(
    objective="binary",
    learning_rate=0.055,
    n_estimators=110,
    max_depth=3,
    num_leaves=7,
    min_child_samples=42,
    min_child_weight=1.0,
    reg_lambda=4.0,
    max_bin=48,
    colsample_bytree=0.82,
    random_state=SEED,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
    n_jobs=1,
)
TASKS = dict(levels=[100, 300, 1000, 3000, 10000], weights=[0.25, 0.5, 1, 0.5, 0.25])

W = [k for k in W if k in BASE]


def risk(
    tr,
    te,
    cols=W
    + [
        "rev_dist",
        "rev_start",
        "rev_time",
        "rev_intensity",
        "rev_wind",
        "mem_rank",
        "mem_disp",
        "mem_top",
        "mem_flip",
        "mem_time",
    ],
    binary=False,
    shape=True,
    relative=True,
    pool=0.25,
    depth=3,
):
    levels = np.array([1000] if binary else TASKS["levels"])
    weights = np.array([1.0] if binary else TASKS["weights"])
    mat = tr[cols].to_numpy()
    xx = np.tile(mat, (len(levels), 1))
    lv = np.log(np.repeat(levels, len(tr)))
    lp = np.tile(tr.log_population.to_numpy(), len(levels))
    xx = np.c_[xx, lv, lp - lv if relative else lp]
    test = np.c_[
        te[cols].to_numpy(),
        np.full(len(te), np.log(1000)),
        te.log_population.to_numpy() - (np.log(1000) if relative else 0),
    ]
    y = (
        np.tile(tr.log_peak.to_numpy(), len(levels)) >= np.repeat(np.log1p(levels), len(tr))
    ).astype(int)
    n = tr.groupby("id").id.transform("size").to_numpy()
    storm = n.astype(float) ** (-pool)
    storm /= storm.mean()
    sw = np.concatenate([storm * r for r in weights])
    monotone = [int(k in MONO and shape) for k in cols] + [-1, 1]
    # Each observation has the same total weight across the auxiliary tasks.
    sw /= weights.sum()
    model = lgb.LGBMClassifier(
        **dict(
            BOOST, max_depth=depth, num_leaves=min(2**depth, 15), min_child_samples=9 * len(levels)
        ),
        monotone_constraints=monotone,
    )
    model.fit(xx, y, sample_weight=sw)
    result = model.booster_.predict(test, num_threads=1)
    if not binary:
        probe = []
        for l in np.log(levels):
            s = test.copy()
            s[:, -2] = l
            if relative:
                s[:, -1] = te.log_population.to_numpy() - l
            probe.append(model.booster_.predict(s, num_threads=1))
        assert np.max(np.diff(probe, axis=0)) < 1.0e-8
    return result


def transform(tr, te, small=False, cols=ALL):
    def getf(d):
        lp = d.log_population.values - 11
        a = d.aloft.values
        return np.c_[
            d[cols].to_numpy(),
            a + lp * 3,
            a + lp * 1.5,
            np.log1p(a) * 5 + lp,
            a + 2 * np.tanh(d.side / 100),
            a + d.post_rain,
            a + 0.5 * d.aloft_jump,
            d.wind + lp * 1.5,
            d.wind + 0.45 * lp,
            d.wind + 0.5 * d.aloft + 0.5 * d.post_rain,
            lp + np.log(d.wsp34 + 0.05),
            np.log1p(d.aloft_rain) + 0.33 * lp,
        ]

    return getf(tr), getf(te)


def aggr(tr, te, A, B, seed, importance=True, spatial=False):
    g = pd.factorize(tr.id)[0]
    n = np.bincount(g)
    y = tr.confirmed.to_numpy(int)
    freq = np.bincount(g, weights=y) / n
    weights = n[g].astype(float) ** (-0.25 if importance else 0.0)
    weights /= weights.mean()
    if importance:
        weights *= 1 + 0.35 * abs(y - freq[g])
    p = dict(
        objective="cross_entropy",
        verbosity=-1,
        learning_rate=0.045,
        max_depth=3,
        num_leaves=8,
        min_data_in_leaf=16,
        num_threads=1,
        max_bin=45,
        feature_fraction=0.76,
        deterministic=True,
        force_col_wise=True,
        lambda_l2=4.0,
        seed=seed,
    )
    d = lgb.Dataset(
        A, label=y, weight=weights, params={"max_bin": 45, "num_threads": 1, "verbosity": -1}
    )
    pred = lgb.train(p, d, num_boost_round=124).predict(B, num_threads=1)
    return expit(1.12 * logit(pred))


WIND = "wind wind_hi wind_T wind_up log_wind wind_relative pressure wind_tilt wind_right wind_land wsp34 wsp50 exp34 dose34 exp_index track_right duration34 hours_to_pass approach log_speed local_intensity track_margin aloft aloft_rms aloft_jump aloft_rain aloft_post aloft_spread shear_proxy rain_mean total_rain post_rain pre_rain peak_rain wet_load".split()
SIZE = "log_population settled_density shore_log near_sea dispersion prior_fraction prior_continuity customers_per_circuit optimized_fraction strict_saifi strict_saidi circuit_coverage".split()

SIZE = [k for k in SIZE if k in BASE]


def exact(
    tr,
    te,
    X,
    V,
    odds=0.0,
    robust=False,
    aux=0.0,
    sigma=3.0,
    reg=50.0,
    relative=0.0,
    context=0.0,
    balance=False,
):
    y = (tr.log_peak.to_numpy()[:, None] >= np.log1p([100, 300, 1000, 3000, 10000])).astype(float)
    w = np.array([0.3 * aux, 0.7 * aux, 1.0, 0.7 * aux, 0.3 * aux])
    w /= w.sum()
    g, ids = pd.factorize(tr.id)
    size = np.bincount(g)
    frac = np.bincount(g, weights=y[:, 2]) / size
    sw = size[g].astype(float) ** (-context)
    sw /= sw.mean()
    D = y[:, 2]
    if balance:
        rate = np.average(D, weights=sw)
        odds = odds * np.log((1 - rate) / rate)
    sw *= np.exp(odds * D)
    if robust:
        sw *= 1 + abs(D - frac[g])
    p = X.shape[1]
    if relative:
        mu = np.stack([np.bincount(g, weights=col) / size for col in X.T], 1)
        center = X - mu[g]
        contrast = D - frac[g]

    def fun(b):
        beta = b[:p]
        c = b[p : p + 5]
        u = b[p + 5 :]
        z = X @ beta + u[g]
        ell = z[:, None] + c
        err = (expit(ell) - y) * w * sw[:, None]
        r = err.sum(axis=1)
        val = sw @ ((np.logaddexp(0.0, ell) - y * ell) @ w) + 0.5 * (
            reg * (beta @ beta) + sigma * (u @ u)
        )
        grad = X.T @ r + reg * beta
        if relative:
            pred = center @ beta
            target = 0.5 + 0.5 * contrast
            val += relative * np.sum(np.logaddexp(0, pred) - target * pred)
            grad += relative * center.T @ (expit(pred) - target)
        return val, np.r_[grad, err.sum(0), np.bincount(g, weights=r) + sigma * u]

    opt = minimize(
        fun,
        np.zeros(p + 5 + len(ids)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 240, "ftol": 1.0e-9},
    )
    assert opt.success
    b = opt.x
    return V @ b[:p] + b[p + 2]


def proxy(tr, te, cols=ALL):
    # Two regularized channels that match the previous score and one fast shallow tree.
    # The proxy avoids using other outer folds' scores for calibration.
    u, r, b = engineering(tr)
    v, _, _ = engineering(te)
    x, a = standard(u, v, MINI + b)
    c = exact(tr, te, x, a, robust=True)
    x, a = standard(u, v, WIND + SIZE + b)
    d = exact(tr, te, x, a, context=0.5)
    x, a = transform(u, v, cols=cols)
    e = aggr(tr, te, x, a, 19031)
    return np.c_[c, d, logit(e)]


def normalize(a, b):
    a = a.astype(float)
    b = b.astype(float)
    c = a.median().fillna(0.0)
    x = a.fillna(c).values
    y = b.fillna(c).values
    mean = x.mean(0)
    s = np.maximum(1.0e-5, x.std(0))
    return np.clip((x - mean) / s, -3, 3), np.clip((y - mean) / s, -3, 3)


def fit_regular(X, V, y, s, w, g=None, penalty=25.0, tau=3.0):
    if g is None:
        g = np.zeros(len(X), int)
        tau = 2.0
    n = int(g.max()) + 1
    p = X.shape[1]

    def obj(b):
        a = b[:p]
        u = b[p:]
        z = s + X @ a + u[g]
        diff = (expit(z) - y) * w
        loss = w @ (np.logaddexp(0, z) - z * y) + 0.5 * (penalty * (a @ a) + tau * (u @ u))
        return (
            loss,
            np.r_[X.T @ diff + penalty * a, np.bincount(g, weights=diff, minlength=n) + tau * u],
        )

    opt = minimize(
        obj, np.zeros(p + n), jac=True, method="L-BFGS-B", options={"ftol": 1.0e-9, "maxiter": 250}
    )
    assert opt.success
    a = opt.x[:p]
    return V @ a + (opt.x[-1] if n == 1 else 0)


SUPPORT = ["pop_wsp", "shear_proxy", "early_diff", "peak_rain"]
SIGNS = np.array([1.0, 1.0, -1.0, -1.0])


def neighborhoods(V, g, s, width, kind):
    out = np.zeros(len(s))
    eff = np.zeros(len(s))
    for j in np.unique(g):
        r = g == j
        q = s[r]
        z = V[r]
        w = np.exp(-0.5 * ((q[:, None] - q[None, :]) / width) ** 2)
        if kind != "self":
            np.fill_diagonal(w, 0.0)
        w = w / np.maximum(w.sum(1, keepdims=True), 1.0e-10)
        mass = 1.0 / np.maximum(np.sum(w * w, axis=1), 1.0e-10)
        if kind == "joint":
            z = (z @ SIGNS / 4)[:, None]
        avg = w @ z
        sd = np.sqrt(np.maximum(0.25 if kind != "joint" else 0.0625, w @ (z * z) - avg * avg))
        dist = np.clip((z - avg) / sd, -3, 3)
        if kind == "joint":
            value = dist[:, 0] / 2
        else:
            value = dist @ SIGNS / 4
        if kind in ["density", "joint"]:
            value = value * mass / (mass + 3.0)
        out[r] = value
        eff[r] = mass
    return out, eff


def offsets(tr, te, ctx, reference=False):
    """The reference uses storm groups. Review offsets use forward inner splits."""
    cols = BASE if reference else ALL
    c, d, _ = proxy(tr, te, cols).T
    folded = np.zeros((len(tr), 3))
    available = np.zeros(len(tr), bool)
    if reference:
        from sklearn.model_selection import GroupKFold

        folds = GroupKFold(min(5, tr.id.nunique())).split(tr, groups=tr.id)
    else:
        folds = (
            (np.flatnonzero(tr.year < year), np.flatnonzero(tr.year == year))
            for year in sorted(tr.year.unique())[1:]
        )
    for i, j in folds:
        assert reference or tr.year.iloc[i].max() < tr.year.iloc[j].min()
        available[j] = True
        assert set(tr.id.iloc[i]).isdisjoint(tr.id.iloc[j])
        folded[j] = proxy(tr.iloc[i], tr.iloc[j][cols], cols)
    s = (folded[:, 0] + folded[:, 1] + 2 * folded[:, 2]) / 4 + 0.1
    F = "early_wind exp34 wind_tilt duration34 wind_hi aloft_jump aloft_rms track_margin pre_rain post_rain".split()
    group, ids = pd.factorize(tr.id)
    gt, ts = pd.factorize(te.id)

    def summary(a):
        v = a.groupby("id")[cols].mean()
        for key in ["total_rain", "exp34", "wind_up", "log_population"]:
            v[key + "_sd"] = a.groupby("id")[key].std()
        return v

    # The footprint descriptors use every forecast row of each training storm.
    v = summary(ctx[ctx.id.isin(ids)]).loc[ids]
    z = summary(te).loc[ts]
    a, b = normalize(v[F], z[F])
    if reference:
        eta = fit_regular(
            a[group], b[gt], tr.confirmed.to_numpy(float), s, np.ones(len(s)), group, 10.0
        )
    else:
        eta = (
            fit_regular(
                a[group][available],
                b[gt],
                tr.confirmed.to_numpy(float)[available],
                s[available],
                np.ones(available.sum()),
                pd.factorize(group[available])[0],
                10.0,
            )
            if available.any()
            else np.zeros(len(gt))
        )

    def storm(k):
        return normalize(v[k], z[k])[1][gt]

    def county(k):
        return normalize(tr[k], te[k])[1]

    # Omitted reporting channels contribute zero to the fixed linear contrasts.
    tilt = (
        storm(["wind_tilt", "early_wind", "duration34", "exp34"]) @ np.array([1, -1, -1, -1]) / 6.0
    )
    side, gap = county(["wind_right", "early_diff"]).T
    shift = 0.20 * np.maximum(side - gap, 0.0) * 2 * expit(4 * eta)
    delta = (
        storm(["log_population_sd", "wind_up_sd", "exp34_sd", "early_diff", "total_rain_sd"])
        @ np.array([1, 1, -1, -1, -1])
        / 6.0
    )
    density = county(SUPPORT)
    loc = density @ SIGNS / 4.0
    small = neighborhoods(density, gt, 0.5 * (c + d) + 0.1, 0.6, "density")[0]
    return (
        0.25 * (c + d) + 0.1,
        tilt,
        shift,
        0.20 * delta + 0.50 * loc + 0.50 * np.minimum(0.0, small) + 0.05,
    )


def forecast_batches(train, test, earlier, batches, reference=False):
    """Yield MORE-SCR probabilities in the input row order for each seed batch.

    The labeled training rows and the historical context precede the target
    year. The test panel contains predictors alone. Each batch maps a label
    to the seeds for the constituent fits. The third output preserves the
    forest estimates used to construct the reference ballots.

    The historical refit runs independent histories in separate processes.
    A single process evaluates seeds in sequence.
    """
    cols = BASE if reference else ALL
    X, Z = prep(train, test, cols)
    g, gt = pd.factorize(train.id)[0], pd.factorize(test.id)[0]
    thresholds = (train.log_peak.to_numpy()[:, None] >= np.log1p(LEVELS)).astype(float)
    H, J = transform(train, test, cols=cols)
    ordinal = fit(X, Z, thresholds, g, (None,) * 5, SPEC)[0]
    local, tilt, shift, adjustment = offsets(train, test, earlier, reference)
    for tag, seeds in batches.items():
        estimates, forests = [], []
        for seed in seeds:
            CONFIG["random_state"] = BOOST["random_state"] = seed
            f, r = tree(X, Z, thresholds, g)
            forests.append(f)
            v, _ = mix(ordinal, f, r, gt)
            d = risk(train, test, cols=W + cols[len(BASE) :])
            reconciled = project(0.5 * (link(v) + link(d)), gt, (v + d) / 2)
            estimates.append((reconciled + aggr(train, test, H, J, seed)) / 2)
        base = 0.5 * logit(np.clip(np.mean(estimates, axis=0), 1e-9, 1 - 1e-9)) + local
        forecast = expit(
            base + np.clip(tilt, -0.85 * abs(base), 0.85 * abs(base)) + shift + adjustment
        )
        yield tag, forecast, forests
