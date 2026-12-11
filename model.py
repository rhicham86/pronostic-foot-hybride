"""Hybride Dixon-Coles + CatBoost + Platt : Over 2,5 et BTTS (18 variables)."""
import io, json, urllib.request
from collections import defaultdict, deque
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from catboost import CatBoostClassifier, CatBoostRegressor

BASE = "https://www.football-data.co.uk/"
LIGUES = "E0 E1 E2 E3 EC SC0 SC1 SC2 SC3 D1 D2 I1 I2 SP1 SP2 F1 F2 N1 B1 P1 T1 G1".split()
SAISONS = ["1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
COLS = ["Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST", "HS", "AS", "HC", "AC", "Avg>2.5", "Avg<2.5"]

def lire(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    brut = urllib.request.urlopen(req, timeout=60).read()
    return pd.read_csv(io.BytesIO(brut), encoding="latin-1", on_bad_lines="skip") \
             .rename(columns={"ï»¿Div": "Div", "BbAv>2.5": "Avg>2.5", "BbAv<2.5": "Avg<2.5"})

def charger():
    parts = []
    for s in SAISONS:
        for l in LIGUES:
            try:
                d = lire(f"{BASE}mmz4281/{s}/{l}.csv").reindex(columns=COLS)
            except Exception as err:
                print("ignoré", s, l, err); continue
            d["saison"] = s
            parts.append(d.dropna(subset=["HomeTeam", "FTHG"]))
    futurs = lire(BASE + "fixtures.csv").reindex(columns=COLS)
    futurs = futurs[futurs.Div.isin(LIGUES)].copy()
    futurs[["FTHG", "FTAG", "HST", "AST"]] = np.nan
    futurs["saison"] = SAISONS[-1]
    df = pd.concat(parts + [futurs], ignore_index=True)
    df["Date"] = pd.to_datetime(df.Date, dayfirst=True, format="mixed")
    df = df.drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"], keep="first")
    # nettoyage : les fichiers source contiennent parfois des valeurs impossibles
    for c in COLS[COLS.index("FTHG"):]:
        v = pd.to_numeric(df[c], errors="coerce")
        df[c] = v.where(v > 1) if c.startswith("Avg") else v.where(v >= 0)
    df = df[~(df.FTHG.notna() & df.FTAG.isna())]
    return df.sort_values("Date").reset_index(drop=True)

def ajuster_dc(h, date):
    """Poisson pondéré dans le temps, puis correction rho de Dixon-Coles."""
    equipes = sorted(set(h.HomeTeam) | set(h.AwayTeam))
    ix = {e: i for i, e in enumerate(equipes)}
    n = len(equipes)
    i, j = h.HomeTeam.map(ix).values, h.AwayTeam.map(ix).values
    x, y = h.FTHG.values, h.FTAG.values
    w = np.exp(-0.0019 * (date - h.Date).dt.days.values)
    def f(p):
        a, d, c, dom = p[:n], p[n:2*n], p[-2], p[-1]
        l = np.exp(c + dom + a[i] - d[j]); m = np.exp(c + a[j] - d[i])
        perte = np.sum(w * (l - x*np.log(l) + m - y*np.log(m))) + 0.5*np.sum(p[:2*n]**2)
        gl, gm = w*(l - x), w*(m - y)
        g = np.zeros_like(p)
        g[:n] = np.bincount(i, gl, n) + np.bincount(j, gm, n)
        g[n:2*n] = -np.bincount(j, gl, n) - np.bincount(i, gm, n)
        g[:2*n] += p[:2*n]
        g[-2], g[-1] = gl.sum() + gm.sum(), gl.sum()
        return perte, g
    p = minimize(f, np.zeros(2*n + 2), jac=True, method="L-BFGS-B").x
    l = np.exp(p[-2] + p[-1] + p[i] - p[n + j]); m = np.exp(p[-2] + p[j] - p[n + i])
    def nll_rho(r):
        t = np.ones_like(l)
        for masque, val in [((x == 0) & (y == 0), 1 - l*m*r), ((x == 0) & (y == 1), 1 + l*r),
                            ((x == 1) & (y == 0), 1 + m*r), ((x == 1) & (y == 1), np.full_like(l, 1 - r))]:
            t[masque] = val[masque]
        return -np.sum(w * np.log(np.clip(t, 1e-9, None)))
    rho = minimize_scalar(nll_rho, bounds=(-0.2, 0.2), method="bounded").x
    return p, ix, n, rho

def proba_dc(modele, dom, ext):
    p, ix, n, rho = modele
    a = lambda e: p[ix[e]] if e in ix else 0.0
    d = lambda e: p[n + ix[e]] if e in ix else 0.0
    l = np.exp(p[-2] + p[-1] + a(dom) - d(ext)); m = np.exp(p[-2] + a(ext) - d(dom))
    k = np.arange(11)
    fact = np.cumprod(np.r_[1, k[1:]])
    M = np.outer(np.exp(-l) * l**k / fact, np.exp(-m) * m**k / fact)
    M[0, 0] *= 1 - l*m*rho; M[0, 1] *= 1 + l*rho; M[1, 0] *= 1 + m*rho; M[1, 1] *= 1 - rho
    M /= M.sum()
    over = M[np.add.outer(k, k) > 2].sum()
    return l, m, over, M[1:, 1:].sum()

def variables(df):
    rh, ra = defaultdict(float), defaultdict(float)
    hist = defaultdict(lambda: deque(maxlen=10))
    dernier, dc, lignes = {}, {}, {}
    ghat = lambda r: np.sign(r) * (10 ** (abs(r) / 3) - 1)
    def forme(e):
        if not hist[e]:
            return [np.nan] * 8
        v = np.array(hist[e], float)
        w = 0.85 ** np.arange(len(v) - 1, -1, -1)
        return [np.sum(w[~np.isnan(c)] * c[~np.isnan(c)]) / w[~np.isnan(c)].sum()
                if (~np.isnan(c)).any() else np.nan for c in v.T]
    divs = {}
    for r in df.itertuples():
        divs[(r.saison, r.HomeTeam)] = r.Div
    def chgt(e, sais, L):
        avant = divs.get((SAISONS[max(SAISONS.index(sais) - 1, 0)], e), L)
        return RANG.get(avant, 1) - RANG.get(L, 1)
    for date, jour in df.groupby("Date"):
        for idx, r in jour.iterrows():          # 1) variables AVANT le match
            L, h, a = r.Div, r.HomeTeam, r.AwayTeam
            if L not in dc or (date - dc[L][0]).days >= 30:
                passe = df[(df.Div == L) & (df.Date < date) & df.FTHG.notna()
                           & (df.Date >= date - pd.Timedelta(days=730))]
                if len(passe) >= 150:
                    dc[L] = (date, ajuster_dc(passe, date))
            if L not in dc:
                continue
            repos = [min((date - dernier[e]).days, 30) if e in dernier else np.nan for e in (h, a)]
            lignes[idx] = [*proba_dc(dc[L][1], h, a), rh[h], ra[a], *forme(h)[:4], *forme(a)[:4],
                           *repos, LIGUES.index(L), ghat(rh[h]) - ghat(ra[a]),
                           *forme(h)[4:], *forme(a)[4:], chgt(h, r.saison, L), chgt(a, r.saison, L)]
        for _, r in jour.dropna(subset=["FTHG"]).iterrows():   # 2) mise à jour APRÈS
            h, a = r.HomeTeam, r.AwayTeam
            e = (r.FTHG - r.FTAG) - (ghat(rh[h]) - ghat(ra[a]))
            delta = np.sign(e) * 3 * np.log10(1 + abs(e)) * 0.035
            rh[h] += delta; ra[h] += 0.7 * delta
            ra[a] -= delta; rh[a] -= 0.7 * delta
            hist[h].append([r.FTHG, r.FTAG, r.HST, r.AST, r.HS, r["AS"], r.HC, r.AC])
            hist[a].append([r.FTAG, r.FTHG, r.AST, r.HST, r["AS"], r.HS, r.AC, r.HC])
            dernier[h] = dernier[a] = date
    noms = ["lambda", "mu", "p_over", "p_btts", "pi_dom", "pi_ext",
            *[f"{c}_{v}" for c in ("dom", "ext") for v in ("bp", "bc", "tc_pour", "tc_contre")],
            "repos_dom", "repos_ext", "ligue", "diff_pi",
            *[f"{c}_{v}" for c in ("dom", "ext") for v in ("tirs", "tirs_c", "corn", "corn_c")], "chgt_dom", "chgt_ext"]
    return pd.DataFrame.from_dict(lignes, orient="index", columns=noms)

def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)

def entrainer(Xa, ya, Xc, yc, Xt):
    cb = CatBoostClassifier(iterations=400, depth=4, learning_rate=0.02, l2_leaf_reg=8,
                            loss_function="Logloss", random_seed=42, verbose=False)
    cb.fit(Xa, ya)
    platt = LogisticRegression().fit(logit(cb.predict_proba(Xc)[:, 1]), yc)
    return platt.predict_proba(logit(cb.predict_proba(Xt)[:, 1]))[:, 1]

RANG = {"E1": 2, "E2": 3, "E3": 4, "EC": 5, "SC1": 2, "SC2": 3, "SC3": 4, "D2": 2, "I2": 2, "SP2": 2, "F2": 2}
cle = lambda r: f"{r.Div}|{r.HomeTeam}|{r.AwayTeam}|{r.Date.date()}"

def heure_utc(r):
    try:   # heures de football-data : heure britannique
        return pd.Timestamp(f"{r.Date.date()} {r.Time}").tz_localize("Europe/London").tz_convert("UTC").isoformat()
    except (ValueError, TypeError):
        return None

def main():
    df = charger()
    X = variables(df)
    d = df.loc[X.index].assign(cote_o=lambda t: t["Avg>2.5"], cote_u=lambda t: t["Avg<2.5"])
    joue = d.FTHG.notna() & (d.saison != SAISONS[0])
    cibles = {"over": (d.FTHG + d.FTAG > 2.5).astype(int), "btts": ((d.FTHG > 0) & (d.FTAG > 0)).astype(int)}
    aujourd = pd.Timestamp.today().normalize()
    futur = d.FTHG.isna() & (d.Date >= aujourd)
    ou, un = 1 / d["Avg>2.5"], 1 / d["Avg<2.5"]
    marche = ou / (ou + un)
    jeux = {"base": list(X.columns[:18]), "etendu": list(X.columns)}
    bilan, probas, faibles = {}, {}, set()
    num = d.saison.map(SAISONS.index)
    mix = np.full(int(futur.sum()), np.nan)
    def catboost(cols, idx_app, y, idx_test):
        cb = CatBoostClassifier(iterations=400, depth=4, learning_rate=0.02, l2_leaf_reg=8,
                                loss_function="Logloss", random_seed=42, verbose=False)
        cb.fit(X.loc[idx_app, cols], y[idx_app])
        return pd.Series(cb.predict_proba(X.loc[idx_test, cols])[:, 1], index=idx_test)
    for nom, y in cibles.items():
        dc = X["p_" + nom]
        def fusion(brut, app, cat_test, idx_test, avec_cotes=False, extra=None):
            def z(c, idx):
                cols = [logit(c[idx]), logit(dc[idx])] + ([logit(marche[idx])] if avec_cotes else []) + ([logit(extra[idx])] if extra is not None else [])
                return np.hstack(cols)
            reg = LogisticRegression().fit(z(brut, app), y[app])
            return pd.Series(reg.predict_proba(z(cat_test, idx_test))[:, 1], index=idx_test)
        # 1) prédictions CatBoost hors échantillon, saison par saison, sur tout le passé
        oof = {}
        for jeu, cols in jeux.items():
            P = []
            for k in range(2, len(SAISONS)):
                a, t = d.index[joue & (num < k)], d.index[joue & (num == k)]
                if len(t):
                    P.append(catboost(cols, a, y, t))
            oof[jeu] = pd.concat(P)
        meilleur = lambda idx: min(oof, key=lambda j: log_loss(y[idx], oof[j][idx]))
        # 2) buts attendus : CatBoost avec perte de Poisson (λ domicile, μ extérieur)
        def poisson(idx_app, idx_test):
            lam = []
            for buts in (d.FTHG, d.FTAG):
                cb = CatBoostRegressor(iterations=500, depth=4, learning_rate=0.02, l2_leaf_reg=8,
                                       loss_function="Poisson", random_seed=42, verbose=False)
                cb.fit(X.loc[idx_app, jeux["etendu"]], buts[idx_app])
                lam.append(cb.predict(X.loc[idx_test, jeux["etendu"]], prediction_type="Exponent"))
            l, m = lam
            p = 1 - np.exp(-(l+m)) * (1 + l + m + (l+m)**2/2) if nom == "over" else (1 - np.exp(-l)) * (1 - np.exp(-m))
            return pd.Series(p, index=idx_test)
        pois = pd.concat([poisson(d.index[joue & (num < k)], d.index[joue & (num == k)])
                          for k in range(2, len(SAISONS)) if (joue & (num == k)).any()])
        # 3) évaluation : fusion avec et sans Poisson, choix appris sur le passé seulement
        var = {False: {}, True: {}}
        for k in range(3, len(SAISONS)):
            t, passe = d.index[joue & (num == k)], d.index[joue & (num >= 2) & (num < k)]
            if len(t):
                j = meilleur(passe)
                for ap in var:
                    var[ap][k] = fusion(oof[j], passe, oof[j], t, extra=pois if ap else None)
        def avec_poisson(avant):
            perte = {}
            for ap in var:
                p = pd.concat([v for k, v in var[ap].items() if k < avant])
                perte[ap] = log_loss(y[p.index], p)
            return perte[True] < perte[False]
        F, M = [], []
        for k in sorted(var[False]):
            if k < 4:
                continue
            t, passe = var[False][k].index, d.index[joue & (num >= 2) & (num < k)]
            ap = avec_poisson(k)
            F.append(var[ap][k])
            if nom == "over":
                pm, tm = passe[marche[passe].notna()], t[marche[t].notna()]
                if len(pm) and len(tm):
                    j = meilleur(passe)
                    M.append(fusion(oof[j], pm, oof[j], tm, True, pois if ap else None))
        p = pd.concat(F); v = y[p.index]
        tous = oof["base"].index
        choix, ap = meilleur(tous), avec_poisson(len(SAISONS))
        b = {"variables": choix, "poisson_retenu": bool(ap),
             "brier": brier_score_loss(v, p), "logloss": log_loss(v, p),
             "brier_dc": brier_score_loss(v, dc[p.index]), "logloss_dc": log_loss(v, dc[p.index])}
        for cle_b, a in (("logloss_sans_poisson", False), ("logloss_avec_poisson", True)):
            q = pd.concat([s for k, s in var[a].items() if k >= 4])
            b[cle_b] = log_loss(y[q.index], q)
        s = p[d.saison[p.index] == "2526"]
        b["logloss_2526"] = log_loss(y[s.index], s)
        if M:
            q = pd.concat(M); i = q.index
            b["marche"] = {"n": len(i), "brier_marche": brier_score_loss(y[i], marche[i]),
                           "brier_modele": brier_score_loss(y[i], p[i]), "brier_mix": brier_score_loss(y[i], q),
                           "logloss_marche": log_loss(y[i], marche[i]), "logloss_mix": log_loss(y[i], q)}
        for L, g in p.groupby(d.Div[p.index]):
            if brier_score_loss(y[g.index], g) >= y[g.index].mean() * (1 - y[g.index].mean()):
                faibles.add((L, nom))
        bilan[nom] = b
        # 4) modèle final : réentraîné sur tout l'historique
        if futur.sum():
            f = d.index[futur]
            cat = catboost(jeux[choix], d.index[joue], y, f)
            extra = pd.concat([pois, poisson(d.index[joue], f)]) if ap else None
            probas[nom] = fusion(oof[choix], tous, cat, f, extra=extra).values
            if nom == "over":
                avec = marche[f].notna().values
                pm = tous[marche[tous].notna()]
                if avec.any() and len(pm):
                    mix[avec] = fusion(oof[choix], pm, cat, f[avec], True, extra).values

    saison = df[df.FTHG.notna() & (df.saison == SAISONS[-1])]
    nb = pd.concat([saison.HomeTeam, saison.AwayTeam]).value_counts()
    try:
        hist = json.load(open("history.json", encoding="utf-8"))
    except FileNotFoundError:
        hist = {}
    matchs = []
    for n, r in enumerate(d[futur].itertuples()):
        i, x = r.Index, X.loc[r.Index]
        m = {"ligue": r.Div, "date": str(r.Date.date()), "heure": heure_utc(r), "dom": r.HomeTeam, "ext": r.AwayTeam,
             "over": float(probas["over"][n]), "btts": float(probas["btts"][n]),
             "marche": None if np.isnan(marche[i]) else float(marche[i]),
             "cote_o": None if pd.isna(r._asdict().get("cote_o", np.nan)) else float(r.cote_o),
             "cote_u": None if pd.isna(r._asdict().get("cote_u", np.nan)) else float(r.cote_u),
             "mix": None if np.isnan(mix[n]) else float(mix[n]),
             "lh": round(float(x["lambda"]), 2), "la": round(float(x["mu"]), 2),
             "peu": bool(min(nb.get(r.HomeTeam, 0), nb.get(r.AwayTeam, 0)) < 8),
             "faible": [k for k in cibles if (r.Div, k) in faibles]}
        matchs.append(m)
        if r.Date > aujourd or cle(r) not in hist:
            hist[cle(r)] = {k: m[k] for k in ("ligue", "date", "dom", "ext", "over", "btts")}
    joues = {}
    for r in saison.itertuples():
        joues[(r.Div, r.HomeTeam, r.AwayTeam)] = r
    suivi = {}
    for h in hist.values():
        r = joues.get((h["ligue"], h["dom"], h["ext"]))
        if r is None or abs((r.Date - pd.Timestamp(h["date"])).days) > 3:
            continue
        for k, vrai in (("over", r.FTHG + r.FTAG > 2.5), ("btts", r.FTHG > 0 and r.FTAG > 0)):
            s = suivi.setdefault(f"{h['ligue']}|{k}", [0, 0])
            s[0] += 1; s[1] += int((h[k] >= 0.5) == vrai)

    resultats = []
    for r in saison[saison.Date >= aujourd - pd.Timedelta(days=14)].itertuples():
        prevu = next((h for h in hist.values() if (h["ligue"], h["dom"], h["ext"]) == (r.Div, r.HomeTeam, r.AwayTeam)
                      and abs((r.Date - pd.Timestamp(h["date"])).days) <= 3), None)
        resultats.append({"ligue": r.Div, "date": str(r.Date.date()), "dom": r.HomeTeam, "ext": r.AwayTeam,
                          "bd": int(r.FTHG), "be": int(r.FTAG),
                          "over": prevu and prevu["over"], "btts": prevu and prevu["btts"]})

    equipes = []
    pi = dict(zip(d.HomeTeam, X.pi_dom))
    for L, g in saison.groupby("Div"):
        for e in sorted(set(g.HomeTeam) | set(g.AwayTeam)):
            t = g[(g.HomeTeam == e) | (g.AwayTeam == e)]
            equipes.append({"ligue": L, "nom": e, "joues": len(t), "force": round(float(pi.get(e, 0)), 2),
                            "over": float((t.FTHG + t.FTAG > 2.5).mean()),
                            "btts": float(((t.FTHG > 0) & (t.FTAG > 0)).mean())})
    sortie = {"maj": str(aujourd.date()), "bilan": bilan, "matchs": matchs, "equipes": equipes, "suivi": suivi, "resultats": resultats}
    json.dump(sortie, open("www/predictions.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(hist, open("history.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(bilan, indent=2), len(matchs), "matchs")

if __name__ == "__main__":
    main()
