"""
SETMANA 2 · Comparació de models amb validació creuada agrupada per host.
El mateix codi funciona amb els dos snapshots (cada execució en fa servir UN, no els barreja).

Ús (des de l'arrel del repo):
    python src/run_w2.py                                            # 2026, mercat segons la cotització (W1)
    python src/run_w2.py --criteri minimum_nights                   # 2026 amb el criteri comú als dos anys
    python src/run_w2.py --snapshot 2025                            # 2025 (només pot fer servir minimum_nights)

Què fa, en ordre:
    1. Carrega els dos snapshots i guarda la taula que compara els dos criteris de mercat al 2026.
    2. Es queda amb el mercat turístic del snapshot triat.
    3. Avalua 5 models amb GroupKFold(5) per host_id (cap host a train i a validació alhora).
    4. Repeteix el Ridge i el millor model filtrant outliers (p99 calculat NOMÉS amb el train de cada fold).
    5. Desa taules a results/ i gràfics a figures/.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_utils import carregar_snapshot, filtrar_mercat_turistic, taula_criteris_mercat

SEED = 42
N_FOLDS = 5
RES, FIG = Path("results"), Path("figures")
TAG = ""   # sufix dels fitxers de sortida, p. ex. "_2026_cotitzacio" (es fixa a main())

ESTRUCTURALS = ["accommodates", "bedrooms", "beds", "n_banys", "bany_compartit", "n_amenities", "log_host_listings"]
COORDS = ["x_km", "y_km", "dist_centre_km"]


# ----------------------------------------------------------------------------
# Models. Tots reben X (DataFrame) i aprenen log(preu).
# Les transformacions (imputar, escalar, one-hot) van DINS del Pipeline:
# així es calculen només amb el train de cada fold i no hi ha fuga.
# ----------------------------------------------------------------------------
def _numeriques(escalar):
    passos = [("imputar", SimpleImputer(strategy="median"))]
    if escalar:
        passos.append(("escalar", StandardScaler()))
    return Pipeline(passos)


def _onehot(dens=False):
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=not dens)


def crear_models():
    return {
        # W1: lineal amb barri com a categoria (variables escalades perquè la penalització del Ridge sigui justa)
        "ridge_barri": Pipeline([
            ("prep", ColumnTransformer([("num", _numeriques(True), ESTRUCTURALS),
                                        ("cat", _onehot(), ["room_type", "neighbourhood_cleansed"])])),
            ("model", Ridge(alpha=1.0))]),
        # Només ubicació: el preu d'un pis = mitjana del preu dels 20 pisos més propers (en km reals, sense escalar)
        "knn_geo": Pipeline([
            ("prep", ColumnTransformer([("coords", "passthrough", ["x_km", "y_km"])])),
            ("model", KNeighborsRegressor(n_neighbors=20, weights="distance"))]),
        # No lineal: pot aprendre interaccions (p. ex. capacitat x zona) sense que les hi donem
        "random_forest": Pipeline([
            ("prep", ColumnTransformer([("num", _numeriques(False), ESTRUCTURALS + COORDS),
                                        ("cat", _onehot(dens=True), ["room_type"])])),
            ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED))]),
        # Boosting: arbres seqüencials, cada un corregeix l'error dels anteriors. Accepta NaN directament.
        "hist_gb": Pipeline([
            ("prep", ColumnTransformer([("num", "passthrough", ESTRUCTURALS + COORDS),
                                        ("cat", _onehot(dens=True), ["room_type", "neighbourhood_cleansed"])])),
            ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED))]),
    }


def metriques(y_real, y_pred):
    """y en euros. Mètrica principal: RMSE_log (error relatiu). MAE i MedAE en euros per explicar-ho."""
    err_log = np.log(y_pred) - np.log(y_real)
    return {"RMSE_log": np.sqrt(np.mean(err_log ** 2)), "MAE_log": np.mean(np.abs(err_log)),
            "MAE_eur": np.mean(np.abs(y_pred - y_real)), "MedAE_eur": np.median(np.abs(y_pred - y_real))}


# ----------------------------------------------------------------------------
# Validació creuada agrupada
# ----------------------------------------------------------------------------
def validacio_creuada(df, filtrar_outliers=False, noms=None):
    """Retorna (mètriques per fold, prediccions fora de fold). Cap host és a train i a validació alhora."""
    models = crear_models()
    noms = noms or ["mediana_global"] + list(models)
    folds = GroupKFold(n_splits=N_FOLDS).split(df, groups=df["host_id"])
    files, oof = [], pd.DataFrame(index=df.index)

    for i, (idx_train, idx_val) in enumerate(folds):
        train, val = df.iloc[idx_train], df.iloc[idx_val]
        assert not set(train["host_id"]) & set(val["host_id"]), "Hi ha hosts compartits entre train i validació!"
        if filtrar_outliers:
            train = train[train["preu"] <= train["preu"].quantile(0.99)]  # tall calculat NOMÉS amb el train

        for nom in noms:
            if nom == "mediana_global":
                pred = np.full(len(val), np.exp(np.log(train["preu"]).median()))
            else:
                model = models[nom].fit(train, np.log(train["preu"]))
                pred = np.exp(model.predict(val))
            oof.loc[val.index, nom] = pred
            files.append({"fold": i, "model": nom, "outliers_filtrats": filtrar_outliers,
                          **metriques(val["preu"].to_numpy(), pred)})
    return pd.DataFrame(files), oof


def resum(res):
    g = res.groupby(["model", "outliers_filtrats"])[["RMSE_log", "MAE_eur", "MedAE_eur"]]
    taula = g.mean().round(3).join(g.std().round(3).add_suffix("_std")[["RMSE_log_std", "MAE_eur_std"]])
    return taula.sort_values("RMSE_log")


# ----------------------------------------------------------------------------
# Gràfics
# ----------------------------------------------------------------------------
def grafic_models(res):
    res = res[~res["outliers_filtrats"]]
    ordre = res.groupby("model")["RMSE_log"].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([res.loc[res.model == m, "RMSE_log"] for m in ordre], showmeans=True)
    ax.set_xticks(range(1, len(ordre) + 1), ordre, rotation=20)
    ax.set(ylabel="RMSE_log (5 folds)", title="Comparació de models · GroupKFold per host")
    fig.tight_layout(); fig.savefig(FIG / f"w2_model_comparison{TAG}.png", dpi=150); plt.close(fig)


def grafic_pred_vs_real(df, oof, model):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(np.log(df["preu"]), np.log(oof[model]), s=5, alpha=.3)
    lim = [np.log(df["preu"]).min(), np.log(df["preu"]).max()]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(xlabel="log(preu real)", ylabel="log(preu predit)", title=f"{model} · prediccions fora de fold")
    fig.tight_layout(); fig.savefig(FIG / f"w2_pred_vs_real{TAG}.png", dpi=150); plt.close(fig)


def grafic_distribucions(d25, d26):
    fig, ax = plt.subplots(figsize=(7, 4))
    for d, nom in [(d25, "2025 (preu anunciat)"), (d26, "2026 (cotització)")]:
        ax.hist(np.log(d["preu"]), bins=60, alpha=.5, density=True, label=f"{nom} · n={len(d):,}")
    ax.set(xlabel="log(€/nit)", ylabel="densitat", title="Mercat turístic (minimum_nights <= 7) · 2025 vs 2026")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "w2_price_dist_2025_vs_2026.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", choices=["2025", "2026"], default="2026")
    ap.add_argument("--criteri", choices=["cotitzacio", "minimum_nights"], default=None,
                    help="Per defecte: cotitzacio al 2026 (criteri de la W1) i minimum_nights al 2025 (l'únic possible)")
    args = ap.parse_args()
    criteri = args.criteri or ("cotitzacio" if args.snapshot == "2026" else "minimum_nights")
    if args.snapshot == "2025" and criteri == "cotitzacio":
        raise SystemExit("El 2025 no té columnes price_quote_*: feu servir --criteri minimum_nights")
    global TAG
    TAG = f"_{args.snapshot}_{criteri}"
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

    print("1 · Càrrega dels dos snapshots")
    d25 = carregar_snapshot("data/2025-11-17/listings.csv.gz", 2025)
    d26 = carregar_snapshot("data/2026-09-17/listings.csv.gz", 2026)
    for d in (d25, d26):
        d["log_host_listings"] = np.log1p(d["calculated_host_listings_count"])

    taula = taula_criteris_mercat(d26)
    taula.to_csv(RES / "w2_criteris_mercat_2026.csv")
    print("\nAl 2026: segment segons la cotització (files) vs segons minimum_nights (columnes):")
    print(taula.to_string())
    grafic_distribucions(filtrar_mercat_turistic(d25, "minimum_nights"), filtrar_mercat_turistic(d26, "minimum_nights"))

    df = filtrar_mercat_turistic(d26 if args.snapshot == "2026" else d25, criteri)
    print(f"\n2 · Mercat turístic {args.snapshot} (criteri: {criteri}): "
          f"{len(df):,} anuncis, {df['host_id'].nunique():,} hosts")

    print(f"\n3 · Validació creuada agrupada per host ({N_FOLDS} folds)")
    res, oof = validacio_creuada(df)
    per_fold = res.pivot(index="fold", columns="model", values="RMSE_log").round(3)
    # Mida del host més gran de cada fold de validació: explica per què un fold és molt pitjor que els altres
    folds = GroupKFold(n_splits=N_FOLDS).split(df, groups=df["host_id"])
    per_fold["anuncis_host_mes_gran"] = [df.iloc[v]["host_id"].value_counts().iloc[0] for _, v in folds]
    per_fold.to_csv(RES / f"w2_rmse_per_fold{TAG}.csv")
    print("RMSE_log per fold:\n" + per_fold.to_string())

    millor = res.groupby("model")["RMSE_log"].mean().drop("mediana_global").idxmin()
    no_lineal = res[res.model.isin(["random_forest", "hist_gb"])].groupby("model")["RMSE_log"].mean().idxmin()

    print(f"\n4 · Outliers: filtre p99 només a train (ridge_barri i {no_lineal})")
    res_out, _ = validacio_creuada(df, filtrar_outliers=True, noms=["ridge_barri", no_lineal])
    tot = pd.concat([res, res_out])
    tot.to_csv(RES / f"w2_model_comparison_folds{TAG}.csv", index=False)
    taula_resum = resum(tot)
    taula_resum.to_csv(RES / f"w2_model_comparison{TAG}.csv")
    print(taula_resum.to_string())

    # Pitjors errors del millor model (prediccions fora de fold: cap pis s'ha vist mai a l'entrenament)
    errors = df[["id", "name", "neighbourhood_cleansed", "room_type", "accommodates", "bedrooms", "preu"]].copy()
    errors["pred"] = oof[millor].round(1)
    errors["err_log"] = np.log(errors["pred"] / errors["preu"]).round(3)
    errors.reindex(errors["err_log"].abs().sort_values(ascending=False).index).head(30).to_csv(
        RES / f"w2_top_errors{TAG}.csv", index=False)

    grafic_models(tot)
    grafic_pred_vs_real(df, oof, millor)
    print(f"\nMillor model: {millor}. Desat a {RES}/ i {FIG}/")


if __name__ == "__main__":
    main()
