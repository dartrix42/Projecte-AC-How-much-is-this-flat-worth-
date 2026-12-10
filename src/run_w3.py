"""
SETMANA 3 · Processament de dades corregit (pes de les amenities) + preguntes obertes de la W2.
Per defecte fa servir el snapshot 2026 i el mercat turístic segons la cotització (decisions 0.1 i 0.2),
que és l'execució de referència del decision log. Amb --snapshot 2025 (criteri minimum_nights, l'únic possible)
o --criteri minimum_nights, el mateix codi funciona amb l'altre snapshot o criteri; aquestes execucions
desen els fitxers amb el sufix _<any>_<criteri> per no sobreescriure els de referència.

Ús (des de l'arrel del repo). Cada pas desa les seves taules a results/ i els gràfics a figures/:
    python src/run_w3.py --pas ablacio                    # 1a. Les variables noves milloren els models?
    python src/run_w3.py --pas pesos                      # 1b. Quin pes té cada amenity / bloc, i depèn de la zona?
    python src/run_w3.py --pas mercat                     # Q1. Acomodis i els group flats: dins o fora del mercat?
    python src/run_w3.py --pas hibrid                     # Q1b. Mitjana Ridge + arbres: millora el cas Acomodis?
    python src/run_w3.py --pas tuning --model random_forest --folds 0,1,2,3,4   # Q2. Hiperparàmetres (CV niuada)
    python src/run_w3.py --pas clustering                 # Q3. Clustering de barris segons el tipus d'oferta
    python src/run_w3.py --pas clustering --k 4           #     (opcional) partició més fina, com a exploració
    python src/run_w3.py --pas tot                        # tots els passos seguits
    python src/run_w3.py --pas tot --snapshot 2025        # el mateix amb el snapshot 2025 (criteri minimum_nights)
    python src/run_w3.py --pas tot --criteri minimum_nights   # 2026 amb el criteri comú als dos anys

Regles que es mantenen de la W2:
  * Validació sempre amb GroupKFold(5) per host_id (cap host a train i a validació alhora).
  * Tot el preprocessament va dins del Pipeline (es calcula només amb el train de cada fold).
  * Es reporten els resultats fold a fold, no només la mitjana (el fold 0 conté Acomodis).
  * Conjunt final de variables: D (C + valoracions + sense_valoracions). L'error es reporta també per separat
    per als pisos amb valoració i sense, perquè un pis nou no en té.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_utils import AM_COLS, INT_COLS, VAL_COLS, carregar_snapshot, filtrar_mercat_turistic

SEED = 42
N_FOLDS = 5
N_ARBRES = 300            # arbres del Random Forest: els mateixos que a la W2, perquè els resultats siguin comparables
RIDGE_ALPHA = 1.0
RES, FIG = Path("results"), Path("figures")
DADES = {"2025": "data/2025-11-17/listings.csv.gz", "2026": "data/2026-09-17/listings.csv.gz"}
TAG = ""                  # sufix dels fitxers de sortida: "" a l'execució de referència (2026 + cotització)
GEOJSON = "data/2026-09-17/neighbourhoods.geojson"

# ----------------------------------------------------------------------------
# Conjunts de variables. A és el de la W2; D és el que proposem a la W3 (decisions 2.1 i 2.1b).
# ----------------------------------------------------------------------------
BASE = ["accommodates", "bedrooms", "beds", "n_banys", "bany_compartit", "n_amenities", "log_host_listings"]
COORDS = ["x_km", "y_km", "dist_centre_km"]
RELATIVES = ["banys_privats", "banys_per_persona", "hab_per_persona", "persones_per_llit", "log_dist_centre"]

CONJUNTS = {
    "A_W2": BASE + COORDS,
    "B_relatives": BASE + COORDS + RELATIVES,
    "C_amenities": BASE + COORDS + RELATIVES + AM_COLS,
    "D_valoracions": BASE + COORDS + RELATIVES + AM_COLS + VAL_COLS,   # <- conjunt proposat (decisió 2.1)
}
FINAL = CONJUNTS["D_valoracions"]
CAT = {"ridge_barri": ["room_type", "neighbourhood_cleansed"],
       "random_forest": ["room_type"],
       "hist_gb": ["room_type", "neighbourhood_cleansed"]}

# Blocs per mesurar el pes conjunt (permutació agrupada)
BLOCS = {
    "ubicació": COORDS + ["log_dist_centre", "neighbourhood_cleansed"],
    "mida i distribució": ["accommodates", "bedrooms", "beds", "n_banys", "bany_compartit", "banys_privats",
                           "banys_per_persona", "hab_per_persona", "persones_per_llit", "room_type"],
    "amenities (18 variables)": AM_COLS,
    "recompte total d'amenities": ["n_amenities"],
    "host": ["log_host_listings"],
    "valoracions": VAL_COLS,
}


# ----------------------------------------------------------------------------
# Dades i models
# ----------------------------------------------------------------------------
def carregar_mercat(snapshot, criteri):
    df = filtrar_mercat_turistic(carregar_snapshot(DADES[snapshot], int(snapshot)), criteri)
    df["es_acomodis"] = df["host_name"].str.contains("Acomodis", na=False)
    return df


def _onehot():
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)


def crear_model(nom, features):
    cat = CAT[nom]
    if nom == "ridge_barri":
        num = Pipeline([("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler())])
        return Pipeline([("prep", ColumnTransformer([("num", num, features), ("cat", _onehot(), cat)])),
                         ("model", Ridge(alpha=RIDGE_ALPHA))])
    if nom == "random_forest":
        return Pipeline([("prep", ColumnTransformer([("num", SimpleImputer(strategy="median"), features),
                                                      ("cat", _onehot(), cat)])),
                         ("model", RandomForestRegressor(n_estimators=N_ARBRES, min_samples_leaf=5,
                                                         n_jobs=1, random_state=SEED))])
    if nom == "hist_gb":
        return Pipeline([("prep", ColumnTransformer([("num", "passthrough", features), ("cat", _onehot(), cat)])),
                         ("model", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                                 random_state=SEED))])
    raise ValueError(nom)


def folds_de(df):
    """Els mateixos folds que a la W2 (GroupKFold és determinista)."""
    return list(GroupKFold(n_splits=N_FOLDS).split(df, groups=df["host_id"]))


def metriques(y_real, pred_log):
    e = pred_log - np.log(y_real)
    p = np.exp(pred_log)
    return {"RMSE_log": float(np.sqrt(np.mean(e ** 2))), "MAE_eur": float(np.mean(np.abs(p - y_real))),
            "MedAE_eur": float(np.median(np.abs(p - y_real)))}


def avaluar(df, nom, features, filtre_train=None):
    """GroupKFold: retorna (taula per fold, prediccions log fora de fold).
    filtre_train(train) -> train filtrat; serveix per excloure files NOMÉS de l'entrenament."""
    files, oof = [], pd.Series(np.nan, index=df.index)
    for i, (itr, iva) in enumerate(folds_de(df)):
        train, val = df.iloc[itr], df.iloc[iva]
        assert not set(train["host_id"]) & set(val["host_id"])
        if filtre_train is not None:
            train = filtre_train(train)
        model = crear_model(nom, features).fit(train, np.log(train["preu"]))
        pred = model.predict(val)
        oof.loc[val.index] = pred
        files.append({"fold": i, **metriques(val["preu"].to_numpy(), pred)})
    return pd.DataFrame(files), oof


def resum_folds(res):
    return f"{res['RMSE_log'].mean():.3f} ± {res['RMSE_log'].std():.3f}"


def rmse_per_valoracions(df, oof):
    """RMSE_log (totes les prediccions fora de fold juntes) dels pisos amb valoració i dels pisos sense.
    Els pisos sense valoració són el cas d'un pis nou, que és el que vol estimar el producte final."""
    e = oof - np.log(df["preu"])
    sense = df["sense_valoracions"] == 1
    return {"RMSE_amb_valoracio": float(np.sqrt(np.mean(e[~sense] ** 2))),
            "RMSE_sense_valoracio": float(np.sqrt(np.mean(e[sense] ** 2))) if sense.any() else np.nan}


# ----------------------------------------------------------------------------
# 1a. ABLACIÓ: les variables noves milloren els models?
# ----------------------------------------------------------------------------
def pas_ablacio(df):
    print("\n=== 1a · Ablació de variables (GroupKFold per host) ===")
    experiments = []
    for nom in ["ridge_barri", "random_forest", "hist_gb"]:
        for conj, feats in CONJUNTS.items():
            experiments.append((nom, conj, feats))
    experiments += [("ridge_barri", "E_D+interaccions_centre", FINAL + INT_COLS)]
    files, per_val = [], []
    for nom, conj, feats in experiments:
        res, oof = avaluar(df, nom, feats)
        res.insert(0, "conjunt", conj); res.insert(0, "model", nom)
        files.append(res)
        per_val.append({"model": nom, "conjunt": conj, **rmse_per_valoracions(df, oof)})
        print(f"  {nom:14s} {conj:30s} RMSE_log {resum_folds(res)}   per fold: "
              f"{' '.join(f'{v:.3f}' for v in res['RMSE_log'])}", flush=True)
    tot = pd.concat(files)
    tot.to_csv(RES / f"w3_ablacio_folds{TAG}.csv", index=False)

    g = tot.groupby(["model", "conjunt"])["RMSE_log"]
    resum = pd.DataFrame({"RMSE_log": g.mean(), "std": g.std(),
                          "sense_fold0": tot[tot.fold > 0].groupby(["model", "conjunt"])["RMSE_log"].mean(),
                          "fold0": tot[tot.fold == 0].groupby(["model", "conjunt"])["RMSE_log"].mean()})
    resum = resum.join(pd.DataFrame(per_val).set_index(["model", "conjunt"])).round(3)
    resum.to_csv(RES / f"w3_ablacio{TAG}.csv")
    print(f"Pisos sense valoració: {int(df.sense_valoracions.sum())} de {len(df)} "
          f"({100 * df.sense_valoracions.mean():.1f} %), dels quals {int((df.sense_valoracions == 1)[df.es_acomodis].sum())} d'Acomodis")
    print("\n" + resum.to_string())

    # Gràfic: barres per model i conjunt (només A, B, C, D, que s'apliquen a tots els models)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    amp = 0.8 / len(CONJUNTS)
    for j, conj in enumerate(CONJUNTS):
        vals = [resum.loc[(m, conj), "RMSE_log"] for m in ["ridge_barri", "random_forest", "hist_gb"]]
        b = ax.bar(np.arange(3) + (j - (len(CONJUNTS) - 1) / 2) * amp, vals, amp, label=conj)
        ax.bar_label(b, fmt="%.3f", fontsize=7)
    ax.set_xticks(range(3), ["Ridge + barri", "Random Forest", "HistGB"])
    valors = [resum.loc[(m, c), "RMSE_log"] for m in ["ridge_barri", "random_forest", "hist_gb"] for c in CONJUNTS]
    ax.set(ylim=(min(valors) - 0.04, max(valors) + 0.02), ylabel="RMSE_log (mitjana 5 folds)",
           title="Efecte de les variables noves")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / f"w3_ablacio{TAG}.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# 1b. PESOS: què aprèn el model sobre cada amenity i depèn de la zona?
# ----------------------------------------------------------------------------
def _rmse_log(model, val, y_log):
    return float(np.sqrt(np.mean((model.predict(val) - y_log) ** 2)))


def pas_pesos(df):
    print("\n=== 1b · Pesos apresos pel model ===")
    entrada = FINAL + ["room_type", "neighbourhood_cleansed"]
    rng = np.random.default_rng(SEED)
    imp, blocs, coefs = [], [], []
    for i, (itr, iva) in enumerate(folds_de(df)):
        train, val = df.iloc[itr], df.iloc[iva]
        yv = np.log(val["preu"].to_numpy())
        m = crear_model("hist_gb", FINAL).fit(train, np.log(train["preu"]))
        base = _rmse_log(m, val, yv)
        # Importància per permutació d'UNA variable: quant empitjora l'error si la barregem
        for c in entrada:
            deltes = []
            for _ in range(3):
                v2 = val.copy(); v2[c] = rng.permutation(v2[c].to_numpy())
                deltes.append(_rmse_log(m, v2, yv) - base)
            imp.append({"fold": i, "variable": c, "increment_RMSE_log": np.mean(deltes)})
        # Permutació d'un BLOC sencer (les files es barregen juntes)
        for nom_bloc, cols in BLOCS.items():
            deltes = []
            for _ in range(3):
                v2 = val.copy(); idx = rng.permutation(len(v2))
                v2[cols] = v2[cols].iloc[idx].to_numpy()
                deltes.append(_rmse_log(m, v2, yv) - base)
            blocs.append({"fold": i, "bloc": nom_bloc, "increment_RMSE_log": np.mean(deltes)})
        # Coeficients del Ridge (variables estandarditzades): efecte sobre log(preu) per +1 desviació típica
        r = crear_model("ridge_barri", FINAL).fit(train, np.log(train["preu"]))
        noms = r.named_steps["prep"].get_feature_names_out()
        coefs.append(pd.Series(r.named_steps["model"].coef_, index=noms, name=i))
        print(f"  fold {i} fet", flush=True)

    imp = pd.DataFrame(imp).groupby("variable")["increment_RMSE_log"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    imp.round(4).to_csv(RES / f"w3_pesos_permutacio{TAG}.csv")
    blocs = pd.DataFrame(blocs).groupby("bloc")["increment_RMSE_log"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    blocs.round(4).to_csv(RES / f"w3_pesos_blocs{TAG}.csv")
    coefs = pd.concat(coefs, axis=1)
    coefs_res = pd.DataFrame({"coef_mitja": coefs.mean(axis=1), "coef_std": coefs.std(axis=1)})
    coefs_res.loc[[f"num__{c}" for c in AM_COLS]].sort_values("coef_mitja").round(4).to_csv(RES / f"w3_pesos_ridge_amenities{TAG}.csv")

    print("\nPes per BLOC (empitjorament de l'RMSE_log si es barreja el bloc):\n" + blocs.round(4).to_string())
    print("\nTop 15 variables (permutació, HistGB):\n" + imp.head(15).round(4).to_string())
    print("\nAmenities segons el Ridge (coeficient sobre log(preu) per +1 DT; ordenats):\n" +
          coefs_res.loc[[f"num__{c}" for c in AM_COLS]].sort_values("coef_mitja").round(3).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    t = imp.head(15).iloc[::-1]
    ax[0].barh(t.index, t["mean"], xerr=t["std"], color="#4c78a8"); ax[0].set_title("Importància per permutació · HistGB")
    ax[0].set_xlabel("increment de RMSE_log")
    b = blocs.iloc[::-1]
    ax[1].barh(b.index, b["mean"], xerr=b["std"], color="#f58518"); ax[1].set_title("Pes per bloc de variables")
    ax[1].set_xlabel("increment de RMSE_log")
    fig.tight_layout(); fig.savefig(FIG / f"w3_pesos{TAG}.png", dpi=150); plt.close(fig)

    # Efecte parcial segons la zona: el MATEIX model, canviant només una amenity de 0 a 1.
    # S'ajusta amb tot el mercat NOMÉS per interpretar (no és una avaluació).
    m = crear_model("hist_gb", FINAL).fit(df, np.log(df["preu"]))
    zones = pd.cut(df["dist_centre_km"], [0, 1, 2, 3.5, np.inf], labels=["<1 km", "1-2 km", "2-3,5 km", ">3,5 km"])
    files = []
    for c in ["am_piscina", "am_balco", "am_parking", "am_aire_acond", "am_ascensor"]:
        x1, x0 = df.copy(), df.copy(); x1[c], x0[c] = 1.0, 0.0
        efecte = np.expm1(m.predict(x1) - m.predict(x0)) * 100
        for z in zones.cat.categories:
            sel = (zones == z).to_numpy()
            files.append({"amenity": c, "zona": z, "efecte_pct": efecte[sel].mean(),
                          "anuncis_amb_amenity": int((df.loc[sel, c] == 1).sum()), "anuncis_zona": int(sel.sum())})
    ef = pd.DataFrame(files)
    ef.round(1).to_csv(RES / f"w3_efecte_parcial_zona{TAG}.csv", index=False)
    print("\nEfecte parcial (% sobre el preu predit) segons la distància al centre:\n" +
          ef.pivot(index="amenity", columns="zona", values="efecte_pct")[list(zones.cat.categories)].round(1).to_string())
    print("Anuncis amb l'amenity a cada zona:\n" +
          ef.pivot(index="amenity", columns="zona", values="anuncis_amb_amenity")[list(zones.cat.categories)].to_string())


# ----------------------------------------------------------------------------
# Q1. MERCAT: Acomodis i els group flats
# ----------------------------------------------------------------------------
def pas_mercat(df):
    print("\n=== Q1 · Acomodis i els group flats ===")
    cols = ["preu", "accommodates", "bedrooms", "n_banys", "dist_centre_km"]
    desc = pd.concat({"Acomodis": df[df.es_acomodis][cols].median(), "Resta": df[~df.es_acomodis][cols].median()}, axis=1)
    desc.loc["anuncis"] = [df.es_acomodis.sum(), (~df.es_acomodis).sum()]
    desc.loc["% preu > 1000 €"] = [100 * (df[df.es_acomodis].preu > 1000).mean(), 100 * (df[~df.es_acomodis].preu > 1000).mean()]
    desc.loc["% accommodates = 16"] = [100 * (df[df.es_acomodis].accommodates == 16).mean(),
                                       100 * (df[~df.es_acomodis].accommodates == 16).mean()]
    desc.round(1).to_csv(RES / f"w3_acomodis_descripcio{TAG}.csv")
    print("Acomodis (mediana) contra la resta del mercat:\n" + desc.round(1).to_string())
    print(f"Group flats (accommodates = 16): {(df.accommodates == 16).sum()} anuncis, "
          f"{(df[df.accommodates == 16].es_acomodis).sum()} són d'Acomodis")

    # El model es pot entrenar amb tot, sense Acomodis o sense els pisos tallats a 16 persones.
    # L'avaluació és sempre sobre les MATEIXES files de validació, i es parteix en 'resta' i 'Acomodis'.
    escenaris = {"entrenar amb tot (W2)": None,
                 "sense Acomodis a train": lambda t: t[~t.es_acomodis],
                 "sense accommodates=16 a train": lambda t: t[t.accommodates < 16]}
    files = []
    for nom in ["random_forest", "hist_gb"]:
        for esc, filtre in escenaris.items():
            _, oof = avaluar(df, nom, FINAL, filtre)
            e = oof - np.log(df["preu"])
            for fold, (_, iva) in enumerate(folds_de(df)):
                v = df.iloc[iva]
                ac = v.es_acomodis.to_numpy()
                ee = e.loc[v.index].to_numpy()
                files.append({"model": nom, "escenari": esc, "fold": fold,
                              "RMSE_resta": np.sqrt(np.mean(ee[~ac] ** 2)),
                              "RMSE_acomodis": np.sqrt(np.mean(ee[ac] ** 2)) if ac.any() else np.nan,
                              "biaix_acomodis": ee[ac].mean() if ac.any() else np.nan,
                              "RMSE_tot": np.sqrt(np.mean(ee ** 2))})
            print(f"  {nom} · {esc} fet", flush=True)
    tot = pd.DataFrame(files)
    tot.round(3).to_csv(RES / f"w3_mercat_folds{TAG}.csv", index=False)
    resum = tot.groupby(["model", "escenari"])[["RMSE_resta", "RMSE_tot"]].mean()
    resum["RMSE_acomodis (fold 0)"] = tot[tot.fold == 0].set_index(["model", "escenari"])["RMSE_acomodis"]
    resum["biaix_acomodis (fold 0)"] = tot[tot.fold == 0].set_index(["model", "escenari"])["biaix_acomodis"]
    resum.round(3).to_csv(RES / f"w3_mercat{TAG}.csv")
    print("\nRMSE_log sobre files de validació que NO són d'Acomodis, i sobre Acomodis:\n" + resum.round(3).to_string())


# ----------------------------------------------------------------------------
# Q1 (continuació). MODEL HÍBRID: el Ridge extrapola i els arbres capten interaccions
# La W2 va veure que els arbres no poden predir per sobre del que han vist i que el Ridge sí. Provem la combinació
# més simple: mitjana de les prediccions en log (pesos 50/50 fixats abans de mirar res, cap pes ajustat).
# ----------------------------------------------------------------------------
MODEL_REFERENCIA = "mitjana ridge + hist_gb"   # model de referència des de la decisió 2.2b (es destaca al gràfic)


def pas_hibrid(df):
    print("\n=== Q1b · Model híbrid: mitjana de Ridge i arbres ===")
    oof = {nom: avaluar(df, nom, FINAL)[1] for nom in ["ridge_barri", "random_forest", "hist_gb"]}
    oof["mitjana ridge + random_forest"] = (oof["ridge_barri"] + oof["random_forest"]) / 2
    oof["mitjana ridge + hist_gb"] = (oof["ridge_barri"] + oof["hist_gb"]) / 2
    files = []
    for nom, pred in oof.items():
        for fold, (_, iva) in enumerate(folds_de(df)):
            v = df.iloc[iva]
            p = pred.loc[v.index].to_numpy()
            ac = v.es_acomodis.to_numpy()
            e = p - np.log(v["preu"].to_numpy())
            files.append({"model": nom, "fold": fold, **metriques(v["preu"].to_numpy(), p),
                          "RMSE_resta": float(np.sqrt(np.mean(e[~ac] ** 2))),
                          "RMSE_acomodis": float(np.sqrt(np.mean(e[ac] ** 2))) if ac.any() else np.nan})
    t = pd.DataFrame(files)
    t.round(3).to_csv(RES / f"w3_hibrid_folds{TAG}.csv", index=False)
    ordre = list(oof)
    per_fold = t.pivot(index="fold", columns="model", values="RMSE_log")[ordre]
    resum = pd.DataFrame({"RMSE_log": t.groupby("model")["RMSE_log"].mean(),
                          "std": t.groupby("model")["RMSE_log"].std(),
                          "RMSE_resta": t.groupby("model")["RMSE_resta"].mean(),
                          "MAE_eur": t.groupby("model")["MAE_eur"].mean(),
                          "RMSE_acomodis (fold 0)": t[t.fold == 0].set_index("model")["RMSE_acomodis"]}).loc[ordre]
    resum = resum.join(pd.DataFrame({nom: rmse_per_valoracions(df, pred) for nom, pred in oof.items()}).T)
    resum.round(3).to_csv(RES / f"w3_hibrid{TAG}.csv")
    print("RMSE_log per fold:\n" + per_fold.round(3).to_string())
    print("\nResum:\n" + resum.round(3).to_string())

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for nom in ordre:
        ax.plot(per_fold.index, per_fold[nom], marker="o", label=nom, lw=2.2 if nom == MODEL_REFERENCIA else 1.2)
    ax.set(xlabel="fold (el 0 conté Acomodis)", ylabel="RMSE_log", title="Models simples contra híbrids, fold a fold")
    ax.set_xticks(per_fold.index); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(FIG / f"w3_hibrid{TAG}.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# Q2. HIPERPARÀMETRES: validació niuada (la cerca només veu el train de cada fold)
# ----------------------------------------------------------------------------
ESPAI = {
    "random_forest": {"model__max_features": [0.3, 0.5, 0.7, 1.0], "model__min_samples_leaf": [1, 3, 5, 10, 20],
                      "model__max_depth": [None, 10, 16], "model__max_samples": [None, 0.7]},
    "hist_gb": {"model__learning_rate": [0.03, 0.05, 0.1], "model__max_iter": [200, 400],
                "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [20, 50, 100],
                "model__l2_regularization": [0.0, 1.0, 10.0]},
}
N_ITER_CERCA = 6


def pas_tuning(df, nom, folds_sel):
    print(f"\n=== Q2 · Ajust d'hiperparàmetres de {nom} (CV niuada: fold exterior = avaluació, interior = cerca) ===")
    for i, (itr, iva) in enumerate(folds_de(df)):
        if i not in folds_sel:
            continue
        fitxer = RES / f"w3_tuning_{nom}{TAG}_fold{i}.json"
        train, val = df.iloc[itr], df.iloc[iva]
        yt, yv = np.log(train["preu"]), val["preu"].to_numpy()
        base = metriques(yv, crear_model(nom, FINAL).fit(train, yt).predict(val))["RMSE_log"]
        cerca = RandomizedSearchCV(crear_model(nom, FINAL), ESPAI[nom], n_iter=N_ITER_CERCA,
                                   cv=GroupKFold(n_splits=3), scoring="neg_root_mean_squared_error",
                                   random_state=SEED, n_jobs=1, refit=True)
        cerca.fit(train, yt, groups=train["host_id"])
        ajust = metriques(yv, cerca.predict(val))["RMSE_log"]
        fitxer.write_text(json.dumps({"fold": i, "RMSE_per_defecte": base, "RMSE_ajustat": ajust,
                                      "RMSE_cerca_interna": -cerca.best_score_,
                                      "parametres": {k.replace("model__", ""): v for k, v in cerca.best_params_.items()}},
                                     indent=2, default=str))
        print(f"  fold {i}: per defecte {base:.3f} -> ajustat {ajust:.3f}  {cerca.best_params_}", flush=True)

    fitxers = sorted(RES.glob(f"w3_tuning_{nom}{TAG}_fold*.json"))
    if len(fitxers) == N_FOLDS:
        t = pd.DataFrame([json.loads(f.read_text()) for f in fitxers]).sort_values("fold")
        t["millora"] = t["RMSE_per_defecte"] - t["RMSE_ajustat"]
        t.drop(columns="parametres").round(3).to_csv(RES / f"w3_tuning_{nom}{TAG}.csv", index=False)
        print("\nResum (RMSE_log fold a fold):\n" + t.drop(columns="parametres").round(3).to_string(index=False))
        print(f"\nMitjana: per defecte {t.RMSE_per_defecte.mean():.3f} · ajustat {t.RMSE_ajustat.mean():.3f} "
              f"· millora mitjana {t.millora.mean():+.3f} (en {int((t.millora > 0).sum())} de {N_FOLDS} folds)")
        print("Paràmetres triats per fold:\n" + "\n".join(f"  fold {r.fold}: {r.parametres}" for r in t.itertuples()))


# ----------------------------------------------------------------------------
# Q3. CLUSTERING de barris segons el tipus d'oferta
# ----------------------------------------------------------------------------
MIN_ANUNCIS_BARRI = 30
FEATURES_CLUSTER = ["pct_pis_sencer", "accommodates_mediana", "bedrooms_mediana", "banys_per_persona_mediana",
                    "pct_host_professional", "pct_serveis_hotel", "pct_balco", "pct_aire_acond", "pct_ascensor",
                    "dist_centre_mediana"]


def perfil_barris(df):
    """Una fila per barri amb el perfil de l'OFERTA (cap variable del preu: el preu es mira després)."""
    g = df.groupby("neighbourhood_cleansed")
    p = pd.DataFrame({
        "n_anuncis": g.size(),
        "pct_pis_sencer": g["room_type"].apply(lambda s: 100 * (s == "Entire home/apt").mean()),
        "accommodates_mediana": g["accommodates"].median(),
        "bedrooms_mediana": g["bedrooms"].median(),
        "banys_per_persona_mediana": g["banys_per_persona"].median(),
        "pct_host_professional": g["calculated_host_listings_count"].apply(lambda s: 100 * (s >= 5).mean()),
        "pct_serveis_hotel": 100 * g["am_serveis_hotel"].mean(),
        "pct_balco": 100 * g["am_balco"].mean(),
        "pct_aire_acond": 100 * g["am_aire_acond"].mean(),
        "pct_ascensor": 100 * g["am_ascensor"].mean(),
        "dist_centre_mediana": g["dist_centre_km"].median(),
    })
    return p


def clusteritzar(perfil, k):
    X = StandardScaler().fit_transform(perfil[FEATURES_CLUSTER])
    return KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X), X


def dibuixar_mapa(clusters, k, suf=""):
    gj = json.load(open(GEOJSON))
    pols, colors = [], []
    paleta = plt.get_cmap("tab10")
    for f in gj["features"]:
        nom = f["properties"]["neighbourhood"]
        geom = f["geometry"]
        anells = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
        for a in anells:
            pols.append(np.array(a))
            colors.append(paleta(int(clusters[nom])) if nom in clusters.index else "#dddddd")
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.add_collection(PolyCollection(pols, facecolors=colors, edgecolors="white", linewidths=0.4))
    ax.autoscale_view(); ax.set_aspect(1 / np.cos(np.radians(41.39)))
    ax.set_title(f"Barris agrupats per tipus d'oferta (k={k}; gris = menys de {MIN_ANUNCIS_BARRI} anuncis)")
    ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Line2D([], [], marker="s", ls="", color=paleta(c), label=f"Clúster {c}") for c in range(k)]
    ax.legend(handles=handles, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / f"w3_clusters_mapa{suf}{TAG}.png", dpi=150); plt.close(fig)


def pas_clustering(df, k_forcat=None):
    print("\n=== Q3 · Clustering de barris segons el tipus d'oferta ===")
    perfil = perfil_barris(df)
    grans = perfil[perfil.n_anuncis >= MIN_ANUNCIS_BARRI].copy()
    petits = perfil[perfil.n_anuncis < MIN_ANUNCIS_BARRI]
    print(f"{len(grans)} barris amb >= {MIN_ANUNCIS_BARRI} anuncis ({int(grans.n_anuncis.sum())} anuncis); "
          f"{len(petits)} barris petits queden fora ({int(petits.n_anuncis.sum())} anuncis)")

    sil = {}
    for k in range(2, 8):
        etiq, X = clusteritzar(grans, k)
        sil[k] = silhouette_score(X, etiq)
    print("Silhouette per k:", {k: round(v, 3) for k, v in sil.items()})
    k = k_forcat or max(sil, key=sil.get)           # per defecte, el k amb millor silhouette
    suf = f"_k{k}" if k_forcat else ""
    etiq, X = clusteritzar(grans, k)
    grans["cluster"] = etiq
    # Estabilitat: el mateix nombre de clústers amb un mètode diferent (Ward) dona les mateixes agrupacions?
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    print(f"k triat = {k} (silhouette {sil[k]:.3f}) · acord amb clustering jeràrquic Ward (ARI) = "
          f"{adjusted_rand_score(etiq, ward):.2f}")

    # Perfil de cada clúster i preu (el preu NO s'ha fet servir per construir-los)
    preu_barri = df.groupby("neighbourhood_cleansed")["preu"].median()
    grans["preu_mediana"] = preu_barri
    perfil_cl = grans.groupby("cluster")[FEATURES_CLUSTER + ["preu_mediana"]].mean().round(1)
    perfil_cl.insert(0, "barris", grans.groupby("cluster").size())
    perfil_cl.insert(1, "anuncis", grans.groupby("cluster")["n_anuncis"].sum())
    perfil_cl["exemples"] = grans.sort_values("n_anuncis", ascending=False).groupby("cluster").apply(
        lambda d: ", ".join(d.index[:4]), include_groups=False)
    perfil_cl.to_csv(RES / f"w3_clusters_perfil{suf}{TAG}.csv")
    grans[["n_anuncis", "cluster"]].sort_values(["cluster", "n_anuncis"], ascending=[True, False]).to_csv(RES / f"w3_clusters_barris{suf}{TAG}.csv")
    print("\nPerfil mitjà de cada clúster:\n" + perfil_cl.drop(columns="exemples").to_string())
    for c, r in perfil_cl.iterrows():
        print(f"  clúster {c}: {r['exemples']}")

    dibuixar_mapa(grans["cluster"], k, suf)
    pca = PCA(2, random_state=SEED).fit(X)
    z = pca.transform(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(z[:, 0], z[:, 1], c=etiq, cmap="tab10", s=np.sqrt(grans.n_anuncis) * 3)
    ax.set(xlabel=f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f} %)", ylabel=f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f} %)",
           title="Barris en l'espai de l'oferta (mida = nombre d'anuncis)")
    fig.tight_layout(); fig.savefig(FIG / f"w3_clusters_pca{suf}{TAG}.png", dpi=150); plt.close(fig)

    # El clúster ajuda a predir? Es recalcula DINS de cada fold només amb les files de train.
    print("\nEl clúster com a variable del model (recalculat dins de cada fold, k fix):")
    files = []
    for i, (itr, iva) in enumerate(folds_de(df)):
        train, val = df.iloc[itr].copy(), df.iloc[iva].copy()
        p = perfil_barris(train); p = p[p.n_anuncis >= MIN_ANUNCIS_BARRI]
        et, _ = clusteritzar(p, k)
        mapa = pd.Series(et, index=p.index)
        train["cluster_barri"] = train["neighbourhood_cleansed"].map(mapa).astype(float)
        val["cluster_barri"] = val["neighbourhood_cleansed"].map(mapa).astype(float)
        for nom_conj, feats in {"sense clúster": FINAL, "amb clúster": FINAL + ["cluster_barri"]}.items():
            m = crear_model("hist_gb", feats).fit(train, np.log(train["preu"]))
            files.append({"fold": i, "conjunt": nom_conj, **metriques(val["preu"].to_numpy(), m.predict(val))})
    t = pd.DataFrame(files)
    t.to_csv(RES / f"w3_clusters_com_a_variable{suf}{TAG}.csv", index=False)
    print(t.pivot(index="fold", columns="conjunt", values="RMSE_log").round(3).to_string())
    print(t.groupby("conjunt")["RMSE_log"].mean().round(3).to_string())


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pas", choices=["ablacio", "pesos", "mercat", "hibrid", "tuning", "clustering", "tot"], default="tot")
    ap.add_argument("--model", choices=["random_forest", "hist_gb"], default="random_forest", help="només per --pas tuning")
    ap.add_argument("--k", type=int, default=None, help="només per --pas clustering: força el nombre de clústers")
    ap.add_argument("--folds", default="0,1,2,3,4", help="folds exteriors del tuning, p. ex. 0,1")
    ap.add_argument("--snapshot", choices=["2025", "2026"], default="2026")
    ap.add_argument("--criteri", choices=["cotitzacio", "minimum_nights"], default=None,
                    help="Per defecte: cotitzacio al 2026 (criteri de la W1) i minimum_nights al 2025 (l'únic possible)")
    a = ap.parse_args()
    criteri = a.criteri or ("cotitzacio" if a.snapshot == "2026" else "minimum_nights")
    if a.snapshot == "2025" and criteri == "cotitzacio":
        raise SystemExit("El 2025 no té columnes price_quote_*: feu servir --criteri minimum_nights")
    global TAG
    TAG = "" if (a.snapshot == "2026" and criteri == "cotitzacio") else f"_{a.snapshot}_{criteri}"
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    df = carregar_mercat(a.snapshot, criteri)
    print(f"Mercat turístic {a.snapshot} (criteri: {criteri}): {len(df):,} anuncis, {df['host_id'].nunique():,} hosts, "
          f"{int(df['es_acomodis'].sum())} d'Acomodis · sufix de les sortides: '{TAG}'")
    folds_sel = [int(x) for x in a.folds.split(",")]
    if a.pas in ("ablacio", "tot"): pas_ablacio(df)
    if a.pas in ("pesos", "tot"): pas_pesos(df)
    if a.pas in ("mercat", "tot"): pas_mercat(df)
    if a.pas in ("hibrid", "tot"): pas_hibrid(df)
    if a.pas in ("tuning", "tot"):
        for nom in ([a.model] if a.pas == "tuning" else ["random_forest", "hist_gb"]):
            pas_tuning(df, nom, folds_sel)
    if a.pas in ("clustering", "tot"): pas_clustering(df, a.k)


if __name__ == "__main__":
    main()
