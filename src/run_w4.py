"""
SETMANA 4 · Test fora de distribució (un any contra l'altre), interval de predicció i producte final.

Ús (des de l'arrel del repo):
    python src/run_w4.py --pas ood        # 3.2 Entrenar amb un snapshot i avaluar amb l'altre
    python src/run_w4.py --pas interval   # 3.3 Interval de predicció (conformal, més ample per als pisos sense valoració)
    python src/run_w4.py --pas producte   # Model final + amplades de l'interval + mapa de barris (per a src/estimador.py)
    python src/run_w4.py --pas tot

Model: el de referència de la decisió 2.2b, la mitjana (en log) de Ridge + HistGB amb el conjunt de variables D.
Regles que es mantenen: preprocessament dins del Pipeline i separació per host_id sempre que es valida dins d'un any.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from data_utils import carregar_snapshot, filtrar_mercat_turistic
from run_w3 import DADES, FINAL, GEOJSON, SEED, crear_model, metriques

RES, FIG, MODELS = Path("results"), Path("figures"), Path("models")
COMPONENTS = ["ridge_barri", "hist_gb"]
NIVELLS = [0.8, 0.9]           # cobertures nominals de l'interval que s'avaluen (el producte fa servir el 80 %)
NIVELL_PRODUCTE = 0.8
MIN_ANUNCIS_MAPA = 30          # el mateix llindar que el clustering de la W3


# ----------------------------------------------------------------------------
# Model de referència: mitjana en log de Ridge i HistGB
# ----------------------------------------------------------------------------
class MitjanaRidgeHistGB:
    def fit(self, df):
        y = np.log(df["preu"])
        self.models = [crear_model(nom, FINAL).fit(df, y) for nom in COMPONENTS]
        return self

    def predict_components(self, df):
        return {nom: m.predict(df) for nom, m in zip(COMPONENTS, self.models)}

    def predict(self, df):
        return np.mean(list(self.predict_components(df).values()), axis=0)


def carregar(snapshot, criteri):
    return filtrar_mercat_turistic(carregar_snapshot(DADES[snapshot], int(snapshot)), criteri)


def grup_valoracio(df):
    return np.where(df["sense_valoracions"] == 1, "sense valoració", "amb valoració")


def quantil_conformal(residus_abs, nivell):
    """Quantil de split conformal: garanteix cobertura >= nivell si calibració i test són intercanviables."""
    n = len(residus_abs)
    q = min(1.0, np.ceil((n + 1) * nivell) / n)
    return float(np.quantile(residus_abs, q, method="higher"))


def calibrar(df_fit, df_cal, nivell):
    """Entrena amb df_fit i calcula l'amplada (en log) de l'interval amb df_cal, global i per grup de valoració."""
    model = MitjanaRidgeHistGB().fit(df_fit)
    r = np.abs(model.predict(df_cal) - np.log(df_cal["preu"].to_numpy()))
    g = grup_valoracio(df_cal)
    q = {"global": quantil_conformal(r, nivell)}
    for grup in np.unique(g):
        q[grup] = quantil_conformal(r[g == grup], nivell)
    return model, q


def separar_calibracio(df, frac=0.2):
    """Separa un 20 % dels hosts per calibrar l'interval (cap host a les dues parts)."""
    itr, ical = next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=SEED).split(df, groups=df["host_id"]))
    return df.iloc[itr], df.iloc[ical]


def cobertura(df, pred_log, q):
    """Cobertura i amplada mediana (€) de l'interval global i del que fa servir una amplada per grup."""
    y = np.log(df["preu"].to_numpy())
    g = grup_valoracio(df)
    q_grup = np.array([q.get(x, q["global"]) for x in g])
    files = []
    for tipus, amplada in [("una amplada per a tots", np.full(len(df), q["global"])),
                           ("amplada per grup de valoració", q_grup)]:
        dins = np.abs(pred_log - y) <= amplada
        euros = np.exp(pred_log + amplada) - np.exp(pred_log - amplada)
        for grup in ["tots", "amb valoració", "sense valoració"]:
            m = np.ones(len(df), bool) if grup == "tots" else (g == grup)
            if m.any():
                files.append({"interval": tipus, "grup": grup, "n": int(m.sum()),
                              "cobertura": float(dins[m].mean()), "amplada_mediana_eur": float(np.median(euros[m]))})
    return files


# ----------------------------------------------------------------------------
# 3.2 · TEST FORA DE DISTRIBUCIÓ: entrenar amb un any i predir l'altre
# ----------------------------------------------------------------------------
def pas_ood():
    print("\n=== 3.2 · Test fora de distribució (criteri minimum_nights als dos anys) ===")
    dades = {s: carregar(s, "minimum_nights") for s in ["2025", "2026"]}
    for s, d in dades.items():
        print(f"  {s}: {len(d):,} anuncis, {d['host_id'].nunique():,} hosts, preu mediana {d['preu'].median():.0f} €")

    # Com ha canviat el preu d'un mateix pis? (anuncis presents als dos snapshots)
    comuns = dades["2025"][["id", "preu"]].merge(dades["2026"][["id", "preu"]], on="id", suffixes=("_2025", "_2026"))
    ratio = np.exp(np.median(np.log(comuns["preu_2026"] / comuns["preu_2025"])))
    print(f"  {len(comuns):,} anuncis són als dos mercats; el preu del mateix pis 2026/2025 té mediana ×{ratio:.2f}")

    files, prediccions = [], {}
    for train_s, test_s in [("2026", "2025"), ("2025", "2026")]:
        train, test = dades[train_s], dades[test_s].copy()
        # Referència: el mateix model validat DINS de l'any de test (GroupKFold per host, com a la W3)
        oof = np.full(len(test), np.nan)
        for itr, iva in GroupKFold(n_splits=5).split(test, groups=test["host_id"]):
            oof[iva] = MitjanaRidgeHistGB().fit(test.iloc[itr]).predict(test.iloc[iva])

        model = MitjanaRidgeHistGB().fit(train)
        comp = model.predict_components(test)
        comp["mitjana ridge + hist_gb"] = model.predict(test)
        y = np.log(test["preu"].to_numpy())
        nou = ~test["id"].isin(train["id"]).to_numpy()          # pisos que el model no ha vist mai
        sense = (test["sense_valoracions"] == 1).to_numpy()
        prediccions[f"{train_s}->{test_s}"] = (test, comp["mitjana ridge + hist_gb"], nou)

        avaluacions = {f"dins de {test_s} (CV per host)": oof, **comp}
        for nom, p in avaluacions.items():
            e = p - y
            fila = {"train": train_s if "dins" not in nom else test_s, "test": test_s, "model": nom,
                    **metriques(test["preu"].to_numpy(), p),
                    "biaix_log": float(e.mean()), "RMSE_log_sense_biaix": float(e.std()),
                    "RMSE_pisos_nous": float(np.sqrt(np.mean(e[nou] ** 2))),
                    "RMSE_pisos_repetits": float(np.sqrt(np.mean(e[~nou] ** 2))),
                    "RMSE_sense_valoracio": float(np.sqrt(np.mean(e[sense] ** 2))),
                    "n_test": len(test), "n_pisos_nous": int(nou.sum())}
            files.append(fila)
    t = pd.DataFrame(files)
    t.round(3).to_csv(RES / "w4_ood.csv", index=False)
    cols = ["train", "test", "model", "RMSE_log", "biaix_log", "RMSE_log_sense_biaix", "RMSE_pisos_nous",
            "RMSE_pisos_repetits", "RMSE_sense_valoracio", "MAE_eur"]
    print(t[cols].round(3).to_string(index=False))
    pd.DataFrame([{"anuncis_comuns": len(comuns), "ratio_preu_2026_2025_mediana": ratio}]).round(3).to_csv(
        RES / "w4_ood_canvi_preu.csv", index=False)

    # Cobertura de l'interval calibrat amb l'any d'entrenament sobre l'altre any
    cob = []
    for train_s, test_s in [("2026", "2025"), ("2025", "2026")]:
        fit, cal = separar_calibracio(dades[train_s])
        for nivell in NIVELLS:
            model, q = calibrar(fit, cal, nivell)
            for f in cobertura(dades[test_s], model.predict(dades[test_s]), q):
                cob.append({"train": train_s, "test": test_s, "nivell": nivell, **f})
    cob = pd.DataFrame(cob)
    cob.round(3).to_csv(RES / "w4_ood_cobertura.csv", index=False)
    print("\nCobertura de l'interval (per grup) calibrat amb l'altre any:")
    print(cob[cob.interval.str.startswith("amplada")].round(3).to_string(index=False))

    # Gràfic: error dins de l'any contra error d'un any a l'altre, per pisos nous i repetits
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (clau, (test, p, nou)) in zip(axs, prediccions.items()):
        e = p - np.log(test["preu"].to_numpy())
        ax.hist(e[nou], bins=60, range=(-2.5, 2.5), alpha=0.6, density=True, label=f"pisos nous (n={nou.sum():,})")
        ax.hist(e[~nou], bins=60, range=(-2.5, 2.5), alpha=0.6, density=True, label=f"pisos repetits (n={(~nou).sum():,})")
        ax.axvline(0, color="k", lw=0.8); ax.axvline(e.mean(), color="r", ls="--", lw=1, label=f"biaix {e.mean():+.2f}")
        ax.set(title=f"Entrenat amb {clau.split('->')[0]}, avaluat amb {clau.split('->')[1]}",
               xlabel="log(predicció) - log(preu real)")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("densitat"); fig.tight_layout()
    fig.savefig(FIG / "w4_ood_residus.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# 3.3 · INTERVAL DE PREDICCIÓ (dins del 2026, criteri de referència)
# ----------------------------------------------------------------------------
def pas_interval():
    print("\n=== 3.3 · Interval de predicció conformal (2026, criteri cotització) ===")
    df = carregar("2026", "cotitzacio")
    files, amplades = [], []
    for i, (itr, iva) in enumerate(GroupKFold(n_splits=5).split(df, groups=df["host_id"])):
        # Dins del train de cada fold: 80 % dels hosts per entrenar, 20 % per calibrar. El fold de validació no es toca.
        fit, cal = separar_calibracio(df.iloc[itr])
        val = df.iloc[iva]
        for nivell in NIVELLS:
            model, q = calibrar(fit, cal, nivell)
            amplades.append({"fold": i, "nivell": nivell, **q})
            for f in cobertura(val, model.predict(val), q):
                files.append({"fold": i, "nivell": nivell, **f})
    t = pd.DataFrame(files)
    t.round(3).to_csv(RES / "w4_interval_folds.csv", index=False)
    resum = t.groupby(["nivell", "interval", "grup"]).agg(
        cobertura=("cobertura", "mean"), cob_min_fold=("cobertura", "min"),
        amplada_mediana_eur=("amplada_mediana_eur", "mean")).reset_index()
    resum.round(3).to_csv(RES / "w4_interval.csv", index=False)
    pd.DataFrame(amplades).round(3).to_csv(RES / "w4_interval_amplades_log.csv", index=False)
    print(resum.round(3).to_string(index=False))

    # Gràfic: cobertura per grup amb una sola amplada o amb una per grup (nivell del producte)
    r = resum[resum.nivell == NIVELL_PRODUCTE]
    fig, ax = plt.subplots(figsize=(7, 4))
    grups = ["tots", "amb valoració", "sense valoració"]
    for k, tipus in enumerate(["una amplada per a tots", "amplada per grup de valoració"]):
        v = r[r.interval == tipus].set_index("grup").loc[grups, "cobertura"]
        ax.bar(np.arange(3) + (k - 0.5) * 0.38, v, width=0.38, label=tipus)
    ax.axhline(NIVELL_PRODUCTE, color="k", ls="--", lw=1, label=f"cobertura nominal {NIVELL_PRODUCTE:.0%}")
    ax.set_xticks(range(3)); ax.set_xticklabels(grups); ax.set_ylim(0.5, 1)
    ax.set(ylabel="cobertura (mitjana de 5 folds)", title="Interval del 80 %: quants preus reals queden dins")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "w4_interval_cobertura.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# PRODUCTE FINAL: model entrenat amb tot el 2026 + amplades de l'interval + mapa de barris
# ----------------------------------------------------------------------------
def pis_estandard(df):
    """Un pis 'tipus' (el més habitual del mercat) que es col·loca a cada barri per aïllar l'efecte de la ubicació."""
    base = df[df["room_type"] == "Entire home/apt"]
    fila = {c: base[c].median() for c in FINAL if c not in ("x_km", "y_km", "dist_centre_km", "log_dist_centre")
            and not c.startswith("am_") and c != "sense_valoracions"}
    fila.update({c: float(base[c].mean() >= 0.5) for c in FINAL if c.startswith("am_")})
    fila.update({"sense_valoracions": 0.0, "room_type": "Entire home/apt"})
    return fila


def poligons_barris():
    gj = json.load(open(GEOJSON))
    for f in gj["features"]:
        geom = f["geometry"]
        anells = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
        for a in anells:
            yield f["properties"]["neighbourhood"], np.array(a)


def pas_producte():
    print("\n=== Producte final: model amb tot el 2026 (criteri cotització) ===")
    df = carregar("2026", "cotitzacio")
    # Amplada de l'interval: calibració separada per hosts (com a 3.3); després es reentrena amb TOTES les dades
    fit, cal = separar_calibracio(df)
    _, q = calibrar(fit, cal, NIVELL_PRODUCTE)
    model = MitjanaRidgeHistGB().fit(df)
    MODELS.mkdir(exist_ok=True)
    coords = df.groupby("neighbourhood_cleansed")[["latitude", "longitude"]].median()
    joblib.dump({"models": dict(zip(COMPONENTS, model.models)), "amplada_log": q, "nivell": NIVELL_PRODUCTE, "coords_barri": coords,
                 "features": FINAL, "n_amenities_mediana": float(df["n_amenities"].median())},
                MODELS / "estimador.joblib")
    print(f"  model desat a {MODELS / 'estimador.joblib'} · amplada (log) de l'interval del {NIVELL_PRODUCTE:.0%}: "
          + ", ".join(f"{k} {v:.3f}" for k, v in q.items()))

    # Mapa: preu observat per barri contra preu estimat d'un mateix pis tipus col·locat a cada barri
    g = df.groupby("neighbourhood_cleansed")
    barris = pd.DataFrame({"n_anuncis": g.size(), "preu_mediana_observat": g["preu"].median(),
                           "lat": g["latitude"].median(), "lon": g["longitude"].median()})
    barris = barris[barris.n_anuncis >= MIN_ANUNCIS_MAPA]
    tipus = pis_estandard(df)
    X = pd.DataFrame([{**tipus, "latitude": r.lat, "longitude": r.lon, "neighbourhood_cleansed": b}
                      for b, r in barris.iterrows()])
    from data_utils import CENTRE_LAT, CENTRE_LON, KM_PER_GRAU_LAT, KM_PER_GRAU_LON
    X["x_km"] = (X["longitude"] - CENTRE_LON) * KM_PER_GRAU_LON
    X["y_km"] = (X["latitude"] - CENTRE_LAT) * KM_PER_GRAU_LAT
    X["dist_centre_km"] = np.hypot(X["x_km"], X["y_km"])
    X["log_dist_centre"] = np.log1p(X["dist_centre_km"])
    barris["preu_pis_tipus_estimat"] = np.exp(model.predict(X))
    barris = barris.sort_values("preu_pis_tipus_estimat", ascending=False)
    barris.round(1).to_csv(RES / "w4_preu_barris.csv")
    print(f"  pis tipus: {tipus['accommodates']:.0f} persones, {tipus['bedrooms']:.0f} hab., {tipus['n_banys']:.0f} bany")
    print("  barris més cars per al pis tipus:\n" + barris.head(5).round(0).to_string())
    print("  barris més barats per al pis tipus:\n" + barris.tail(5).round(0).to_string())

    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    for ax, col, titol in [(axs[0], "preu_mediana_observat", "Preu mediana observat (€/nit)"),
                           (axs[1], "preu_pis_tipus_estimat", "Preu estimat del mateix pis tipus (€/nit)")]:
        vmin, vmax = barris[col].quantile([0.05, 0.95])
        cmap, norm = plt.get_cmap("viridis"), plt.Normalize(vmin, vmax)
        pols, colors = [], []
        for nom, pol in poligons_barris():
            pols.append(pol)
            colors.append(cmap(norm(barris.loc[nom, col])) if nom in barris.index else "#dddddd")
        ax.add_collection(PolyCollection(pols, facecolors=colors, edgecolors="white", linewidths=0.4))
        ax.autoscale_view(); ax.set_aspect(1 / np.cos(np.radians(41.39)))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(titol)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.7)
    fig.suptitle(f"Barris amb >= {MIN_ANUNCIS_MAPA} anuncis turístics (gris = menys). Esquerra: què hi ha; "
                 "dreta: quant val la ubicació per si sola", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "w4_mapa_barris.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pas", choices=["ood", "interval", "producte", "tot"], default="tot")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    if a.pas in ("ood", "tot"): pas_ood()
    if a.pas in ("interval", "tot"): pas_interval()
    if a.pas in ("producte", "tot"): pas_producte()


if __name__ == "__main__":
    main()
