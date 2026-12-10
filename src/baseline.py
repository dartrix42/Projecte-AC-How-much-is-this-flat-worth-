"""
BASELINE SETMANA 1 · Projecte 5 · Quant val aquest pis? (Airbnb Barcelona)

Ús (des de l'arrel del repo, amb l'entorn actiu):
    python src/baseline.py
    python src/baseline.py --data data/2025-11-17/listings.csv.gz             (2025: criteri minimum_nights)
    python src/baseline.py --criterio minimum_nights                          (2026 amb el criteri comú)

Índex (cada bloc va marcat amb un bàner entre cometes triples i una capçalera en executar-se):
    1  CÀRREGA
    2  NETEJA                   columnes descartades + variables derivades
    3  DIAGNÒSTIC PREUS ABSENTS
    4  MERCAT / ABAST           turístic vs temporada (decisió 0.2)
    5  EXTREMS                  distribució del preu i valors atípics (decisió 0.2)
    6  FEATURES                 variables del model
    7  SPLIT                    aleatori vs agrupat per host (decisió 0.3)
    8  MODELS                   baselines + avaluació
    9  ERRORS                   on falla el model i per què
    10 RESUM                    xifres a punt per copiar al decision log

Regla: aquest script MOSTRA l'evidència; la decisió i la seva justificació s'escriuen al README.
Unitat del preu: euros (la columna 'price' porta '$', però les cotitzacions diuen EUR).
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 45)

"""
================================================================================
 0 · CONFIGURACIÓ  (tot el que es pot canviar és aquí)
================================================================================
"""
SEED = 42
TEST_SIZE = 0.2
N_REPEATS = 5                 # repeticions del split per veure el soroll d'una sola partició
GROUP_COL = "host_id"

# Mercat: es defineix per la durada de l'estada COTITZADA (d'aquí surt el preu).
SHORT_MAX_NIGHTS = 7          # cotització <= 7 nits  -> turístic
MIDTERM_MIN_NIGHTS = 31       # cotització >= 31 nits -> temporada. Entre 8 i 30 -> ambigu (s'exclou)
DROP_TOP_QUANTILE = None      # p. ex. 0.99 per treure l'1% de preus més alts. None = no treure res

NUM_COLS = ["accommodates", "bedrooms", "beds", "n_baths", "shared_bath", "n_amenities", "log_host_listings"]
CAT_BARRIO = ["room_type", "neighbourhood_cleansed"]
CAT_DISTRITO = ["room_type", "neighbourhood_group_cleansed"]
MIN_FREQ_CAT = 10             # les categories amb < 10 pisos s'agrupen en "altres"

# Columnes a descartar (el perquè de cada grup és a la secció 2)
URL_ID_COLS = ["listing_url", "picture_url", "host_url", "host_profile_id", "host_profile_url",
               "host_picture_url", "host_name", "last_scraped", "calendar_last_scraped"]
LEAK_COLS = ["price_quote_total_price", "price_quote_price_per_night", "price_quote_raw",
             "price_quote_checkin_date", "price_quote_checkout_date", "estimated_revenue_l365d"]
REDUNDANT_COLS = ["minimum_minimum_nights", "maximum_minimum_nights", "minimum_maximum_nights",
                  "maximum_maximum_nights", "maximum_nights", "maximum_nights_avg_ntm",
                  "host_has_profile_pic", "host_identity_verified", "host_about", "host_location",
                  "calculated_host_listings_count_entire_homes", "calculated_host_listings_count_private_rooms",
                  "calculated_host_listings_count_shared_rooms", "host_listings_count",
                  "hosts_time_as_user_years", "hosts_time_as_user_months", "price", "bathrooms_text", "amenities"]

FIG_DIR, RES_DIR = Path("figures"), Path("results")
SUMMARY = {}
CRITERIO = "cotizacion"       # es fixa a main() segons el snapshot i --criterio
TAG = ""                      # sufix dels fitxers de sortida (es fixa a main())


def banner(txt):
    print("\n" + "=" * 80 + f"\n{txt}\n" + "=" * 80)


"""
================================================================================
 1 · CÀRREGA
================================================================================
"""
def cargar(path):
    banner("1 · CÀRREGA")
    df = pd.read_csv(path, low_memory=False)
    print(f"Fitxer: {path}  ->  {df.shape[0]:,} files x {df.shape[1]} columnes")
    SUMMARY["filas_total"], SUMMARY["columnas_total"] = int(df.shape[0]), int(df.shape[1])
    return df


"""
================================================================================
 2 · NETEJA
================================================================================
"""
def _parse_baths(s):
    """'1.5 baths' -> 1.5 ; 'Half-bath' -> 0.5 ; '0 baths' -> 0 ; nul -> NaN"""
    if not isinstance(s, str):
        return np.nan
    s = s.lower()
    if "half" in s:
        return 0.5
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def _n_amenities(s):
    try:
        return len(json.loads(s))
    except Exception:
        return np.nan


def limpiar(df):
    banner("2 · NETEJA")
    df = df.copy()

    # 2.1 Target: '$274.00' -> 274.0 (euros). El que no es pugui convertir queda NaN.
    df["price_eur"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[$,€]", "", regex=True), errors="coerce")
    # Les columnes price_quote_* només existeixen al 2026. Al 2025 'price' és el preu anunciat.
    if "price_quote_price_per_night" in df.columns:
        both = df["price_eur"].notna() & df["price_quote_price_per_night"].notna()
        same = (df.loc[both, "price_eur"] == df.loc[both, "price_quote_price_per_night"]).mean()
        print(f"price == price_quote_price_per_night on hi són totes dues: {same * 100:.1f}%  "
              f"(=> el preu és la cotització d'UNA estada concreta)")
    else:
        print("Sense columnes price_quote_* (snapshot 2025): 'price' és el preu anunciat per nit")

    # 2.2 Durada de l'estada cotitzada (diagnòstic i definició del mercat; NO és variable del model)
    if "price_quote_checkin_date" in df.columns:
        ci = pd.to_datetime(df["price_quote_checkin_date"], errors="coerce")
        co = pd.to_datetime(df["price_quote_checkout_date"], errors="coerce")
        df["quote_nights"] = (co - ci).dt.days
    else:
        df["quote_nights"] = np.nan

    # 2.3 Variables derivades de columnes brutes
    df["n_baths"] = df["bathrooms_text"].apply(_parse_baths)                       # 'bathrooms' està 100% buida
    df["shared_bath"] = df["bathrooms_text"].str.lower().str.contains("shared", na=False).astype(float)
    df.loc[df["bathrooms_text"].isna(), "shared_bath"] = np.nan
    df["n_amenities"] = df["amenities"].apply(_n_amenities)
    df["log_host_listings"] = np.log1p(df["calculated_host_listings_count"])      # mida del host (cua llarga)

    # 2.4 Columnes a descartar, per grups
    # 'quote_nights' es conserva encara que estigui buida (2025): la fa servir la secció 4
    candidatas = [c for c in df.columns if c != "quote_nights"]
    all_null = [c for c in candidatas if df[c].isna().all()]
    constant = [c for c in candidatas if c not in all_null and df[c].nunique(dropna=True) <= 1]
    grupos = {"100% buides": all_null, "constants": constant, "ids/URLs/dates de scrape": URL_ID_COLS,
              "FUGA (deriven del preu)": LEAK_COLS, "redundants / poca informació": REDUNDANT_COLS}
    to_drop = set()
    for nombre, cols in grupos.items():
        cols = [c for c in cols if c in df.columns]
        to_drop |= set(cols)
        print(f"  - {nombre} ({len(cols)}): {', '.join(cols)}")
    df = df.drop(columns=sorted(to_drop))
    print(f"Columnes: {SUMMARY['columnas_total']} -> {df.shape[1]} "
          f"(es mantenen text, ressenyes, disponibilitat i coordenades per a les setmanes 2-3)")
    SUMMARY["columnas_tras_limpieza"] = int(df.shape[1])
    return df


"""
================================================================================
 3 · DIAGNÒSTIC: PREUS ABSENTS  (evidència decisió 0.2)
================================================================================
"""
def diagnostico_ausentes(df):
    banner("3 · DIAGNÒSTIC · PREUS ABSENTS")
    miss = df["price_eur"].isna()
    print(f"Sense preu: {miss.sum():,} de {len(df):,} ({miss.mean() * 100:.1f}%)")
    SUMMARY["pct_sin_precio"] = round(float(miss.mean() * 100), 1)
    host_bucket = pd.cut(df["calculated_host_listings_count"], [0, 1, 4, 19, np.inf],
                         labels=["1", "2-4", "5-19", "20+"])
    grupos = [("tipus d'allotjament", df["room_type"]), ("districte", df["neighbourhood_group_cleansed"]),
              ("mida del host", host_bucket)]
    if "has_availability" in df.columns:          # al 2025 és constant i es descarta a la neteja
        grupos.insert(2, ("has_availability", df["has_availability"].fillna("NA")))
    for nombre, col in grupos:
        t = miss.groupby(col, observed=True).agg(["mean", "size"])
        t["mean"] = (t["mean"] * 100).round(1)
        print(f"\n% sense preu per {nombre}:\n{t.rename(columns={'mean': '%_sense_preu', 'size': 'n'}).to_string()}")
    print("\nSi el % canvia molt entre grups, els absents NO són aleatoris: deixeu-ho escrit al log.")
    return df[~miss].reset_index(drop=True)


"""
================================================================================
 4 · MERCAT / ABAST  (evidència decisió 0.2)
================================================================================
"""
def definir_mercado(df):
    banner(f"4 · MERCAT · turístic vs temporada (criteri: {CRITERIO})")
    # El criteri decideix quina columna defineix el mercat:
    #   'cotizacion'     -> nits de l'estada cotitzada (només existeix al 2026)
    #   'minimum_nights' -> estada mínima de l'anunci (existeix als dos anys)
    qn = df["quote_nights"] if CRITERIO == "cotizacion" else df["minimum_nights"]
    etiqueta = "nits de la cotització" if CRITERIO == "cotizacion" else "minimum_nights"

    # 4.1 Comparem definicions possibles de 'temporada' (només té sentit si hi ha cotització)
    por_min = df["minimum_nights"] >= 31                       # els NaN compten com a False (!)
    print("Files amb preu:", len(df), f"| minimum_nights nuls: {df['minimum_nights'].isna().sum():,}")
    print(f"  temporada per minimum_nights>=31 (NaN=False): {por_min.mean() * 100:.1f}%")
    if df["quote_nights"].notna().any():
        por_quote = df["quote_nights"] >= 31
        print(f"  temporada per nits de la cotització >=31     : {por_quote.mean() * 100:.1f}%")
        print(f"  => {(por_quote & ~por_min).sum():,} pisos són de temporada per la cotització "
              f"però minimum_nights els deixa com a turístics")

    # 4.2 Preu segons la columna del criteri: on canvia el règim de preus?
    bins = [0, 1, 2, 3, 7, 30, 31, 32, 1500]
    bucket = pd.cut(qn, bins)
    t = df.groupby(bucket, observed=True)["price_eur"].describe(percentiles=[.25, .5, .75])[["count", "25%", "50%", "75%"]]
    print(f"\nPreu (€/nit) segons {etiqueta}:\n", t.round(1).to_string())
    fig, ax = plt.subplots(figsize=(8, 4))
    data = [df.loc[bucket == b, "price_eur"].dropna() for b in t.index]
    ax.boxplot(data, showfliers=False)
    ax.set_xticklabels([f"{int(b.left) + 1}-{int(b.right)}" for b in t.index])
    ax.set(yscale="log", xlabel=etiqueta, ylabel="€/nit (log)", title=f"Preu segons {etiqueta}")
    FIG_DIR.mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"w1_price_by_quote_nights{TAG}.png", dpi=150); plt.close(fig)

    # 4.3 Segment (explícit, sense que els nuls es colin en cap categoria)
    df["segmento"] = np.select(
        [qn <= SHORT_MAX_NIGHTS, qn >= MIDTERM_MIN_NIGHTS, qn.notna()],
        ["turistico", "temporada", "ambiguo"], default="sin_dato")
    seg = df["segmento"].value_counts()
    print(f"\nSegments (turístic <= {SHORT_MAX_NIGHTS} nits, temporada >= {MIDTERM_MIN_NIGHTS}):\n{seg.to_string()}")
    SUMMARY["criterio_mercado"] = CRITERIO
    SUMMARY["pct_temporada"] = round(float((qn >= MIDTERM_MIN_NIGHTS).mean() * 100), 1)
    SUMMARY["segmentos"] = {k: int(v) for k, v in seg.items()}

    # 4.4 Abast del model
    scope = df[df["segmento"] == "turistico"].reset_index(drop=True)
    print(f"\nABAST: només mercat turístic -> {len(scope):,} pisos "
          f"({len(scope) / len(df) * 100:.0f}% dels que tenen preu)")
    return scope


"""
================================================================================
 5 · EXTREMS  (evidència decisió 0.2)
================================================================================
"""
def extremos(df):
    banner("5 · EXTREMS · distribució del preu")
    p = df["price_eur"]
    print(p.describe(percentiles=[.01, .5, .9, .95, .99]).round(1).to_string())
    print(f"\nPreu > 1000 €: {(p > 1000).sum()}  | > 2000 €: {(p > 2000).sum()}  | > p99: {(p > p.quantile(.99)).sum()}")
    top = df.nlargest(20, "price_eur")[["id", "name", "room_type", "property_type", "accommodates",
                                        "bedrooms", "neighbourhood_cleansed", "price_eur"]]
    RES_DIR.mkdir(exist_ok=True)
    top.to_csv(RES_DIR / f"w1_top_precios{TAG}.csv", index=False)
    print("\n10 preus més alts (hotels, grups grans, errors? reviseu-los a mà):")
    print(top.head(10).to_string(index=False))
    print("\nTipus d'allotjament entre l'1% més car:")
    print(df.loc[p > p.quantile(.99), "room_type"].value_counts().to_string())

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(p.clip(upper=p.quantile(.99)), bins=60); ax[0].set(title="Preu (tallat al p99)", xlabel="€/nit")
    ax[1].hist(np.log(p), bins=60); ax[1].set(title="log(preu)", xlabel="log(€/nit)")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"w1_price_distribution{TAG}.png", dpi=150); plt.close(fig)

    if DROP_TOP_QUANTILE:
        corte = p.quantile(DROP_TOP_QUANTILE)
        print(f"\nDROP_TOP_QUANTILE={DROP_TOP_QUANTILE}: s'eliminen {(p > corte).sum()} pisos amb preu > {corte:.0f} €")
        df = df[p <= corte].reset_index(drop=True)
    SUMMARY["precio_mediana_eur"] = float(p.median()); SUMMARY["precio_p99_eur"] = float(p.quantile(.99))
    SUMMARY["precio_max_eur"] = float(p.max()); SUMMARY["filas_modelo"] = int(len(df))
    return df


"""
================================================================================
 6 · FEATURES
================================================================================
"""
def revisar_features(df):
    banner("6 · FEATURES")
    cols = NUM_COLS + sorted(set(CAT_BARRIO + CAT_DISTRITO))
    t = pd.DataFrame({"%nuls": (df[cols].isna().mean() * 100).round(1), "valors_diferents": df[cols].nunique()})
    print(t.to_string())
    vc = df["neighbourhood_cleansed"].value_counts()
    print(f"\nBarris: {len(vc)} | mediana de pisos per barri: {vc.median():.0f} | barris amb < {MIN_FREQ_CAT} pisos: {(vc < MIN_FREQ_CAT).sum()}")
    dup = df.duplicated(["host_id", "neighbourhood_cleansed", "room_type", "accommodates", "bedrooms", "price_eur"]).sum()
    print(f"Anuncis gairebé idèntics (mateix host, barri, tipus, capacitat, habitacions i preu): {dup:,}")
    SUMMARY["anuncios_casi_identicos"] = int(dup)
    SUMMARY["hosts_distintos"] = int(df[GROUP_COL].nunique())


"""
================================================================================
 7 · MODELS (definicions)  -- es fan servir a les seccions 7 i 8
================================================================================
"""
def make_ridge(cat_cols, alpha=1.0):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=MIN_FREQ_CAT), cat_cols),
    ])
    return Pipeline([("prep", prep), ("reg", Ridge(alpha=alpha))])


def pred_mediana(train, test, keys):
    """Mediana de log(preu) per grup, calculada NOMÉS amb train. Si el grup no existeix, passa al tipus i després a la global."""
    tr = train.assign(lp=np.log(train["price_eur"]))
    m1 = test[keys].merge(tr.groupby(keys)["lp"].median().rename("m").reset_index(), on=keys, how="left")["m"].to_numpy()
    m2 = test[["room_type"]].merge(tr.groupby("room_type")["lp"].median().rename("m").reset_index(),
                                    on="room_type", how="left")["m"].to_numpy()
    return np.exp(np.where(np.isnan(m1), np.where(np.isnan(m2), tr["lp"].median(), m2), m1))


MODELOS = ["mediana_global", "mediana_barrio_tipo", "ridge_log_barrio", "ridge_log_distrito", "ridge_precio_barrio"]


def fit_predict(nombre, train, test):
    """Retorna (prediccions en €, model_ridge_o_None)."""
    if nombre == "mediana_global":
        return np.full(len(test), np.exp(np.log(train["price_eur"]).median())), None
    if nombre == "mediana_barrio_tipo":
        return pred_mediana(train, test, ["neighbourhood_cleansed", "room_type"]), None
    cat = CAT_DISTRITO if nombre == "ridge_log_distrito" else CAT_BARRIO
    if nombre.startswith("ridge_log"):
        m = make_ridge(cat).fit(train[NUM_COLS + cat], np.log(train["price_eur"]))
        return np.exp(m.predict(test[NUM_COLS + cat])), m
    if nombre == "ridge_precio_barrio":   # alternativa SENSE log: serveix per justificar la transformació
        m = make_ridge(cat).fit(train[NUM_COLS + cat], train["price_eur"])
        return m.predict(test[NUM_COLS + cat]), m
    raise ValueError(nombre)


def metricas(y, pred):
    # Evita el log de negatius si el Ridge sense log prediu < 0. COMPTE: per a 'ridge_precio_barrio' això
    # infla les mètriques en log (moltes prediccions queden en 1 €); compareu-lo només amb el MAE_eur.
    pred = np.clip(pred, 1.0, None)
    return {"RMSE_log": np.sqrt(mean_squared_error(np.log(y), np.log(pred))),
            "MAE_log": mean_absolute_error(np.log(y), np.log(pred)),
            "R2_log": r2_score(np.log(y), np.log(pred)),
            "MAE_eur": mean_absolute_error(y, pred), "MedAE_eur": median_absolute_error(y, pred)}


"""
================================================================================
 7 · SPLIT  (evidència decisió 0.3): aleatori vs agrupat per host_id
================================================================================
"""
def comparar_splits(df):
    banner("7 · SPLIT · aleatori vs agrupat per host_id")
    splitters = {"aleatorio": ShuffleSplit(N_REPEATS, test_size=TEST_SIZE, random_state=SEED),
                 "agrupado_host": GroupShuffleSplit(N_REPEATS, test_size=TEST_SIZE, random_state=SEED)}
    rows = []
    for sname, sp in splitters.items():
        groups = df[GROUP_COL] if sname == "agrupado_host" else None   # ShuffleSplit ignora groups
        for rep, (tr, te) in enumerate(sp.split(df, groups=groups)):
            train, test = df.iloc[tr], df.iloc[te]
            comp = len(set(train[GROUP_COL]) & set(test[GROUP_COL]))
            frac = 100 * test[GROUP_COL].isin(set(train[GROUP_COL])).mean()
            for m in MODELOS:
                pred, _ = fit_predict(m, train, test)
                rows.append({"split": sname, "rep": rep, "modelo": m, "hosts_compartidos": comp,
                             "%test_con_host_en_train": frac, **metricas(test["price_eur"].to_numpy(), pred)})
    res = pd.DataFrame(rows)
    RES_DIR.mkdir(exist_ok=True)
    res.to_csv(RES_DIR / f"w1_split_comparison{TAG}.csv", index=False)
    cols = ["hosts_compartidos", "%test_con_host_en_train", "RMSE_log", "MAE_log", "MAE_eur", "MedAE_eur"]
    g = res.groupby(["split", "modelo"])[cols]
    out = g.mean().round(3).join(g.std().round(3).add_suffix("_std")[["RMSE_log_std", "MAE_eur_std"]])
    print(f"Mitjana de {N_REPEATS} repeticions (i desviació típica de RMSE_log i MAE_eur):\n{out.to_string()}")

    # Resum de la fuga: quant 'millora' el model amb el split aleatori
    m = "ridge_log_barrio"
    a = res[(res.split == "aleatorio") & (res.modelo == m)]["RMSE_log"].mean()
    b = res[(res.split == "agrupado_host") & (res.modelo == m)]["RMSE_log"].mean()
    print(f"\n{m}: RMSE_log aleatori={a:.3f} vs agrupat={b:.3f}  (diferència {b - a:+.3f})")
    SUMMARY["split_rmse_log_aleatorio"], SUMMARY["split_rmse_log_agrupado"] = round(float(a), 3), round(float(b), 3)
    SUMMARY["pct_test_con_host_en_train_aleatorio"] = round(float(res[res.split == "aleatorio"]["%test_con_host_en_train"].mean()), 1)


def split_definitivo(df):
    tr, te = next(GroupShuffleSplit(1, test_size=TEST_SIZE, random_state=SEED).split(df, groups=df[GROUP_COL]))
    train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    assert not set(train[GROUP_COL]) & set(test[GROUP_COL]), "Hi ha hosts compartits entre train i test!"
    print(f"\nSPLIT DEFINITIU (seed={SEED}): train={len(train):,}  test={len(test):,}  hosts compartits=0")
    ids = pd.concat([train[["id"]].assign(set="train"), test[["id"]].assign(set="test")])
    ids.to_csv(RES_DIR / f"w1_split_ids{TAG}.csv", index=False)
    SUMMARY["train"], SUMMARY["test"] = int(len(train)), int(len(test))
    return train, test


"""
================================================================================
 8 · MODELS · avaluació al split definitiu
================================================================================
"""
def evaluar(train, test):
    banner("8 · MODELS · baselines al split definitiu (agrupat per host)")
    y = test["price_eur"].to_numpy()
    filas, preds, modelos = [], {}, {}
    for m in MODELOS:
        pred, mod = fit_predict(m, train, test)
        preds[m], modelos[m] = pred, mod
        filas.append({"modelo": m, **metricas(y, pred)})
    t = pd.DataFrame(filas).set_index("modelo").round(3)
    print(t.to_string())
    t.to_csv(RES_DIR / f"w1_metrics_final{TAG}.csv")
    SUMMARY["metricas_final"] = t.to_dict("index")

    # Què fa car un pis? Coeficients del Ridge de referència (variables estandarditzades)
    mod = modelos["ridge_log_barrio"]
    nombres = mod.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(mod.named_steps["reg"].coef_, index=nombres).sort_values()
    print("\nRidge de referència · efecte sobre log(preu) (+ encareix, - abarateix):")
    print("  Més negatius:", ", ".join(f"{k}={v:+.2f}" for k, v in coef.head(6).items()))
    print("  Més positius:", ", ".join(f"{k}={v:+.2f}" for k, v in coef.tail(6).items()))
    return preds


"""
================================================================================
 9 · ERRORS · on falla el model?
================================================================================
"""
def analizar_errores(test, preds, modelo="ridge_log_barrio"):
    banner(f"9 · ERRORS · {modelo}")
    t = test[["id", "name", "neighbourhood_cleansed", "neighbourhood_group_cleansed", "room_type",
              "accommodates", "bedrooms", "calculated_host_listings_count", "price_eur"]].copy()
    t["pred"] = np.clip(preds[modelo], 1, None).round(1)
    t["err_eur"] = (t["pred"] - t["price_eur"]).round(1)
    t["err_pct"] = (100 * t["err_eur"] / t["price_eur"]).round(0)
    t["err_log"] = np.log(t["pred"]) - np.log(t["price_eur"])
    t.drop(columns="err_log").to_csv(RES_DIR / f"w1_errors{TAG}.csv", index=False)

    show = ["id", "name", "neighbourhood_cleansed", "room_type", "accommodates", "bedrooms", "price_eur", "pred", "err_pct"]
    print("Les 5 SOBREprediccions més grans (prediu molt més que el preu real):")
    print(t.nlargest(5, "err_eur")[show].to_string(index=False))
    print("\nLes 5 INFRAprediccions més grans (el preu real és molt més alt):")
    print(t.nsmallest(5, "err_eur")[show].to_string(index=False))

    # Error per subgrup: falla més en algun tipus d'anunci?
    def tabla(col, nombre):
        g = t.groupby(col, observed=True).agg(n=("err_log", "size"), sesgo_log=("err_log", "mean"),
                                              MAE_log=("err_log", lambda s: s.abs().mean()),
                                              MAE_eur=("err_eur", lambda s: s.abs().mean())).round(3)
        print(f"\nError per {nombre} (sesgo_log>0: sobreprediu, <0: infraprediu):\n{g.to_string()}")
    tabla("room_type", "tipus d'allotjament")
    tabla("neighbourhood_group_cleansed", "districte")
    tabla(pd.qcut(t["price_eur"], 5, duplicates="drop"), "quintil de preu real")
    tabla(pd.cut(t["calculated_host_listings_count"], [0, 1, 4, 19, np.inf], labels=["1", "2-4", "5-19", "20+"]),
          "mida del host")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(np.log(t["price_eur"]), np.log(t["pred"]), s=6, alpha=.35)
    lim = [np.log(t["price_eur"]).min(), np.log(t["price_eur"]).max()]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(xlabel="log(preu real)", ylabel="log(preu predit)", title=f"{modelo} · test")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"w1_pred_vs_real{TAG}.png", dpi=150); plt.close(fig)


"""
================================================================================
 10 · RESUM · xifres per al decision log
================================================================================
"""
def resumen():
    banner("10 · RESUM · xifres per copiar al README (decision log)")
    for k, v in SUMMARY.items():
        if k != "metricas_final":
            print(f"  {k}: {v}")
    (RES_DIR / f"w1_summary{TAG}.json").write_text(json.dumps(SUMMARY, indent=2, ensure_ascii=False))
    print(f"\nDesat: {RES_DIR}/ (mètriques, errors, ids del split, resum) i {FIG_DIR}/ (gràfics)")


"""
================================================================================
 MAIN · ordre d'execució
================================================================================
"""
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/2026-09-17/listings.csv.gz")
    ap.add_argument("--criterio", choices=["cotizacion", "minimum_nights"], default=None,
                    help="Com es defineix el mercat. Per defecte: la cotització si existeix (2026); si no, minimum_nights (2025)")
    args = ap.parse_args()

    global CRITERIO, TAG
    df = cargar(args.data)                  # 1
    df = limpiar(df)                        # 2
    tiene_cotizacion = df["quote_nights"].notna().any()
    CRITERIO = args.criterio or ("cotizacion" if tiene_cotizacion else "minimum_nights")
    if CRITERIO == "cotizacion" and not tiene_cotizacion:
        raise SystemExit("Aquest snapshot no té columnes price_quote_*: feu servir --criterio minimum_nights")
    # Sufix dels fitxers de sortida. Sense sufix = execució de referència de la setmana 1 (2026 + cotització)
    anyo = "2025" if "2025" in str(args.data) else "2026"
    TAG = "" if (anyo == "2026" and CRITERIO == "cotizacion") else f"_{anyo}_{CRITERIO}"
    print(f"Snapshot {anyo} · criteri de mercat: {CRITERIO} · sufix de les sortides: '{TAG}'")

    df = diagnostico_ausentes(df)           # 3  (retorna només les files amb preu)
    df = definir_mercado(df)                # 4  (retorna només el mercat turístic)
    df = extremos(df)                       # 5
    revisar_features(df)                    # 6
    comparar_splits(df)                     # 7
    train, test = split_definitivo(df)      # 7
    preds = evaluar(train, test)            # 8
    analizar_errores(test, preds)           # 9
    resumen()                               # 10


if __name__ == "__main__":
    main()
