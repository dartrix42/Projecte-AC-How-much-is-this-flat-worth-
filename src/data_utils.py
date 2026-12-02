"""
Funcions comunes de càrrega i neteja per als dos snapshots (2025 i 2026).

Cada funció fa UNA cosa i retorna un DataFrame nou. Cap funció mira el test:
aquí només es transforma cada fila amb informació de la mateixa fila (no hi ha fuga).
"""
import json
import re

import numpy as np
import pandas as pd

# Plaça Catalunya: referència del "centre" per a la distància
CENTRE_LAT, CENTRE_LON = 41.3870, 2.1700
KM_PER_GRAU_LAT = 111.0
KM_PER_GRAU_LON = 111.0 * np.cos(np.radians(CENTRE_LAT))  # ~83 km: a Barcelona un grau de longitud és més curt

TURISTIC_MAX_NITS = 7
TEMPORADA_MIN_NITS = 31


def _banys(text):
    """'1.5 baths' -> 1.5 ; 'Half-bath' -> 0.5 ; sense text -> NaN."""
    if not isinstance(text, str):
        return np.nan
    if "half" in text.lower():
        return 0.5
    m = re.search(r"\d+(\.\d+)?", text)
    return float(m.group()) if m else np.nan


def _n_amenities(text):
    try:
        return len(json.loads(text))
    except (TypeError, ValueError):
        return np.nan


def carregar_snapshot(path, any_snapshot):
    """Llegeix un CSV, neteja el preu i afegeix les variables comunes als dos anys."""
    df = pd.read_csv(path, low_memory=False)
    df["snapshot"] = str(any_snapshot)

    # Preu: '$1,274.00' -> 1274.0. El que no es pugui convertir queda NaN.
    df["preu"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")

    # Noches de la cotització: només existeixen al 2026 (al 2025 quedarà NaN)
    if "price_quote_checkin_date" in df.columns:
        entrada = pd.to_datetime(df["price_quote_checkin_date"], errors="coerce")
        sortida = pd.to_datetime(df["price_quote_checkout_date"], errors="coerce")
        df["nits_cotitzacio"] = (sortida - entrada).dt.days
    else:
        df["nits_cotitzacio"] = np.nan

    # Banys: la columna 'bathrooms' està 100% buida al 2026, per això SEMPRE es treu del text
    df["n_banys"] = df["bathrooms_text"].apply(_banys)
    df["bany_compartit"] = df["bathrooms_text"].str.contains("shared", case=False, na=False).astype(float)
    df.loc[df["bathrooms_text"].isna(), "bany_compartit"] = np.nan
    df["n_amenities"] = df["amenities"].apply(_n_amenities)

    # Ubicació en km respecte a Plaça Catalunya: així la distància euclidiana és distància real
    df["x_km"] = (df["longitude"] - CENTRE_LON) * KM_PER_GRAU_LON
    df["y_km"] = (df["latitude"] - CENTRE_LAT) * KM_PER_GRAU_LAT
    df["dist_centre_km"] = np.hypot(df["x_km"], df["y_km"])
    return df


def segment(nits):
    """Classifica una sèrie de nits en turístic / ambigu / temporada. Els NaN queden com a 'desconegut'."""
    return pd.Series(np.select(
        [nits <= TURISTIC_MAX_NITS, nits >= TEMPORADA_MIN_NITS, nits.notna()],
        ["turistic", "temporada", "ambigu"], default="desconegut"), index=nits.index)


def taula_criteris_mercat(df_2026):
    """Compara, al 2026, el segment segons la cotització i segons minimum_nights (evidència per al decision log)."""
    amb_preu = df_2026[df_2026["preu"] > 0]
    return pd.crosstab(segment(amb_preu["nits_cotitzacio"]).rename("segons_cotitzacio"),
                       segment(amb_preu["minimum_nights"]).rename("segons_minimum_nights"),
                       margins=True, margins_name="total")


def filtrar_mercat_turistic(df, criteri):
    """Treu preus nuls o <= 0 i es queda amb el mercat turístic segons el criteri ('cotitzacio' o 'minimum_nights')."""
    columna = {"cotitzacio": "nits_cotitzacio", "minimum_nights": "minimum_nights"}[criteri]
    df = df[df["preu"] > 0]
    return df[segment(df[columna]) == "turistic"].reset_index(drop=True)
