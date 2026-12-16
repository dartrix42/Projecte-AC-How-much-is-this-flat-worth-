"""
Funcions comunes de càrrega i neteja per als dos snapshots (2025 i 2026).

Cada funció fa UNA cosa i retorna un DataFrame nou. Cap funció mira el test:
aquí només es transforma cada fila amb informació de la mateixa fila (no hi ha fuga).

Novetat W3 (correcció del professor sobre el pes de les amenities):
  * `n_amenities` comptava totes les amenities igual (una piscina = un assecador de cabell).
    Ara cada amenity que importa és una variable pròpia (`am_*`) i el MODEL n'aprèn el pes.
  * Els banys i les habitacions es donen també en relatiu a la capacitat (2 banys per a 2 o per a 10 persones).
  * La centralitat és una variable explícita (`log_dist_centre`) i es pot creuar amb les amenities
    (`afegir_interaccions`): una piscina no val igual al centre que a la perifèria.
  * Valoracions dels hostes (decisió 2.1): `review_scores_*` més `sense_valoracions`, que marca els pisos sense
    cap ressenya (pisos nous). Els NaN s'omplen dins del Pipeline de cada model, no aquí.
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


# ----------------------------------------------------------------------------
# AMENITIES: una variable 0/1 per cada amenity que pot afectar el preu.
# Al CSV hi ha ~1.500 noms diferents ("Shared outdoor pool - available seasonally, rooftop", "Free washer – in unit"...),
# per això cada variable és un regex que agrupa totes les variants. Es compara contra el text JSON en minúscules,
# on cada amenity va entre cometes dobles.
# ----------------------------------------------------------------------------
AMENITIES_CLAU = {
    # exterior / premium
    "piscina":      r'\bpool\b(?! table)(?! view)',
    "jacuzzi_sauna": r'hot tub|jacuzzi|sauna',
    "gimnas":       r'\bgym\b',
    "vista_mar":    r'(?:sea|ocean|beach|harbor|marina|bay) view|waterfront',
    "balco":        r'patio or balcony',
    "parking":      r'parking[^"]*on premises|residential garage',
    # confort bàsic de la vivenda
    "aire_acond":   r'air conditioning',
    "calefaccio":   r'heating',
    "ascensor":     r'"elevator"',
    "rentadora":    r'(?<!dish)washer',
    "assecadora":   r'"(?:free |paid )?dryer',
    "rentaplats":   r'dishwasher',
    "tv":           r'"[^"]*\btv\b|hdtv',
    "cuina":        r'"kitchen"',
    # servei / gestió (separen pisos de particulars de pisos tipus hotel)
    "serveis_hotel": r'building staff|housekeeping|breakfast',
    "entrada_privada": r'private entrance',
    "self_checkin": r'self check-in',
    "espai_treball": r'dedicated workspace',
}
AM_COLS = [f"am_{k}" for k in AMENITIES_CLAU]
AM_LUXE = ["am_piscina", "am_jacuzzi_sauna", "am_gimnas", "am_vista_mar", "am_balco", "am_parking"]
AM_CONFORT = ["am_aire_acond", "am_calefaccio", "am_ascensor", "am_rentadora", "am_assecadora", "am_rentaplats"]


def afegir_amenities(df):
    """Afegeix una columna am_<nom> (0/1) per cada amenity clau. Si l'anunci no té llista d'amenities, NaN."""
    df = df.copy()
    text = df["amenities"].str.lower()
    for nom, patro in AMENITIES_CLAU.items():
        df[f"am_{nom}"] = text.str.contains(patro, regex=True).astype(float).where(text.notna())
    df["idx_luxe"] = df[AM_LUXE].sum(axis=1, min_count=1)
    df["idx_confort"] = df[AM_CONFORT].sum(axis=1, min_count=1)
    return df


def afegir_relatives(df):
    """Banys, habitacions i llits en relatiu a la capacitat, i centralitat. Tot ve de la mateixa fila."""
    df = df.copy()
    cap = df["accommodates"].clip(lower=1)
    # En una habitació amb bany compartit, 'n_banys' és el bany del pis: no és un bany privat
    df["banys_privats"] = df["n_banys"].where(df["bany_compartit"] != 1, 0.0)
    df["banys_per_persona"] = df["n_banys"] / cap
    df["hab_per_persona"] = df["bedrooms"] / cap
    df["persones_per_llit"] = cap / df["beds"].clip(lower=1)
    df["log_accommodates"] = np.log(cap)
    df["log_dist_centre"] = np.log1p(df["dist_centre_km"])
    df["log_host_listings"] = np.log1p(df["calculated_host_listings_count"])
    return df


# Valoracions dels hostes (decisió 2.1). Un pis sense cap ressenya no té valoració (NaN): no l'omplim aquí,
# sinó dins del Pipeline de cada model (amb el train de cada fold). 'sense_valoracions' fa explícit que el pis
# no té historial, perquè tots els models (també el Ridge) puguin aprendre'n l'efecte.
VAL_COLS = ["review_scores_rating", "review_scores_location", "review_scores_cleanliness", "sense_valoracions"]


def afegir_valoracions(df):
    """sense_valoracions = 1 si l'anunci no té cap valoració (anunci nou o que no s'ha llogat mai)."""
    df = df.copy()
    df["sense_valoracions"] = df["review_scores_rating"].isna().astype(float)
    return df


# Termes producte per al model lineal (els arbres ja fan aquestes interaccions sols).
# Només amb la centralitat: a la W3 les interaccions amb la capacitat empitjoraven el Ridge i s'han descartat.
INTERACCIONS_CENTRE = ["am_piscina", "am_balco", "am_aire_acond", "am_ascensor", "am_parking", "idx_luxe"]
INT_COLS = [f"x_{c}_dist" for c in INTERACCIONS_CENTRE]


def afegir_interaccions(df):
    """x_<amenity>_dist = amenity * log(distància al centre): deixa que el Ridge doni a una piscina
    un pes diferent al centre que a la perifèria."""
    df = df.copy()
    for c in INTERACCIONS_CENTRE:
        df[f"x_{c}_dist"] = df[c] * df["log_dist_centre"]
    return df


def carregar_snapshot(path, any_snapshot):
    """Llegeix un CSV, neteja el preu i afegeix les variables comunes als dos anys."""
    df = pd.read_csv(path, low_memory=False)
    df["snapshot"] = str(any_snapshot)

    # Preu: '$1,274.00' -> 1274.0. El que no es pugui convertir queda NaN.
    df["preu"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")

    # Nits de la cotització: només existeixen al 2026 (al 2025 quedarà NaN)
    if "price_quote_checkin_date" in df.columns:
        entrada = pd.to_datetime(df["price_quote_checkin_date"], errors="coerce")
        sortida = pd.to_datetime(df["price_quote_checkout_date"], errors="coerce")
        df["nits_cotitzacio"] = (sortida - entrada).dt.days
    else:
        df["nits_cotitzacio"] = np.nan
    return afegir_variables(df)


def afegir_variables(df):
    """Variables del model a partir de les columnes originals d'Inside Airbnb. Només fa servir la mateixa fila,
    per això també serveix per a un pis nou que no és al CSV (l'estimador de la W4)."""
    df = df.copy()
    # Banys: la columna 'bathrooms' està 100% buida al 2026, per això SEMPRE es treu del text
    df["n_banys"] = df["bathrooms_text"].apply(_banys)
    df["bany_compartit"] = df["bathrooms_text"].str.contains("shared", case=False, na=False).astype(float)
    df.loc[df["bathrooms_text"].isna(), "bany_compartit"] = np.nan
    df["n_amenities"] = df["amenities"].apply(_n_amenities)

    # Ubicació en km respecte a Plaça Catalunya: així la distància euclidiana és distància real
    df["x_km"] = (df["longitude"] - CENTRE_LON) * KM_PER_GRAU_LON
    df["y_km"] = (df["latitude"] - CENTRE_LAT) * KM_PER_GRAU_LAT
    df["dist_centre_km"] = np.hypot(df["x_km"], df["y_km"])

    df = afegir_amenities(df)
    df = afegir_relatives(df)
    df = afegir_interaccions(df)
    df = afegir_valoracions(df)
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
