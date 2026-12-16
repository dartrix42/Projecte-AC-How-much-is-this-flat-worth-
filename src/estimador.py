"""
PRODUCTE FINAL · Estimador del preu per nit d'un pis turístic de Barcelona, amb interval de predicció.

Abans cal entrenar el model una vegada:  python src/run_w4.py --pas producte
Exemples (des de l'arrel del repo):
    python src/estimador.py --barri "la Dreta de l'Eixample" --persones 4 --habitacions 2 --llits 2 --banys 1 \\
        --amenities aire_acond,ascensor,rentadora,cuina,balco --valoracio 4.8
    python src/estimador.py --lat 41.3809 --lon 2.1897 --persones 2 --habitacions 1 --llits 1 --banys 1   # pis nou
    python src/estimador.py --llista-barris

Model: mitjana Ridge + HistGB (decisió 2.2b) entrenada amb tot el mercat turístic del 2026.
Interval: conformal del 80 %, més ample per als pisos sense valoració (decisió 3.3).
Atenció: el preu és al nivell del snapshot 2026 (preu d'una cotització). La decisió 3.2 mostra que d'un any
a l'altre el nivell de preus canvia molt: per fer-lo servir en un altre moment cal reentrenar-lo amb dades recents.
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.path import Path as Poligon

sys.path.insert(0, str(Path(__file__).parent))
from data_utils import AMENITIES_CLAU, afegir_variables  # noqa: E402

MODEL = Path("models/estimador.joblib")
GEOJSON = "data/2026-09-17/neighbourhoods.geojson"

# Un nom d'amenity en anglès (com a Inside Airbnb) que activa cada variable am_* del model
NOM_AMENITY = {
    "piscina": "Pool", "jacuzzi_sauna": "Hot tub", "gimnas": "Gym", "vista_mar": "Sea view",
    "balco": "Patio or balcony", "parking": "Free parking on premises", "aire_acond": "Air conditioning",
    "calefaccio": "Heating", "ascensor": "Elevator", "rentadora": "Washer", "assecadora": "Dryer",
    "rentaplats": "Dishwasher", "tv": "TV", "cuina": "Kitchen", "serveis_hotel": "Building staff",
    "entrada_privada": "Private entrance", "self_checkin": "Self check-in", "espai_treball": "Dedicated workspace",
}
assert set(NOM_AMENITY) == set(AMENITIES_CLAU)


def barri_de(lat, lon):
    """Barri que conté el punt (lat, lon), segons els polígons oficials."""
    for f in json.load(open(GEOJSON))["features"]:
        geom = f["geometry"]
        anells = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
        if any(Poligon(np.array(a)).contains_point((lon, lat)) for a in anells):
            return f["properties"]["neighbourhood"]
    return None


def construir_pis(a, info):
    coords = info["coords_barri"]
    if a.lat is not None and a.lon is not None:
        lat, lon = a.lat, a.lon
        barri = a.barri or barri_de(lat, lon)
        if barri is None:
            raise SystemExit("Aquest punt no és dins de cap barri de Barcelona.")
    else:
        if a.barri not in coords.index:
            proposta = [b for b in coords.index if (a.barri or "").lower() in b.lower()] or \
                difflib.get_close_matches(a.barri or "", coords.index, n=3)
            raise SystemExit(f"Barri desconegut: {a.barri!r}. Potser: {proposta}. Vegeu --llista-barris.")
        barri = a.barri
        lat, lon = coords.loc[barri, ["latitude", "longitude"]]   # punt típic del barri (mediana dels anuncis)

    amenities = [x.strip() for x in a.amenities.split(",") if x.strip()] if a.amenities else []
    desconegudes = set(amenities) - set(NOM_AMENITY)
    if desconegudes:
        raise SystemExit(f"Amenities desconegudes: {sorted(desconegudes)}. Opcions: {sorted(NOM_AMENITY)}")
    pis = pd.DataFrame([{
        "latitude": lat, "longitude": lon, "neighbourhood_cleansed": barri,
        "room_type": "Entire home/apt" if a.tipus == "pis" else "Private room",
        "accommodates": a.persones, "bedrooms": a.habitacions, "beds": a.llits,
        "bathrooms_text": f"{a.banys:g} {'shared ' if a.bany_compartit else ''}baths",
        "amenities": json.dumps([NOM_AMENITY[x] for x in amenities]),
        "calculated_host_listings_count": a.host_anuncis,
        "review_scores_rating": a.valoracio, "review_scores_location": a.valoracio,
        "review_scores_cleanliness": a.valoracio,
    }])
    pis = afegir_variables(pis)
    # Als anuncis reals la llista d'amenities és llarga (detalls com "Hair dryer"): el recompte total
    # no pot ser només el de les amenities clau, o el pis semblaria molt pitjor equipat del que és.
    pis["n_amenities"] = a.n_amenities or max(len(amenities), info["n_amenities_mediana"])
    return pis, barri


def main():
    ap = argparse.ArgumentParser(description="Estimador del preu per nit d'un Airbnb turístic a Barcelona")
    ap.add_argument("--barri"); ap.add_argument("--lat", type=float); ap.add_argument("--lon", type=float)
    ap.add_argument("--tipus", choices=["pis", "habitacio"], default="pis")
    ap.add_argument("--persones", type=int, default=2); ap.add_argument("--habitacions", type=float, default=1)
    ap.add_argument("--llits", type=float, default=1); ap.add_argument("--banys", type=float, default=1)
    ap.add_argument("--bany-compartit", action="store_true")
    ap.add_argument("--amenities", default="", help="llista separada per comes: " + ",".join(NOM_AMENITY))
    ap.add_argument("--n-amenities", type=int, help="recompte total d'amenities (per defecte, la mediana del mercat)")
    ap.add_argument("--valoracio", type=float, help="valoració mitjana 0-5; sense aquest valor és un pis nou")
    ap.add_argument("--host-anuncis", type=int, default=1, help="anuncis que gestiona el host")
    ap.add_argument("--llista-barris", action="store_true")
    a = ap.parse_args()

    if not MODEL.exists():
        raise SystemExit("No hi ha model entrenat. Executeu primer: python src/run_w4.py --pas producte")
    info = joblib.load(MODEL)
    if a.llista_barris:
        print("\n".join(info["coords_barri"].index)); return
    if a.barri is None and (a.lat is None or a.lon is None):
        raise SystemExit("Indiqueu --barri o bé --lat i --lon.")

    pis, barri = construir_pis(a, info)
    comp = {nom: m.predict(pis) for nom, m in info["models"].items()}   # Ridge i HistGB, en log
    pred = float(np.mean(list(comp.values())))
    grup = "sense valoració" if a.valoracio is None else "amb valoració"
    q = info["amplada_log"].get(grup, info["amplada_log"]["global"])
    print(f"\nBarri: {barri} · {a.persones} persones, {a.habitacions:g} hab., {a.llits:g} llits, {a.banys:g} bany(s)"
          f" · {grup}")
    print(f"Preu estimat: {np.exp(pred):.0f} €/nit")
    print(f"Interval del {info['nivell']:.0%}: {np.exp(pred - q):.0f} – {np.exp(pred + q):.0f} €/nit")
    print(f"  (Ridge {np.exp(comp['ridge_barri'][0]):.0f} €, HistGB {np.exp(comp['hist_gb'][0]):.0f} €)")
    if abs(comp["ridge_barri"][0] - comp["hist_gb"][0]) > np.log(1.5):
        print("  Avís: els dos models discrepen més d'un 50 %. Pis poc habitual al mercat: desconfieu de l'estimació.")


if __name__ == "__main__":
    main()
