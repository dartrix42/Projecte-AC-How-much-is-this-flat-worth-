# Què fem amb cada columna del CSV

Inventari de les **90 columnes** del snapshot 2026 (`data/2026-09-17/listings.csv.gz`) i de què fa el nostre codi amb cadascuna. El snapshot 2025 té 79 d'aquestes columnes (cap de pròpia): les 11 que només existeixen al 2026 estan marcades amb **(només 2026)**.

Regla general: una columna entra al model només si (1) existeix i té dades als dos snapshots, (2) no es calcula a partir del preu ni de les reserves (fuga) i (3) la tindríem per a un pis nou que encara no s'ha llogat. El percentatge de nuls és del 2026.

## Resum

| Grup | Columnes | Què en fem |
|---|---|---|
| 1. Target | 1 | `price` → `preu` (€/nit) |
| 2. Definició del mercat | 3 | Decideixen quins anuncis entren; no són variables del model |
| 3. Variables del model (directes o transformades) | 13 | Model final, conjunt D |
| 4. Identificadors i control | 6 | Agrupar la validació, traçar errors, analitzar Acomodis; mai com a variable |
| 5. Fuga | 4 | Descartades: es calculen a partir del preu |
| 6. Buides al 2026 | 13 | Descartades |
| 7. Constants | 2 | Descartades |
| 8. URLs, imatges i metadades del scrape | 8 | Descartades |
| 9. Redundants | 17 | Descartades: repeteixen informació d'una altra columna |
| 10. Disponibles però no usades | 23 | Descartades per decisió (motiu a la taula) |
| **Total** | **90** | |

## 1. Target

| Columna | Nuls | Què en fem | Per què |
|---|---|---|---|
| `price` | 17,2 % | Es converteix a número (`"$1,274.00"` → 1274) i és el target, `preu`. El model aprèn `log(preu)`. Els anuncis sense preu s'exclouen | Al 2026 és el preu per nit d'una cotització concreta; al 2025, el preu anunciat (decisió 0.1). Els absents no són aleatoris (decisió 0.2) |

## 2. Definició del mercat (no són variables del model)

| Columna | Nuls | Què en fem | Per què |
|---|---|---|---|
| `price_quote_checkin_date` **(només 2026)** | 11,9 % | Amb la de sortida, calcula `nits_cotitzacio` | Defineix el mercat turístic (≤ 7 nits) a l'execució de referència (decisió 0.2) |
| `price_quote_checkout_date` **(només 2026)** | 11,9 % | Ídem | Ídem |
| `minimum_nights` | 13,4 % | Criteri de mercat al 2025 i criteri comú opcional al 2026 (`--criteri minimum_nights`) | És l'única forma de separar els mercats al 2025. No és variable del model: després de filtrar el mercat turístic quasi no varia |

## 3. Variables del model

| Columna | Nuls | Què en fem | Variables que en surten |
|---|---|---|---|
| `accommodates` | 0 % | Directa i per normalitzar altres variables | `accommodates`, `hab_per_persona`, `banys_per_persona`, `persones_per_llit` |
| `bedrooms` | 0 % | Directa i relativa | `bedrooms`, `hab_per_persona` |
| `beds` | 2,7 % | Directa i relativa. Els nuls s'omplen dins del Pipeline | `beds`, `persones_per_llit` |
| `bathrooms_text` | 0,1 % | Es parseja el text (`"1.5 shared baths"`) | `n_banys`, `bany_compartit`, `banys_privats`, `banys_per_persona` |
| `room_type` | 0 % | Categòrica (one-hot) | `room_type` |
| `neighbourhood_cleansed` | 0 % | Categòrica (one-hot; els barris amb < 10 anuncis s'agrupen) | `neighbourhood_cleansed` |
| `latitude` | 0 % | Es passa a km respecte a Plaça Catalunya | `x_km`, `y_km`, `dist_centre_km`, `log_dist_centre` |
| `longitude` | 0 % | Ídem (corregint per la latitud: a Barcelona 1° de longitud ≈ 83 km) | Ídem |
| `amenities` | 0 % | Llista JSON: es compten i es busquen 18 amenities amb regex | `n_amenities` i 18 `am_*` (decisió 2.1) |
| `calculated_host_listings_count` | 0 % | Log de la mida del host | `log_host_listings` |
| `review_scores_rating` | 21,7 % | Directa. Els nuls s'omplen dins del Pipeline | `review_scores_rating`, `sense_valoracions` (decisió 2.1b) |
| `review_scores_location` | 21,7 % | Directa | `review_scores_location` |
| `review_scores_cleanliness` | 21,7 % | Directa | `review_scores_cleanliness` |

Els nuls de les valoracions (21,7 % al CSV) són anuncis sense cap ressenya; dins del mercat turístic són el 9,9 %.

## 4. Identificadors i control (mai com a variable del model)

| Columna | Què en fem | Per què |
|---|---|---|
| `id` | Traçar cada anunci: ids del split, taules d'errors | Identificador únic |
| `host_id` | **Agrupar la validació** (`GroupKFold`): cap host és a train i a validació alhora | Hi ha hosts amb molts anuncis quasi idèntics (decisió 0.3). Com a variable, el model memoritzaria el host |
| `host_name` | Només per identificar Acomodis a les anàlisis (decisió 2.2) | No és informació d'un pis nou |
| `name` | Només a les taules d'errors, per poder llegir quin pis és | Text lliure; vegeu `description` al grup 10 |
| `property_type` | Només a la taula dels preus més alts de la W1 | 49 categories, moltes amb pocs anuncis; `room_type` ja recull la diferència principal |
| `neighbourhood_group_cleansed` | Districte: diagnòstic de la W1 i comparació barri contra districte (W1) | Al model final fem servir el barri, que és més detallat i dona el mateix error o millor |

## 5. Fuga (descartades)

| Columna | Nuls | Per què |
|---|---|---|
| `price_quote_price_per_night` **(només 2026)** | 18,3 % | És el mateix preu que el target (coincideix al 100 %) |
| `price_quote_total_price` **(només 2026)** | 18,3 % | Preu total de la cotització = preu × nits |
| `price_quote_raw` **(només 2026)** | 11,9 % | Text de la cotització, conté el preu |
| `estimated_revenue_l365d` | 17,2 % | Ingressos estimats = preu × ocupació |

## 6. Buides al 2026 (descartades)

100 % de nuls al 2026. Algunes sí que tenen dades al 2025, però no les fem servir perquè el model ha de tenir les mateixes variables als dos anys i el 2026 és el snapshot de referència.

| Columna | Nuls al 2025 |
|---|---|
| `neighborhood_overview` | 53 % |
| `host_since` | 0 % |
| `host_response_time` | 16 % |
| `host_response_rate` | 16 % |
| `host_acceptance_rate` | 15 % |
| `host_thumbnail_url` | (URL) |
| `host_neighbourhood` | 53 % |
| `host_total_listings_count` | 0 % |
| `host_verifications` | 0 % |
| `neighbourhood` | 53 % (text lliure; fem servir `neighbourhood_cleansed`) |
| `bathrooms` | 21 % (fem servir `bathrooms_text`, que està ple als dos anys) |
| `calendar_updated` | 100 % |
| `instant_bookable` | 0 % |

## 7. Constants (descartades)

| Columna | Per què |
|---|---|
| `scrape_id` | Un sol valor: l'identificador del scrape |
| `source` | Un sol valor quan no és nul (75,8 % de nuls al 2026) |

## 8. URLs, imatges i metadades del scrape (descartades)

| Columna | Per què |
|---|---|
| `listing_url`, `picture_url` | URL de l'anunci i de la foto |
| `host_url`, `host_picture_url` | URL del perfil i de la foto del host |
| `host_profile_id` **(només 2026)**, `host_profile_url` **(només 2026)** | Identificador i URL del perfil (redundants amb `host_id`) |
| `last_scraped`, `calendar_last_scraped` | Data del scrape, no del pis |

## 9. Redundants (descartades)

| Columna | Redundant amb |
|---|---|
| `minimum_minimum_nights`, `maximum_minimum_nights` | `minimum_nights` (variants del calendari) |
| `minimum_nights_avg_ntm` | `minimum_nights` (mitjana dels propers mesos) |
| `maximum_nights`, `minimum_maximum_nights`, `maximum_maximum_nights`, `maximum_nights_avg_ntm` | Estada màxima: al mercat turístic gairebé sempre molt gran, no discrimina |
| `host_listings_count` | `calculated_host_listings_count` (aquest és el calculat per Inside Airbnb sobre el mateix snapshot) |
| `calculated_host_listings_count_entire_homes`, `calculated_host_listings_count_private_rooms`, `calculated_host_listings_count_shared_rooms` | `calculated_host_listings_count` i `room_type` |
| `hosts_time_as_user_years`, `hosts_time_as_user_months` **(només 2026)** | Antiguitat del compte; a més, no existeixen al 2025 |
| `host_has_profile_pic`, `host_identity_verified` | Gairebé constants (97,5 % i 99,5 % `t`) |
| `host_about`, `host_location` | Text lliure del perfil, sense relació directa amb el pis |

## 10. Disponibles però no usades (decisió)

| Columna | Nuls | Per què no |
|---|---|---|
| `description` | 0,3 % | Text lliure: caldria NLP (TF-IDF o embeddings). Fora de l'abast del projecte; seria la principal font de millora per la qualitat del pis |
| `host_is_superhost` | 0 % | Depèn de les valoracions i les reserves, que ja tenim (decisió 2.1b). No provada |
| `hosts_time_as_host_years`, `hosts_time_as_host_months` **(només 2026)** | 0 % | No existeixen al 2025 |
| `has_availability` | 0,4 % | Indica si el calendari està obert (83 % sí): és un estat de les reserves, no una característica del pis. Només al diagnòstic dels absents de la W1 |
| `availability_30`, `availability_60`, `availability_90`, `availability_365`, `availability_eoy` | 0 % | Disponibilitat del calendari: depèn de les reserves, que depenen del preu. Seria una conseqüència del preu, no una causa |
| `estimated_occupancy_l365d` | 0 % | Ocupació estimada: ídem, és conseqüència del preu |
| `number_of_reviews`, `number_of_reviews_ltm`, `number_of_reviews_l30d`, `number_of_reviews_ly`, `reviews_per_month` | 0–22 % | Mesuren quantes reserves té el pis (demanda), que depèn del preu. Si el pis té ressenyes o no ja ho recull `sense_valoracions` |
| `first_review`, `last_review` | 21,7 % | Dates: antiguitat i activitat de l'anunci, mateix problema que les anteriors |
| `review_scores_accuracy`, `review_scores_checkin`, `review_scores_communication`, `review_scores_value` | 21,7 % | Molt correlacionades amb `review_scores_rating`. Ens quedem amb la global, la de la ubicació i la de la neteja, que són les que parlen del pis. `value` (qualitat-preu) a més depèn del preu |
| `license` | 35,9 % | Número de llicència turística: gairebé un identificador. El fet de tenir-ne podria ser útil, però no s'ha provat |

## Verificació

Les 90 columnes apareixen en un sol grup d'aquest document. Les variables que surten del grup 3 són exactament les del conjunt D de `src/run_w3.py` (`BASE + COORDS + RELATIVES + AM_COLS + VAL_COLS` més `room_type` i `neighbourhood_cleansed`).
