# Projecte 5: How much is this flat worth? (Inside Airbnb Barcelona)

Aprenentatge Computacional (UAB) · Curs 2026-27

**Equip:** David Cabello (1745464) · David Gómez (1749837) · Joel Leon (1750060)  
**Grup / subgrup:** 17

## Objectiu
Predir el preu per nit dels allotjaments d'Airbnb a Barcelona i identificar quines característiques n'expliquen el valor.

## Dades
* **Font:** [Inside Airbnb – Barcelona](https://insideairbnb.com/get-the-data/) (llicència CC BY 4.0), obtingudes del [repositori del curs](https://github.com/ramonbal/ml-projects-2026-27/tree/main/05-airbnb-bcn).
* Les dades **no són al repositori** (normes del curs). Abans d'executar res, cal copiar la carpeta `data/` del repositori del curs a l'arrel d'aquest repo (vegeu "Com reproduir-ho"):
* `data/2026-09-17/listings.csv.gz`: snapshot de setembre de 2026 (15.236 anuncis, 90 columnes). **Snapshot principal.**
* `data/2026-09-17/neighbourhoods.geojson`: polígons dels barris i districtes.
* `data/2025-11-17/listings.csv.gz`: snapshot de novembre de 2025 (17.934 anuncis, 79 columnes). Vegeu la Decisió 0.1.
* Què fem amb cada columna del CSV: [COLUMNES.md](COLUMNES.md).

## Com reproduir-ho
```bash
git clone https://github.com/dartrix42/Projecte-AC-How-much-is-this-flat-worth-.git
cd Projecte-AC-How-much-is-this-flat-worth-
git clone https://github.com/ramonbal/ml-projects-2026-27.git ../ml-projects-2026-27   # dades del curs
cp -r ../ml-projects-2026-27/05-airbnb-bcn/data ./data                                   # Windows: xcopy /E /I ..\ml-projects-2026-27\05-airbnb-bcn\data data
conda env create -f environment.yml
conda activate ml-airbnb
python src/baseline.py                                          # setmana 1 (2026)
python src/baseline.py --data data/2025-11-17/listings.csv.gz    # setmana 1 (2025)
python src/run_w2.py                                            # setmana 2 (2026, criteri cotització)
python src/run_w2.py --criteri minimum_nights                   # setmana 2 (2026, criteri comú)
python src/run_w2.py --snapshot 2025                            # setmana 2 (2025)
python src/run_w3.py --pas ablacio                              # setmana 3: variables noves (amenities, banys relatius)
python src/run_w3.py --pas pesos                                # setmana 3: pes de cada amenity / bloc i efecte per zona
python src/run_w3.py --pas mercat                               # setmana 3: Acomodis i group flats
python src/run_w3.py --pas hibrid                               # setmana 3: mitjana Ridge + arbres
python src/run_w3.py --pas tuning --model random_forest        # setmana 3: hiperparàmetres (CV niuada; --folds 0,1,... per partir-ho)
python src/run_w3.py --pas clustering                           # setmana 3: clustering de barris (--k 4 per a l'exploració)
python src/run_w3.py --pas tot --snapshot 2025                  # setmana 3: tots els passos amb el snapshot 2025
python src/run_w3.py --pas hibrid --criteri minimum_nights      # decisió 3.1: el 2026 amb el criteri comú als dos anys
python src/run_w4.py --pas ood                                  # decisió 3.2: entrenar amb un any i predir l'altre
python src/run_w4.py --pas interval                             # decisió 3.3: interval de predicció conformal
python src/run_w4.py --pas producte                             # decisió 3.4: model final (models/) i mapa de barris
python src/estimador.py --barri "la Dreta de l'Eixample" --persones 4 --habitacions 2 --llits 2 --banys 1 --amenities aire_acond,ascensor,rentadora,cuina,balco --valoracio 4.8
python src/estimador.py --help                                  # totes les opcions de l'estimador
```
Cal executar-ho des de l'arrel del repo: les rutes a `data/`, `results/` i `figures/` són relatives.

## Estructura del repositori
```
data/        snapshots d'Inside Airbnb (no és al repo: es copia del repositori del curs)
src/         codi: baseline.py (setmana 1), data_utils.py (càrrega i variables comunes), run_w2.py (setmana 2),
             run_w3.py (setmana 3), run_w4.py (setmana 4) i estimador.py (producte final)
models/      model final entrenat per run_w4.py --pas producte (no és al repo: es regenera en uns segons)
results/     taules generades pel codi (prefix w1_ a w4_ = setmana; sufix _<any>_<criteri> = snapshot i criteri de mercat).
             Només es conserven les que cita el decision log; la resta es regeneren executant els scripts.
figures/     gràfics usats al decision log
```

# Decision log
Format de cada entrada: **Problema → Proposta → Evidència → Anàlisi → Decisió**.
Totes les xifres de la setmana 1 surten de `python src/baseline.py` (resum a `results/w1_summary.json`).

## Setmana 1: exploració, split i baseline

### Decisió 0.1: quin snapshot fem servir
* **Problema:** tenim dos snapshots, però la columna `price` no mesura el mateix. Al 2025 és el preu anunciat per nit; al 2026 és el preu per nit d'una cotització per a una estada concreta (dates i durada determinades). Barrejar-los o comparar-los directament voldria dir barrejar dues variables objectiu diferents. A més, el 2026 té columnes (`price_quote_*`) que el 2025 no té.
* **Proposta:** treballar les setmanes 1–3 només amb el 2026, que és el més recent i l'únic on sabem exactament a quina estada correspon el preu. Reservar el 2025 per a la setmana 4, per avaluar com generalitza el model a un altre període, i tractar la diferència de definició com a part d'aquella anàlisi.
* **Evidència:**
  * Al 2026, `price` coincideix amb `price_quote_price_per_night` en el **100 %** de les files on hi ha les dues: és la cotització d'una estada concreta.
  * El 2026 té 11 columnes que el 2025 no té, entre elles totes les `price_quote_*` (data d'entrada i sortida, preu total). Al 2025, `price` és el preu anunciat.
* **Anàlisi:** qualsevol diferència de rendiment entre anys barrejarà dos efectes: el canvi de mercat i el canvi de definició del preu. No la podrem atribuir només al pas del temps. A més, la segmentació del mercat al 2026 fa servir la durada de la cotització (Decisió 0.2), que al 2025 no existeix: abans de la setmana 4 caldrà un criteri comú als dos anys (p. ex. `minimum_nights`).
* **Decisió:** el 2026 és l'únic snapshot d'entrenament i avaluació a les setmanes 1–3. El 2025 queda reservat: no s'usa ni per entrenar ni per prendre decisions fins a la setmana 4.
* **Owner:** Joel León

### Decisió 0.2: abast del mercat, target i preus ausents
* **Problema:** al 2026 el preu depèn de la durada de l'estada cotitzada: la mediana és de 225–272 € per nit fins a 7 nits, cau a ~80 € a partir de 8 nits i queda en 52–92 € per a estades de 31 nits o més. El 35 % dels anuncis amb preu tenen una cotització de 31 nits o més: un sol model barrejaria dos mercats (turístic i de temporada) amb preus per nit molt diferents. A més, el 17,2 % dels anuncis no tenen preu i la distribució té una cua molt llarga (mediana 252 €, màxim 7.679 €).
* **Proposta:**
  1. **Abast:** només el mercat turístic (cotització de 7 nits o menys). S'exclouen la temporada (31 o més) i els casos ambigus (8–30 nits, 160 anuncis), que és on es produeix el salt. El criteri és el nombre de nits de la cotització i no `minimum_nights`, perquè és la durada a la qual correspon realment el preu (els dos criteris discrepen en 403 anuncis i `minimum_nights` té 1.876 nuls).
  2. **Target:** log(preu). La distribució és molt asimètrica i l'error rellevant és relatiu: equivocar-se en 50 € no és el mateix en un pis de 60 € que en un de 600 €.
  3. **Anuncis sense preu:** s'exclouen, perquè sense target no es poden fer servir per entrenar ni per avaluar.
  4. **Extrems:** no es toquen a la setmana 1.
* **Evidència:**

  | Nits cotitzades | n | Mediana €/nit |
  |---|---|---|
  | 1 | 3.636 | 272 |
  | 2 | 2.647 | 243 |
  | 3 | 1.248 | 240 |
  | 4–7 | 468 | 225 |
  | 8–30 | 160 | 80 |
  | 31 | 1.976 | 92 |
  | 32 o més | 2.475 | 52–74 |

  ![Preu segons nits cotitzades](figures/w1_price_by_quote_nights.png)

  * Preus ausents: 2.626 de 15.236 (17,2 %). 35,6 % en hosts amb 1 anunci i 10,4 % en hosts amb 20 o més; 31,3 % en habitacions privades i 11,5 % en pisos sencers.
  * Target: amb el mateix split, el Ridge sobre log(preu) dona RMSE_log = 0,373; sobre el preu en euros, 1,184.
  * Extrems (mercat turístic): mediana 252 €, p99 2.450 €, màxim 7.679 €. El top 10 són *group flats* de 27 a 54 persones amb `accommodates` tallat a 16 (`results/w1_top_precios.csv`).

  ![Distribució del preu](figures/w1_price_distribution.png)
* **Anàlisi:**
  * El règim canvia just entre 7 i 8 nits, cosa coherent amb descomptes setmanals i mensuals i amb pisos pensats per a lloguers de temporada: són dos mercats. Dins del turístic encara hi ha un efecte de la durada (272 € per a 1 nit contra 225 € per a 4–7 nits, probablement la neteja repartida entre menys nits), que de moment no modelem.
  * El log no guanya només perquè la mètrica estigui en log: també en euros el Ridge sobre log(preu) és millor (MAE 81 € contra 147 € al split definitiu).
  * Els preus ausents no són aleatoris: falten molt més en hosts petits (35,6 % amb 1 anunci contra 10,4 % amb 20 o més) i en habitacions privades (31,3 %). El model representa millor hosts professionals i pisos sencers; és una limitació de les dades que no podem corregir.
  * Els preus més alts són *group flats* de 27 a 54 places on `accommodates` val 16 (el màxim que permet Airbnb): el model no pot veure la seva mida real. Alguns semblen errors (p. ex. un pis de 2 habitacions per a 4 persones a 6.129 €).
* **Decisió:** l'abast és el mercat turístic amb preu: 7.999 anuncis (el 63 % dels que tenen preu). Target: log(preu). Els extrems es mantenen a la setmana 1; el seu tractament (aplicat només a train) és una pregunta de la setmana 2. Limitació: biaix cap a hosts professionals.
* **Owner:** Joel León

### Decisió 0.3: split aleatori o agrupat per host
* **Problema:** molts hosts gestionen molts anuncis gairebé iguals (2.072 hosts per a 7.999 anuncis i 626 anuncis gairebé idèntics). Amb un split aleatori, anuncis del mateix host cauen alhora a train i a test: el model pot "reconèixer" l'host en comptes d'aprendre a estimar pisos nous, i la mètrica surt massa optimista.
* **Proposta:** split agrupat per `host_id` (`GroupShuffleSplit`, test del 20 %): cap host apareix alhora a train i a test. És el cas d'ús real: estimar el preu d'un pis d'un host que el model no ha vist.
* **Evidència:** 5 repeticions de cada split (test del 20 %), Ridge log + barri (`results/w1_split_comparison.csv`):

  | Split | % test amb host a train | RMSE_log (mitjana ± desv.) | MAE € (mitjana ± desv.) |
  |---|---|---|---|
  | Aleatori | 84,2 % | 0,381 ± 0,011 | 107 ± 6 |
  | Agrupat per `host_id` | 0 % | 0,419 ± 0,077 | 124 ± 92 |

  * 626 anuncis gairebé idèntics (mateix host, barri, tipus, capacitat, habitacions i preu); 2.072 hosts distints per a 7.999 anuncis.
* **Anàlisi:**
  * Amb el split aleatori, el 84,2 % dels anuncis de test tenen el seu host a train, i l'RMSE_log és més baix (0,381 contra 0,419): l'aleatori és més optimista.
  * Tanmateix, la diferència (0,038) és més petita que la desviació del split agrupat (±0,077), així que per si sola no demostra la fuga. L'argument principal és el solapament del 84 %: és una fuga per construcció, independentment de quant mogui la mètrica en aquest model.
  * La desviació tan gran del split agrupat (MAE ±92 €) indica que el resultat depèn molt de quins hosts cauen a test, probablement uns quants hosts grans amb pisos cars. Una sola partició no és fiable: la del split definitiu (seed 42, RMSE_log 0,373) és més favorable que la mitjana.
* **Decisió:** split agrupat per `host_id`. Reportem la mitjana ± desviació de les 5 repeticions; a la setmana 2 passarem a validació creuada agrupada (`GroupKFold`) per tenir una estimació estable.
* **Owner:** Joel León

### Baseline de la setmana 1
Split agrupat per host. Mitjana de 5 repeticions (`results/w1_split_comparison.csv`):

| Model | RMSE_log | MAE € |
|---|---|---|
| Mediana global | 0,581 | 155 |
| Mediana per barri × tipus | 0,527 | 147 |
| Ridge log + districte | 0,421 | 125 |
| **Ridge log + barri** | **0,419** | **124** |

Al split definitiu (seed 42, `results/w1_metrics_final.csv`), el Ridge log + barri dona RMSE_log = 0,373, R²_log = 0,45 i MAE = 81 €. Aquesta partició és més favorable que la mitjana de les repeticions.

![Predit vs real](figures/w1_pred_vs_real.png)

* **On falla** (`results/w1_errors.csv`): sobreprediu els pisos barats (biaix +0,27 en log al quintil inferior) i infraprediu els cars (−0,30 al superior). Els pitjors errors són pisos grans de l'Eixample i suites de luxe.
* **Anàlisi:**
  * Amb variables poc informatives (sense coordenades, sense qualitat del pis i amb `accommodates` tallat a 16), el Ridge no distingeix bé els pisos extrems i les prediccions es concentren cap al centre: sobreprediu els barats i infraprediu els cars.
  * Les pitjors sobrepredicions són pisos de 13–15 places a la Dreta de l'Eixample amb preus moderats: el model extrapola linealment la capacitat. Les pitjors infrapredicions són pisos de luxe (Passeig de Gràcia, "Royal Suite"): una qualitat que les variables actuals no recullen.
  * Barri i districte donen gairebé el mateix (0,419 contra 0,421): amb codificació categòrica, el detall del barri aporta poc. Això motiva provar la ubicació exacta (pregunta 3 de la setmana 2).
  * El biaix de les habitacions d'hotel (+0,45 en log) es basa en només 16 anuncis de test: no és fiable.

## Preguntes per a la setmana 2
1. Quin impacte té tractar els outliers extrems (p. ex. percentil 99) sobre el rendiment, si el filtre s'aplica només a train i s'avalua sobre el test complet?
2. Per què el resultat del split agrupat varia tant d'una partició a una altra? Amb una validació creuada agrupada (`GroupKFold`) obtenim una estimació estable?
3. Millora la predicció si substituïm el barri categòric per la ubicació exacta (kNN geogràfic)?
4. Quin model (Random Forest / boosting vs Ridge) captura millor les interaccions entre capacitat, tipus d'allotjament i ubicació?

## Setmana 2: comparació de models amb validació creuada agrupada

Codi: `src/run_w2.py` (funcions comunes a `src/data_utils.py`). Execució de referència: `python src/run_w2.py` (snapshot 2026, mercat turístic segons la cotització, 7.999 anuncis, 2.072 hosts).

### Decisió 1: quin model fem servir i com el validem
* **Problema:** a la W1 vam veure que el resultat del split agrupat canviava molt segons la partició (RMSE_log 0,419 ± 0,077), i només havíem provat un model lineal amb el barri com a categoria. Volíem saber (1) si una validació més estable confirma el baseline i (2) si un model que fa servir la ubicació exacta o que capta interaccions entre variables prediu millor.
* **Proposta:** comparar 5 models amb **validació creuada agrupada per host** (`GroupKFold`, 5 folds). Cada anunci és a validació exactament una vegada i cap host apareix alhora a train i a validació. Així tenim 5 mesures per model en comptes d'una, i podem veure si un resultat és estable o depèn de la partició.
  * `mediana_global`: referència mínima.
  * `ridge_barri`: el baseline de la W1.
  * `knn_geo`: només ubicació (coordenades en km, 20 veïns).
  * `random_forest` i `hist_gb`: arbres amb les variables estructurals i les coordenades.

  Tot el preprocessament va dins del `Pipeline`, de manera que es calcula només amb el train de cada fold.
* **Evidència:** `results/w2_model_comparison_2026_cotitzacio.csv`, `results/w2_rmse_per_fold_2026_cotitzacio.csv`

  | Model | RMSE_log (mitjana ± desv.) | MAE € |
  |---|---|---|
  | Ridge + barri | 0,411 ± 0,095 | 124 |
  | Random Forest | 0,415 ± 0,158 | 129 |
  | HistGradientBoosting | 0,417 ± 0,161 | 130 |
  | Mediana global | 0,590 ± 0,243 | 160 |
  | kNN geogràfic | 0,640 ± 0,221 | 179 |

  RMSE_log per fold:

  | Fold | Ridge | Random Forest | Hist GB | Host més gran del fold |
  |---|---|---|---|---|
  | 0 | **0,578** | 0,697 | 0,703 | 480 anuncis |
  | 1 | 0,397 | **0,368** | 0,373 | 285 |
  | 2 | 0,347 | 0,341 | **0,337** | 247 |
  | 3 | 0,378 | 0,337 | **0,335** | 142 |
  | 4 | 0,357 | **0,331** | 0,337 | 110 |

  ![Comparació de models](figures/w2_model_comparison_2026_cotitzacio.png)

  * Filtre d'outliers (preu > p99 calculat només amb el train de cada fold): Ridge 0,411 → 0,415; Random Forest 0,415 → 0,427.
  * Robustesa: amb el criteri `minimum_nights` al 2026 (6.527 anuncis), el Random Forest guanya (0,416 contra 0,426 del Ridge). Al 2025 també (0,484 contra 0,494).
* **Anàlisi:**
  * **La mitjana amaga el resultat real.** Els models d'arbres guanyen el Ridge en 4 dels 5 folds. Perden de molt en un sol fold, el 0, i aquesta única derrota basta per baixar-los per sota del Ridge en la mitjana.
  * **El fold 0 conté "Acomodis Apartments"**, un sol host amb 480 anuncis (el 6 % del mercat). La mediana dels seus preus és de 955 €, i el 49 % dels seus anuncis passen de 1.000 € (a la resta del mercat, el 0,7 %). Com que el split és per host, quan Acomodis és a validació no hi ha cap pis semblant a train.
  * **Per què els arbres hi fallen:** una fulla d'un arbre retorna la mitjana dels preus de train que hi han caigut, així que un arbre no pot predir per sobre del preu més alt que ha vist. No extrapola. El Ridge sí que pot, perquè la seva predicció és una combinació lineal que continua creixent. Tot i això, també s'equivoca molt (0,578).
  * **Per què els arbres guanyen als altres folds:** quan els pisos de validació s'assemblen als de train, els arbres capten interaccions (per exemple, "molta capacitat i a prop del centre") que el Ridge no pot representar, perquè suma els efectes per separat.
  * **El kNN geogràfic és pitjor que la mediana global:** la ubicació sola no explica el preu si no saps la mida del pis. En canvi, les coordenades sí que són útils com a variables dins dels arbres.
  * **Filtrar outliers no ajuda:** el problema no són uns quants preus solts, sinó un host sencer amb un tipus de pis diferent. Si en traiem els preus més alts del train, encara hi ha menys pisos cars per aprendre.
  * El guanyador també depèn del criteri de mercat: amb `minimum_nights` desapareixen anuncis i canvia la composició dels folds. La decisió de mercat afecta la comparació de models.
* **Decisió:** el **Random Forest** passa a ser el model principal. Guanya en 4 dels 5 folds i en les altres dues configuracions (2026 amb `minimum_nights` i 2025). El Ridge es manté com a baseline. Deixem escrita la seva limitació: no pot predir pisos més cars que els de train. No filtrem outliers. A partir d'ara, la validació és sempre `GroupKFold` de 5 folds, i reportem els resultats fold a fold, no només la mitjana. A la W3 investigarem el cas d'Acomodis: si cal tractar-lo com un altre mercat, o si una variable que el model pugui fer servir (p. ex. el nombre d'habitacions o d'anuncis de l'host) li permet distingir aquests pisos.
* **Owner:** Joel León

## Preguntes per a la setmana 3
1. Acomodis i els *group flats* són part del mercat que volem modelar, o els hauríem d'excloure (i dir-ho) com a mercat diferent?
2. Ajustar els hiperparàmetres del Random Forest (amb una validació interna, sense tocar els folds d'avaluació) en millora el resultat?
3. Quins barris queden naturalment agrupats segons el tipus d'oferta? (clustering, obligatori al projecte)

## Setmana 3: processament corregit, valoracions, Acomodis, hiperparàmetres i clustering

Codi: `src/run_w3.py` (variables noves a `src/data_utils.py`). Les xifres d'aquesta secció són de l'execució de referència: snapshot 2026, mercat turístic segons la cotització (7.999 anuncis, 2.072 hosts), `GroupKFold` de 5 folds per host com a la W2. El codi també funciona amb el snapshot 2025 (`--snapshot 2025`, criteri `minimum_nights`), que desa els resultats amb el sufix `_2025_minimum_nights`. El Random Forest fa servir 300 arbres, com a la W2, perquè els resultats de les dues setmanes siguin comparables. Conjunt final de variables: **D** (decisions 2.1 i 2.1b).

### Decisió 2.1: pes de les amenities, banys i ubicació (correcció del professor)
* **Problema:** fins a la W2 les amenities entraven com a `n_amenities`, un recompte on una piscina val igual que un assecador de cabell. Els banys entraven en brut (2 banys per a 2 persones i per a 10 és el mateix) i el Ridge no feia servir la ubicació exacta. El professor ens va demanar corregir el pes de cada element segons el context (no és el mateix un pis cèntric que un amb piscina).
* **Proposta:** no fixar els pesos a mà, sinó donar al model les variables específiques i deixar que n'aprengui el pes:
  1. 18 variables 0/1 d'amenities (`am_*`), construïdes amb regex que agrupen les variants del text (el CSV té ~1.500 noms diferents d'amenities): piscina, jacuzzi/sauna, gimnàs, vistes al mar, balcó, aparcament, aire condicionat, calefacció, ascensor, rentadora, assecadora, rentaplats, TV, cuina, serveis tipus hotel, entrada privada, self check-in, espai de treball.
  2. Banys, habitacions i llits en relatiu a la capacitat (`banys_per_persona`, `hab_per_persona`, `persones_per_llit`), `banys_privats` (un bany compartit no compta com a privat) i `log_dist_centre`.
  3. Interaccions amenity × centralitat per al Ridge (els arbres les fan sols).
* **Evidència:** `results/w3_ablacio.csv`, `results/w3_ablacio_folds.csv`, `results/w3_pesos_*.csv`, `results/w3_efecte_parcial_zona.csv`

  RMSE_log (mitjana de 5 folds). A = variables de la W2 amb coordenades, B = A + relatives, C = B + amenities, D = C + valoracions (decisió 2.1b):

  | Model | A | B | C | D |
  |---|---|---|---|---|
  | Ridge + barri | 0,410 | 0,395 | 0,391 | **0,376** |
  | Random Forest | 0,415 | 0,414 | 0,400 | **0,396** |
  | HistGradientBoosting | 0,417 | 0,417 | 0,399 | **0,379** |

  Amb C, el Random Forest torna a guanyar el Ridge en 4 dels 5 folds (0,680 / 0,350 / 0,326 / 0,324 / 0,321 contra 0,540 / 0,387 / 0,337 / 0,349 / 0,341); el fold 0 (Acomodis) segueix sent el pitjor per als arbres.

  Pes per bloc de variables (quant empitjora l'RMSE_log si es barreja el bloc a validació, HistGB amb el conjunt D, `w3_pesos_blocs.csv`):

  | Bloc | Increment RMSE_log |
  |---|---|
  | Mida i distribució (capacitat, habitacions, banys, tipus) | 0,261 |
  | Amenities (18 variables) | 0,030 |
  | Ubicació (coordenades, distància, barri) | 0,022 |
  | Valoracions | 0,019 |
  | Host | 0,004 |
  | Recompte `n_amenities` | 0,002 |

  Efecte parcial d'una amenity (el mateix model, canviant només aquesta de 0 a 1), % sobre el preu predit, segons la distància al centre:

  | Amenity | < 1 km | 1–2 km | 2–3,5 km | > 3,5 km |
  |---|---|---|---|---|
  | Piscina | +16,3 % | +13,9 % | +12,5 % | +11,9 % |
  | Ascensor | +2,8 % | +1,5 % | +0,7 % | −0,2 % |
  | Aparcament | −3,4 % | −1,2 % | −0,3 % | +1,3 % |
  | Balcó | +1,3 % | +1,0 % | +0,7 % | +0,8 % |
  | Aire condicionat | +1,2 % | +0,7 % | +0,4 % | +2,5 % |

  ![Pesos](figures/w3_pesos.png)
* **Anàlisi:**
  * El recompte d'amenities no aporta gairebé res (0,002): el que importa és *quines* amenities hi ha. Substituir-lo per variables específiques millora els arbres en 0,015–0,018 i el Ridge ho fa sobretot gràcies als banys i la ubicació relatius (0,410 → 0,395).
  * La mida pesa molt més que qualsevol amenity (0,261 contra 0,030). Els banys són dins d'aquest bloc: `bany_compartit` i `n_banys` són dues de les tres variables amb més pes.
  * La piscina és l'amenity amb més efecte (+12 a +16 %) i val més al centre que a la perifèria, que és el que apuntava el professor. Amb pocs anuncis amb piscina per zona (61–145), les xifres són orientatives.
  * **Cal anar amb compte amb la interpretació causal.** `am_tv` i `am_cuina` tenen pes perquè separen pisos complets de pisos tipus hotel/habitació, no perquè una TV encareixi el pis. L'aparcament passa de negatiu al centre a positiu a la perifèria: reflecteix el tipus d'allotjament de cada zona més que el valor de l'aparcament.
  * Les interaccions amenity × centralitat al Ridge no aporten res clar (0,376 → 0,375) i s'han provat també amb la capacitat (empitjoren). No s'incorporen al model final.
* **Decisió:** les amenities, els banys i la ubicació entren com a variables específiques (conjunt C) i els pesos els aprèn el model; no n'assignem cap a mà. El conjunt final hi afegeix les valoracions (decisió 2.1b).
* **Owner:** David Cabello

### Decisió 2.1b: valoracions dels hostes
* **Problema:** a la 2.1 vam veure que afegir les valoracions (`review_scores_*`) millorava molt el model, però quedava oberta una pregunta: què fem amb els pisos que no en tenen? Són 793 anuncis (el 9,9 %), tots amb 0 ressenyes: pisos nous o que no s'han llogat mai, que és justament el cas d'ús del producte final ("quant val aquest pis?"). A més, 326 d'aquests 793 són d'Acomodis.
* **Proposta:** afegir `review_scores_rating`, `review_scores_location` i `review_scores_cleanliness` més una variable explícita `sense_valoracions` (1 si el pis no té cap ressenya). Els valors buits no s'omplen a mà: ho fa el `Pipeline` de cada model amb el train de cada fold (l'HistGB els tracta directament com una branca pròpia). Reportem sempre l'error per separat per als pisos amb valoració i sense.
* **Evidència:** `results/w3_ablacio.csv`

  | Model | RMSE_log C | RMSE_log D | Amb valoració (C → D) | Sense valoració (C → D) |
  |---|---|---|---|---|
  | Ridge + barri | 0,391 | **0,376** | 0,349 → 0,339 | 0,700 → **0,649** |
  | Random Forest | 0,400 | **0,396** | 0,340 → 0,328 | 0,875 → 0,890 |
  | HistGB | 0,399 | **0,379** | 0,338 → 0,325 | 0,873 → **0,783** |

  Pisos sense valoració, amb el model de referència (mitjana Ridge + HistGB, decisió 2.2b), separant Acomodis de la resta:

  | Pisos | n | RMSE_log | Biaix en log | Preu predit / real |
  |---|---|---|---|---|
  | Amb valoració | 7.206 | 0,322 | +0,005 | ×1,01 |
  | Sense valoració, no Acomodis | 467 | 0,506 | +0,024 | ×1,02 |
  | Sense valoració, Acomodis | 326 | 0,893 | −0,771 | ×0,46 |
* **Anàlisi:**
  * Les valoracions milloren tots els models, i també els pisos que no en tenen: `sense_valoracions` actua com un indicador de "pis sense historial", que el model aprèn a tractar a part.
  * El Random Forest és l'excepció als pisos sense valoració (0,875 → 0,890): imputa la mediana a les valoracions i només veu la diferència a través de `sense_valoracions`.
  * **Un pis nou no queda esbiaixat.** Temíem que el model sobreestimés els pisos sense valoració, perquè una bona part són d'Acomodis i cars. No passa: per als 467 que no són d'Acomodis, el biaix és només d'un +2 %. El que sí que passa és que **l'error és molt més gran** (0,506 contra 0,322): sense historial, el model té menys informació.
  * L'error dels pisos sense valoració d'Acomodis (0,893) és el problema d'Acomodis de la decisió 2.2, no el de les valoracions.
  * Les valoracions depenen en part del preu (un hoste que paga més és més exigent): són una variable útil per predir, però no una causa del preu.
* **Decisió:** les valoracions entren al model final (conjunt **D**), amb `sense_valoracions`. Per al producte final, la predicció d'un pis nou es farà amb `sense_valoracions = 1` i ha de mostrar un interval més ample que la d'un pis amb historial.
* **Owner:** Joel León

### Decisió 2.2: Acomodis i els group flats (pregunta 1)
* **Problema:** Acomodis (un sol host, 480 anuncis, 6 % del mercat) fa que el fold 0 tingui un RMSE_log de 0,60 (HistGB) contra ~0,32 als altres.
* **Proposta:** mirar si és un altre mercat (excloure'l) comparant l'error sobre les mateixes files de validació entrenant amb tot, sense Acomodis, o sense els pisos amb `accommodates` = 16.
* **Evidència:** `results/w3_acomodis_descripcio.csv`, `results/w3_mercat.csv`

  | | Acomodis | Resta |
  |---|---|---|
  | Anuncis | 480 | 7.519 |
  | Preu (mediana) | 955 € | 245 € |
  | % amb preu > 1.000 € | 49 % | 0,7 % |
  | % amb `accommodates` = 16 | 27,9 % | 0,2 % |

  Dels 147 anuncis amb `accommodates` = 16, 134 són d'Acomodis.

  | Escenari d'entrenament (HistGB) | RMSE_log resta | RMSE_log Acomodis (fold 0) |
  |---|---|---|
  | Amb tot | 0,328 | 0,961 |
  | Sense Acomodis | 0,329 | 0,961 |
  | Sense `accommodates` = 16 | 0,328 | 0,992 |

  Amb el Random Forest el resultat és el mateix (0,333 / 0,334 / 0,334; Acomodis 1,096 / 1,096 / 1,134).
* **Anàlisi:**
  * Quan Acomodis és a validació, el model no l'ha vist mai i en prediu només un ~45 % del preu real (biaix −0,79 en log). Gairebé tot l'error del fold 0 ve d'aquests anuncis: la resta del fold té un RMSE_log de 0,35.
  * Treure Acomodis de l'entrenament no canvia res per a la resta del mercat (0,328 contra 0,329), així que mantenir-lo no perjudica els altres pisos.
  * Excloure els pisos amb `accommodates` = 16 empitjora la predicció d'Acomodis (0,961 → 0,992 amb l'HistGB), perquè són informació útil sobre pisos grans i cars.
  * Més variables ajuden, però no ho arreglen: les amenities i les valoracions baixen el fold 0 de l'HistGB de 0,703 a 0,602. Els arbres no poden predir per sobre del que han vist, i Acomodis té una mitjana de 5,7 habitacions quan la resta del mercat en té 2.
* **Decisió:** Acomodis i els group flats són part del mercat turístic i **es mantenen** a entrenament i avaluació. Reportem sempre l'RMSE_log global i el de la resta (sense Acomodis), i deixem escrita la limitació: els models infrapredeixen pisos grans d'un host que no han vist (vegeu 2.2b per a una mitigació).
* **Owner:** David Cabello

### Decisió 2.2b: model híbrid Ridge + arbres
* **Problema:** a la W2 vam veure que els arbres no extrapolen (perden de molt al fold 0) i que el Ridge sí, però el Ridge perd als altres quatre folds perquè no capta interaccions. Cap dels dos és bo en tots els folds.
* **Proposta:** la combinació més simple, la **mitjana de les prediccions en log** del Ridge i d'un model d'arbres (Random Forest o HistGB), amb pesos 50/50 fixats d'entrada. No hi ha cap pes ajustat ni cap model addicional. Tots fan servir el conjunt D.
* **Evidència:** `results/w3_hibrid.csv`, `results/w3_hibrid_folds.csv`

  | Model | RMSE_log | Desv. | RMSE_log resta | MAE € | RMSE_log Acomodis (fold 0) | Sense valoració |
  |---|---|---|---|---|---|---|
  | Ridge + barri | 0,376 | 0,071 | 0,349 | 111 | 0,723 | 0,649 |
  | Random Forest | 0,396 | 0,155 | 0,333 | 125 | 1,096 | 0,890 |
  | HistGB | 0,379 | 0,125 | 0,328 | 121 | 0,961 | 0,783 |
  | Mitjana Ridge + Random Forest | 0,372 | 0,109 | 0,330 | 118 | 0,880 | 0,739 |
  | **Mitjana Ridge + HistGB** | **0,365** | 0,095 | **0,327** | 115 | 0,820 | 0,692 |

  RMSE_log per fold (el fold 0 conté Acomodis):

  | Fold | Ridge | HistGB | Mitjana Ridge + HistGB |
  |---|---|---|---|
  | 0 | **0,501** | 0,602 | 0,534 |
  | 1 | 0,369 | **0,344** | 0,345 |
  | 2 | 0,334 | 0,315 | **0,313** |
  | 3 | 0,336 | **0,314** | 0,315 |
  | 4 | 0,339 | 0,321 | **0,319** |

  ![Híbrid](figures/w3_hibrid.png)
* **Anàlisi:**
  * La mitjana Ridge + HistGB és el millor model en RMSE_log mitjà (0,365 contra 0,376 del Ridge i 0,379 de l'HistGB) i molt més estable que l'HistGB sol (desviació 0,095 contra 0,125). Als folds 1 a 4 empata amb l'HistGB (diferències de 0,002 com a màxim) i al fold 0 recupera bona part del que perdia (0,602 → 0,534).
  * Amb el conjunt D, l'HistGB és millor component que el Random Forest (0,365 contra 0,372): és millor sol i aprofita millor les valoracions (pisos sense valoració: 0,783 contra 0,890).
  * El Ridge sol continua tenint el MAE en euros més baix (111 contra 115) i el millor fold 0; la mitjana renuncia a una part d'això a canvi de no perdre als altres folds.
  * **Limitacions:** la combinació, i ara també l'elecció entre HistGB i Random Forest, s'han triat mirant els mateixos 5 folds que l'avaluen (sense ajustar cap pes, però la selecció no és independent). Acomodis continua infrapredit (0,820 contra 0,327 de la resta).
* **Decisió:** el model de referència passa a ser la **mitjana Ridge + HistGB** amb el conjunt D, amb el Ridge i l'HistGB sols com a components i com a comparació. Ho confirmarem amb dades noves (snapshot 2025) a la W4 abans de donar-ho per bo.
* **Owner:** David Cabello

### Decisió 2.3: ajust d'hiperparàmetres (pregunta 2)
* **Problema:** els hiperparàmetres dels models d'arbres eren els per defecte. Ajustar-los podria millorar-los.
* **Proposta:** validació niuada: el fold exterior (el de la W2) només avalua; la cerca (`RandomizedSearchCV`, 6 combinacions, `GroupKFold` de 3 per host) només veu el train de cada fold exterior. Per al Random Forest i per a l'HistGB, amb el conjunt D.
* **Evidència:** `results/w3_tuning_random_forest.csv`, `results/w3_tuning_hist_gb.csv`

  | Model | Per defecte | Ajustat | Millora | Folds on millora |
  |---|---|---|---|---|
  | Random Forest | 0,396 | 0,393 | +0,002 | 4 de 5 |
  | HistGB | 0,379 | 0,380 | −0,001 | 2 de 5 |
* **Anàlisi:** la millora del Random Forest és de 0,002 i al fold 3 empitjora; els paràmetres triats canvien d'un fold a un altre. L'HistGB, que ara és el component del model de referència, no millora gens. El que limita el model són les dades (Acomodis i les variables disponibles), no els hiperparàmetres.
* **Decisió:** no ajustem hiperparàmetres; es mantenen els de la W2 (300 arbres al Random Forest; 300 iteracions i `learning_rate` 0,05 a l'HistGB).
* **Owner:** David Cabello

### Decisió 2.4: clustering de barris segons el tipus d'oferta (pregunta 3)
* **Problema:** volem saber quins barris s'agrupen naturalment segons el tipus d'oferta.
* **Proposta:** perfil per barri amb només variables de l'oferta (% de pisos sencers, capacitat i habitacions mitjanes, banys per persona, % d'hosts professionals, % de serveis tipus hotel, % de balcó, aire i ascensor, distància al centre); **sense el preu**, que es mira després. Només els 31 barris amb 30 o més anuncis (7.655 anuncis; els altres 31 barris sumen 344). K-means, k triat amb silhouette, comprovat amb clustering jeràrquic Ward.
* **Evidència:** `results/w3_clusters_perfil.csv`, `results/w3_clusters_barris.csv`, `results/w3_clusters_com_a_variable.csv`
  * Silhouette: k=2 → 0,416; k=3 a 7 → 0,16–0,18. Amb k=2, K-means i Ward coincideixen del tot (ARI = 1,00). Amb k=4, l'acord baixa a 0,42.
  * Clúster 0 (5 barris, 1.338 anuncis): el Barri Gòtic, el Raval, Sant Pere/Santa Caterina/la Ribera, la Barceloneta i les Tres Torres. 62 % de pisos sencers, 2,5 places i 1 habitació de mediana, 72 % d'hosts professionals, a 1,6 km del centre.
  * Clúster 1 (26 barris, 6.317 anuncis): la resta (Eixample, Gràcia, Sants, Poblenou...). 86 % de pisos sencers, 4,1 places i 2 habitacions de mediana, 64 % d'hosts professionals.
  * Preu mitjà dels barris: 233 € al clúster 0 i 245 € a l'1.
  * Com a variable (recalculat dins de cada fold): HistGB 0,376 amb clúster contra 0,379 sense; millora en 4 folds de 5, amb diferències de 0,003 com a màxim fora del fold 0.

  ![Mapa de clústers](figures/w3_clusters_mapa.png)
* **Anàlisi:** hi ha una estructura clara: el centre històric (pisos més petits i molta oferta d'hosts professionals) contra la resta. Dins de la resta no hi ha subgrups estables (silhouette baix, k=4 inestable, un clúster amb un sol barri de 30 anuncis). Els dos grups tenen preus quasi iguals, així que l'agrupació descriu el tipus d'oferta, no el preu. Com a variable, aporta molt poc (0,003): el model ja té la ubicació i la mida.
* **Decisió:** es presenta la divisió en 2 grups com a resultat descriptiu. No es fa servir com a variable del model: la millora és petita comparada amb la variació entre folds i afegeix un pas més (recalcular els clústers dins de cada fold).
* **Owner:** David Cabello

## Preguntes per a la setmana 4
1. Com generalitza el model de referència (mitjana Ridge + HistGB, conjunt D) al snapshot 2025, amb un criteri de mercat comú (`minimum_nights`)?
2. Es confirma el model híbrid amb el snapshot 2025, que no s'ha fet servir per triar-lo?
3. Es pot predir millor el preu de pisos grans d'hosts que el model no ha vist (el cas d'Acomodis, que continua amb un RMSE_log de 0,82)?
   *Resposta:* no ho hem resolt. Amb les variables actuals, cap model prediu bé els pisos grans d'un host que no ha vist (Acomodis: 0,82 contra 0,33 de la resta), i l'interval tampoc els cobreix (decisió 3.3). Ho deixem com a limitació i com a línia de treball a "Resultats i valoració crítica".
4. Com construïm l'interval de predicció del producte final, i com fem que sigui més ample per als pisos sense valoració (RMSE_log de 0,51 contra 0,32)?

## Setmana 4: generalització, test fora de distribució i producte final

### Decisió 3.1: es confirma el model de referència amb el snapshot 2025?
* **Problema:** la decisió 2.2b va triar la mitjana Ridge + HistGB mirant els mateixos 5 folds que l'avaluen, així que la selecció no era independent. El snapshot 2025 s'havia reservat (decisió 0.1) i no s'ha fet servir per triar res: és la primera comprovació amb dades que no han intervingut en la decisió.
* **Proposta:** repetir la comparació de la W3 amb el snapshot 2025 (`python src/run_w3.py --pas hibrid --snapshot 2025`): mateixos models, mateix conjunt de variables (D), mateixos hiperparàmetres i `GroupKFold` de 5 folds per host. El 2025 no té cotització, així que el mercat turístic es defineix amb `minimum_nights` <= 7 (7.851 anuncis, 2.111 hosts). Per poder comparar els dos anys amb el mateix criteri, també executem el 2026 amb `minimum_nights` (6.527 anuncis).
* **Evidència:** `results/w3_hibrid_2025_minimum_nights.csv`, `results/w3_hibrid_2026_minimum_nights.csv` i els fitxers `_folds` corresponents. RMSE_log (mitjana de 5 folds ± desviació), tots dos anys amb criteri `minimum_nights`:

  | Model | 2025 | 2026 | MAE € 2025 | MAE € 2026 |
  |---|---|---|---|---|
  | Ridge + barri | 0,467 ± 0,060 | 0,379 ± 0,056 | 90 | 117 |
  | Random Forest | 0,461 ± 0,063 | 0,397 ± 0,132 | 80 | 130 |
  | HistGB | 0,447 ± 0,058 | 0,383 ± 0,102 | 75 | 126 |
  | Mitjana Ridge + Random Forest | 0,448 ± 0,059 | 0,374 ± 0,087 | 75 | 119 |
  | **Mitjana Ridge + HistGB** | **0,442 ± 0,058** | **0,368 ± 0,075** | 75 | 116 |

  Error dels pisos sense valoració (RMSE_log): mitjana Ridge + HistGB 0,583 al 2025 i 0,621 al 2026; HistGB 0,575 i 0,695.

  RMSE_log per fold al 2025:

  | Fold | Ridge | HistGB | Mitjana Ridge + HistGB |
  |---|---|---|---|
  | 0 | 0,506 | **0,450** | 0,454 |
  | 1 | 0,388 | 0,388 | **0,375** |
  | 2 | 0,430 | 0,416 | **0,410** |
  | 3 | 0,471 | **0,438** | 0,441 |
  | 4 | 0,541 | 0,542 | **0,531** |

  * Les variables noves també ajuden al 2025: amb HistGB, l'RMSE_log passa de 0,487 (conjunt A) a 0,447 (conjunt D) (`results/w3_ablacio_2025_minimum_nights.csv`).
* **Anàlisi:**
  * **La mitjana Ridge + HistGB és la millor als dos snapshots** (0,442 al 2025 i 0,368 al 2026 amb el mateix criteri de mercat). La tria es confirma amb dades que no s'havien fet servir per triar-la.
  * **La mida de l'avantatge depèn de l'any.** Al 2026 guanya per 0,011 al millor model sol (el Ridge, 0,379) i per 0,015 a l'HistGB. Al 2025 només per 0,005 a l'HistGB, molt menys que la desviació entre folds (0,058): l'híbrid guanya en 3 dels 5 folds i l'HistGB en 2 (0 i 3), amb diferències d'1 a 4 mil·lèsimes. Al 2025 no podem dir que l'híbrid sigui clarament millor que l'HistGB; sí que és millor, en mitjana, que el Ridge i el Random Forest.
  * **El Ridge canvia de paper.** Al 2026 (amb `minimum_nights`) és el millor model sol (0,379); al 2025 és el pitjor (0,467 contra 0,447 de l'HistGB), sobretot als folds 0 i 3. Una hipòtesi és que el Ridge compensa millor els pisos cars i grans d'hosts que no ha vist, i que aquest cas pesa menys al 2025. No ho hem provat directament.
  * **L'error és més alt al 2025 (0,442 contra 0,368) fins i tot amb el mateix criteri de mercat.** La diferència és de 0,074. Encara queda una diferència entre els dos snapshots que no podem separar: el preu del 2025 és l'anunciat i el del 2026 és el d'una cotització (decisió 0.1), i a més canvia el mercat entre els dos anys. Per tant, no es pot atribuir només al pas del temps.
  * **Limitació:** aquesta prova entrena i valida **dins** de cada any. Mostra que la metodologia funciona amb un altre snapshot, però no mesura com prediu un model entrenat amb el 2026 sobre pisos del 2025 (vegeu la decisió 3.2).
* **Decisió:** la mitjana Ridge + HistGB amb el conjunt D es manté com a model de referència: queda primera als dos snapshots i amb els dos criteris de mercat. La presentem com a "millor o igual que l'HistGB" al 2025, i com a millor model al 2026. El Ridge i l'HistGB es mantenen com a components i com a comparació.
* **Owner:** David Gómez

### Decisió 3.2: test fora de distribució, entrenar amb un any i predir l'altre
* **Problema:** fins ara sempre hem validat dins d'un mateix snapshot. Un producte real s'entrena amb dades d'un moment i s'utilitza més endavant. Volem saber si el model entrenat amb un any serveix per a l'altre, i si no, per què.
* **Proposta:** entrenar el model de referència (mitjana Ridge + HistGB, conjunt D) amb **tot** el mercat turístic d'un snapshot i predir el de l'altre, en les dues direccions (`python src/run_w4.py --pas ood`). Els dos anys amb el mateix criteri de mercat (`minimum_nights` <= 7): 7.851 anuncis al 2025 i 6.527 al 2026. Comparem amb el mateix model validat dins de l'any de test (GroupKFold per host). Separem els anuncis de test en **pisos nous** (el seu `id` no és al snapshot d'entrenament) i **pisos repetits** (4.597 anuncis són als dos snapshots), perquè un pis repetit és una forma de fuga entre anys. Per entendre l'error el descomponem en **biaix** (error mitjà en log: el nivell de preus) i **error sense biaix** (desviació dels residus: l'ordenació dels pisos).
* **Evidència:** `results/w4_ood.csv`, `results/w4_ood_canvi_preu.csv`, `results/w4_ood_cobertura.csv`, `figures/w4_ood_residus.png`.

  | Train → test | Model | RMSE_log | Biaix (log) | RMSE_log sense biaix | Pisos nous | Pisos repetits |
  |---|---|---|---|---|---|---|
  | 2025 → 2025 | mitjana Ridge + HistGB (CV per host) | 0,445 | −0,00 | 0,445 | 0,501 | 0,401 |
  | 2026 → 2025 | Ridge | 0,736 | +0,57 | 0,465 | 0,804 | 0,685 |
  | 2026 → 2025 | HistGB | **0,694** | +0,54 | **0,435** | 0,742 | 0,658 |
  | 2026 → 2025 | mitjana Ridge + HistGB | 0,709 | +0,56 | 0,440 | 0,767 | 0,665 |
  | 2026 → 2026 | mitjana Ridge + HistGB (CV per host) | 0,374 | −0,03 | 0,373 | 0,436 | 0,345 |
  | 2025 → 2026 | Ridge | 0,678 | −0,57 | 0,372 | 0,693 | 0,671 |
  | 2025 → 2026 | HistGB | **0,640** | −0,53 | 0,357 | 0,640 | 0,640 |
  | 2025 → 2026 | mitjana Ridge + HistGB | 0,649 | −0,55 | **0,347** | 0,656 | 0,646 |

  (El 0,445 i el 0,374 de la CV són l'RMSE de totes les prediccions fora de fold juntes; a la decisió 3.1 són la mitjana dels 5 folds, 0,442 i 0,368.)

  * El **mateix pis** (els 4.597 anuncis presents als dos snapshots) val una mediana de **×1,70** més al 2026 que al 2025. La mediana del mercat passa de 141 € a 253 €.
  * L'interval del 80 % (decisió 3.3) calibrat amb un any i aplicat a l'altre cobreix només el **24 %** dels preus (2026 → 2025) i el **36 %** (2025 → 2026).

  ![Residus d'un any a l'altre](figures/w4_ood_residus.png)
* **Anàlisi:**
  * **D'un any a l'altre l'error gairebé es duplica** (0,445 → 0,709 i 0,374 → 0,649), però quasi tot és **biaix**: el model entrenat amb el 2026 sobreestima els preus del 2025 un ×1,74 (e^0,556), i a l'inrevés els infraestima en la mateixa proporció. El gràfic ho mostra: la distribució dels residus té la mateixa forma que dins de l'any, però desplaçada.
  * **Si traiem el biaix, l'error torna al nivell de dins de l'any** (0,440 contra 0,445, i 0,347 contra 0,374). Per tant, el model ha après una estructura que es manté d'un any a l'altre: quins pisos són més cars que d'altres per mida, ubicació, amenities i valoracions. El que no es manté és el **nivell** de preus.
  * **No podem separar d'on ve el ×1,70.** Hi ha tres causes possibles barrejades: la definició del preu canvia (preu anunciat al 2025, preu d'una cotització per a unes dates concretes al 2026, decisió 0.1), l'època de l'any canvia (novembre contra setembre) i el mercat pot haver canviat de veritat. Treure el biaix amb una constant requereix conèixer preus de l'any nou, així que el 0,44/0,35 no és un error que puguem obtenir sense dades noves: és una cota del que es pot aconseguir recalibrant.
  * **Els pisos nous tenen més error que els repetits** (0,767 contra 0,665), igual que dins de l'any (0,501 contra 0,401). Els pisos repetits són més fàcils perquè el model ha vist el mateix pis amb un altre preu: dins de l'any això no passa perquè validem per host.
  * **La mitjana Ridge + HistGB no guanya en aquest test.** En RMSE brut, l'HistGB sol és millor en les dues direccions (0,694 contra 0,709 i 0,640 contra 0,649), perquè el Ridge hi afegeix més biaix. Sense biaix, la mitjana guanya en una direcció (0,347 contra 0,357) i perd en l'altra (0,440 contra 0,435). Les diferències són petites comparades amb el biaix.
  * **L'interval no es pot fer servir d'un any a l'altre:** amb el nivell desplaçat, la majoria dels preus queden fora.
* **Decisió:** el producte s'entrena amb el snapshot 2026 i només és vàlid per al nivell de preus del 2026. Per fer-lo servir en un altre moment s'ha de **reentrenar o, com a mínim, recalibrar el nivell** amb dades recents d'aquell moment, i tornar a calibrar l'interval. Mantenim la mitjana Ridge + HistGB com a model de referència (decisions 2.2b i 3.1), sabent que fora de l'any d'entrenament no és millor que l'HistGB sol.
* **Owner:** Joel León

### Decisió 3.3: interval de predicció del producte
* **Problema:** el producte ha de donar un preu **amb un interval**. Un error mitjà no serveix per a un pis concret, i sabem que els pisos sense valoració tenen molt més error (0,692 contra 0,327, decisió 2.1b). Si l'interval té la mateixa amplada per a tots, als pisos nous (justament el cas d'ús del producte) els prometem una seguretat que no tenim.
* **Proposta:** interval **conformal per grups** (Mondrian split conformal) sobre el log del preu (`python src/run_w4.py --pas interval`):
  1. Dins del train de cada fold (GroupKFold per host, snapshot 2026, criteri de referència), separem un 20 % dels hosts per **calibrar**. Entrenem el model amb el 80 % restant.
  2. Amb el conjunt de calibració calculem l'error absolut en log de cada pis i en prenem el quantil del 80 % (amb la correcció ⌈(n+1)·0,8⌉/n), **separadament per als pisos amb valoració i sense**.
  3. L'interval és `[pred / e^q, pred · e^q]`: multiplicatiu, com l'error en log.
  4. Mesurem amb el fold de validació, que no ha intervingut enlloc, quina fracció dels preus reals queda dins (**cobertura**) i quina amplada té en euros. Ho comparem amb un interval d'una sola amplada per a tots, i també amb el nivell del 90 %.
* **Evidència:** `results/w4_interval.csv` (mitjana de 5 folds), `results/w4_interval_folds.csv`, `results/w4_interval_amplades_log.csv`, `figures/w4_interval_cobertura.png`. Interval del 80 %:

  | Interval | Grup | Cobertura | Pitjor fold | Amplada mediana |
  |---|---|---|---|---|
  | Una amplada per a tots | amb valoració | 0,831 | 0,760 | 215 € |
  | Una amplada per a tots | sense valoració | **0,583** | 0,300 | 220 € |
  | Una amplada per grup | amb valoració | 0,803 | 0,749 | 196 € |
  | Una amplada per grup | sense valoració | **0,800** | 0,418 | 418 € |
  | Una amplada per grup | tots | 0,790 | 0,663 | 202 € |

  Al 90 %, amb una amplada per grup: cobertura de 0,901 (amb valoració) i 0,879 (sense). Amb una amplada per a tots, els pisos sense valoració només arriben a 0,715.

  ![Cobertura de l'interval](figures/w4_interval_cobertura.png)
* **Anàlisi:**
  * **Una sola amplada és enganyosa:** la cobertura global és bona (0,798), però perquè els pisos amb valoració queden sobrecoberts (0,831). Als pisos sense valoració només encerta el 58 % de les vegades quan promet el 80 %.
  * **Amb una amplada per grup, els dos grups arriben al 80 %.** Per aconseguir-ho, l'interval dels pisos sense valoració és el doble d'ample (418 € contra 196 €). Al producte final, un pis amb valoració té un interval de ×/÷1,41 al voltant de la predicció, i un pis nou de ×/÷1,74.
  * **La garantia es trenca amb un host com Acomodis.** El conformal garanteix la cobertura si els pisos de calibració i de test són intercanviables. Al fold 0, 326 dels 414 pisos sense valoració són d'Acomodis, i la cobertura cau a 0,418. La resta de folds queden entre 0,81 i 0,99. Per la mateixa raó, l'amplada dels pisos sense valoració canvia molt segons el fold (de 0,53 a 0,97 en log), segons si Acomodis cau o no a la calibració. Amb tan pocs hosts grans, la mitjana del 0,800 amaga folds molt diferents.
  * **L'interval només val dins de l'any del model:** d'un any a l'altre la cobertura cau al 24–36 % (decisió 3.2).
  * **Cost:** el model es calibra amb un 20 % de hosts menys. Al producte final es reentrena amb totes les dades després de calibrar, i les amplades es mantenen.
* **Decisió:** el producte dona un **interval del 80 % amb una amplada diferent per als pisos amb valoració i sense**. Triem el 80 % i no el 90 % perquè l'interval del 90 % per a un pis nou fa més de 600 € d'amplada mediana i deixa de ser útil. Advertim que la cobertura no està garantida per a pisos grans d'operadors professionals com Acomodis, ni en un altre moment del mercat.
* **Owner:** David Cabello


### Decisió 3.4: producte final, estimador i mapa de barris
* **Problema:** el producte final ha de ser un estimador (entres un pis i surt el preu amb un interval) i un mapa dels barris. Un mapa amb el preu mitjà de cada barri barreja dues coses: la **ubicació** i el **tipus de pisos** que hi ha. Un barri pot semblar car només perquè hi ha pisos grans.
* **Proposta:**
  * **Estimador** (`src/estimador.py`): model de referència (mitjana Ridge + HistGB, conjunt D) entrenat amb tot el mercat turístic del 2026, amb l'interval del 80 % de la decisió 3.3. Es pot indicar el barri o les coordenades (el barri es dedueix dels polígons oficials), la mida, els banys, les amenities clau i la valoració (sense valoració = pis nou, interval més ample). Les variables es calculen amb la mateixa funció que el model (`afegir_variables` de `src/data_utils.py`). Avisa quan el Ridge i l'HistGB discrepen més d'un 50 %, perquè indica un pis poc habitual al mercat.
  * **Mapa** (`python src/run_w4.py --pas producte`): dos mapes un al costat de l'altre. A l'esquerra, el preu mediana observat a cada barri. A la dreta, el preu que el model dona a **un mateix pis tipus** (el pis sencer més habitual: 4 persones, 2 habitacions, 1 bany, les amenities que té més de la meitat dels pisos, amb valoració) col·locat al punt central dels anuncis de cada barri. La diferència entre els dos mapes és l'efecte del tipus d'oferta. Només els 31 barris amb almenys 30 anuncis turístics, el mateix llindar que el clustering (decisió 2.4).
* **Evidència:** `results/w4_preu_barris.csv`, `figures/w4_mapa_barris.png`.

  ![Mapa de barris](figures/w4_mapa_barris.png)

  | Barri | Anuncis | Preu mediana observat | Pis tipus estimat |
  |---|---|---|---|
  | la Vila Olímpica del Poblenou | 82 | 327 € | 304 € |
  | la Dreta de l'Eixample | 1.411 | 304 € | 302 € |
  | Diagonal Mar i el Front Marítim del Poblenou | 85 | 307 € | 254 € |
  | el Barri Gòtic | 423 | 240 € | 274 € |
  | el Raval | 419 | 193 € | 247 € |
  | Sants - Badal | 49 | 180 € | 215 € |
  | la Maternitat i Sant Ramon | 41 | 184 € | 201 € |

  Exemple de l'estimador (pis sencer de 4 persones, 2 habitacions, 1 bany, aire condicionat, ascensor, rentadora, cuina, balcó i valoració 4,8):

  ```
  python src/estimador.py --barri "la Dreta de l'Eixample" --persones 4 --habitacions 2 --llits 2 --banys 1 --amenities aire_acond,ascensor,rentadora,cuina,balco --valoracio 4.8
  Preu estimat: 227 €/nit · Interval del 80%: 161 – 319 €/nit
  ```
  El mateix pis a Sants - Badal: 171 € (121–240 €). Amb 2 banys i piscina a la Dreta de l'Eixample: 305 € (217–429 €).
* **Anàlisi:**
  * **La ubicació per si sola mou el preu un ×1,5:** el mateix pis val de 201 € (la Maternitat i Sant Ramon) a 304 € (la Vila Olímpica). Al mapa observat la diferència és més gran (de 180 € a 327 €), perquè també hi entra el tipus de pisos.
  * **Alguns barris canvien molt quan es controla el tipus de pis.** El Raval i el Gòtic semblen barats pel preu observat (193 € i 240 €), però el mateix pis hi val 247 € i 274 €: hi ha moltes habitacions (el 56 % i el 43 % dels anuncis, contra el 20 % del mercat) i pisos petits. A Diagonal Mar passa el contrari (307 € observat, 254 € el pis tipus): el 34 % dels anuncis tenen piscina, contra el 5 % del mercat. El preu alt ve en part de l'equipament, no només de la ubicació.
  * **El mapa de la dreta depèn d'un sol pis tipus:** amb un altre pis tipus (una habitació, o un pis amb piscina) l'ordre dels barris pot canviar, perquè l'efecte d'algunes amenities depèn de la zona (decisió 2.1). I es col·loca el pis al punt central de cada barri, no a tot el barri.
  * **L'estimador hereta els límits de les decisions 3.2 i 3.3:** és vàlid per al nivell de preus del 2026, i l'interval no està garantit per a pisos grans d'operadors professionals.
* **Decisió:** el producte final és l'estimador de línia de comandes amb interval i el mapa doble. Al mapa presentem el preu del pis tipus com la resposta a "quant val la ubicació", i el preu observat com la descripció del mercat.
* **Owner:** David Gómez

## Resultats i valoració crítica

### Com ha evolucionat l'error
RMSE_log al mercat turístic del 2026 (criteri cotització), validació agrupada per host:

| Setmana | Model | RMSE_log | MAE € | Evidència |
|---|---|---|---|---|
| 1 | Mediana global | 0,581 | 155 | `results/w1_split_comparison.csv` (5 splits per host) |
| 1 | Ridge log + barri | 0,419 | 124 | `results/w1_split_comparison.csv` |
| 2 | Ridge + barri (GroupKFold 5) | 0,411 ± 0,095 | 124 | `results/w2_model_comparison_2026_cotitzacio.csv` |
| 3 | HistGB, conjunt D | 0,379 | – | `results/w3_ablacio.csv` |
| 3 | **Mitjana Ridge + HistGB, conjunt D** | **0,365 ± 0,095** | **115** | `results/w3_hibrid.csv` |
| 4 | El mateix model al snapshot 2025 (CV dins de l'any) | 0,442 | 75 | `results/w3_hibrid_2025_minimum_nights.csv` |
| 4 | Entrenat amb un any, avaluat amb l'altre | 0,649 – 0,709 | 156 – 171 | `results/w4_ood.csv` |

Un RMSE_log de 0,365 vol dir que l'error típic és d'un factor ×1,44 sobre el preu (e^0,365): per a un pis de 200 €, prediccions habituals entre ~140 € i ~290 €. L'interval del producte (decisió 3.3) ho fa explícit.

### Què fa car un pis
* **La mida i la distribució** (capacitat, habitacions, banys, tipus de pis) és el que més pesa: barrejar-les empitjora l'RMSE_log en 0,261, contra 0,030 de totes les amenities juntes i 0,022 de la ubicació (decisió 2.1). Que el bloc d'ubicació pesi poc al model no vol dir que la ubicació no importi: el mateix pis tipus val de 201 € a 304 € segons el barri (×1,5, decisió 3.4). Pesa menys perquè la mida varia molt més entre pisos que la ubicació.
* **Importa quines amenities hi ha, no quantes.** La piscina és la que més afegeix (+12 a +16 %, més al centre que a la perifèria). El recompte total d'amenities no aporta gairebé res (decisió 2.1).
* **Les valoracions milloren tots els models**, i un pis sense valoració té el doble d'error. Per això l'interval d'un pis nou és més ample (decisions 2.1b i 3.3).

### Què funciona i què no
* **Funciona:**
  * La validació agrupada per host (decisió 0.3) i el preprocessament dins del Pipeline eviten la fuga.
  * Les mateixes decisions es confirmen amb el snapshot 2025, que no s'ha fet servir per triar res (decisió 3.1).
  * L'estructura que aprèn el model es manté d'un any a l'altre: un cop tret el canvi de nivell, l'error és el mateix que dins de l'any (decisió 3.2).
  * L'interval per grups cobreix el 80 % que promet tant als pisos amb valoració com sense (decisió 3.3).
* **No funciona:**
  * **El nivell de preus no es transfereix d'un any a l'altre.** Un mateix pis val ×1,70 més al 2026 que al 2025, i no podem separar si és per la definició del preu, per l'època de l'any o pel mercat (decisió 3.2). El producte només és vàlid amb el nivell del 2026.
  * **Acomodis continua mal predit:** RMSE_log de 0,82 contra 0,33 de la resta (decisió 2.2b). L'interval tampoc el cobreix: al fold on hi és, la cobertura dels pisos sense valoració és de 0,42 (decisió 3.3). Els models no poden predir pisos grans d'un operador que no han vist.
  * **El guany de la mitjana Ridge + HistGB és petit:** al 2025 guanya l'HistGB només per 0,005, i entre anys l'HistGB sol és millor (decisions 3.1 i 3.2). La mantenim perquè és més estable entre folds, no perquè sigui clarament superior.

### Limitacions
1. **La tria del model s'ha fet amb els mateixos folds que l'avaluen** (decisió 2.2b). El 2025 ho mitiga (decisió 3.1), però no tenim un test del 2026 que no s'hagi mirat mai.
2. **Els preus absents no són aleatoris:** falten més en hosts petits i habitacions privades (decisió 0.2). El model representa millor els hosts professionals.
3. **El 2025 i el 2026 no mesuren el mateix preu** (preu anunciat contra cotització, decisió 0.1). La comparació entre anys està limitada per les dades, no pel model.
4. **No fem servir el text de la descripció** ni les ressenyes, que podrien captar la qualitat que les variables estructurades no recullen (els pisos de luxe infrapredits de la W1).

### Què faríem amb més temps
* **Recalibrar el nivell** amb una mostra petita de preus recents abans de fer servir el model en un altre moment, i mesurar quants preus calen.
* Afegir el **text de la descripció** (TF-IDF + Ridge) i comprovar si redueix l'error dels pisos de luxe.
* Tractar els **operadors professionals grans** com un segment propi, amb un model o un interval separats.

