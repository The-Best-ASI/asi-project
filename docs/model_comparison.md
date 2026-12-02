# Porównanie modeli (Sprint 3)

Runy z 26.11.2026 z projektu W&B
[`the-best-asi/wb-baseline`](https://wandb.ai/the-best-asi/wb-baseline), wszystkie na tym samym
kodzie (`5f0a146`), danych i splicie (`test_size` 0.2, `random_state` 42, w teście 16 400 wierszy).
Metryka główna to recall klasy `Charged Off`.

| Model | Run W&B | Konfiguracja | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|
| DummyClassifier | `jtzjkiuf` | `most_frequent` | 0,000 | 0,000 | 0,000 | 0,724 |
| `logistic_regression` (baseline) | `jtzjkiuf` | `class_weight: balanced`, `liblinear` | 0,562 | 0,397 | 0,465 | 0,643 |
| `ag_fast_medium` | `cu11pfwy` | `medium_quality`, limit 60 s, najlepszy `WeightedEnsemble_L2` | **0,744** | 0,393 | 0,514 | 0,611 |
| `ag_strong_deployment` | `toai2xyi` | `good_quality` + `optimize_for_deployment`, limit 180 s, najlepszy `LightGBM_BAG_L1_FULL` | 0,733 | **0,403** | **0,520** | 0,627 |

Oba AutoGluony trenowaliśmy z `eval_metric: f1` ustawionym lokalnie, mimo że w
`conf/base/parameters.yml` jest `recall`. Wcześniejsze runy z `recall` (na starszym kodzie) dały
modele, które zawsze zwracają `Charged Off`, więc ich tu nie ma.

## Metryka główna a koszt uruchomienia modelu

| Model | Recall | Czas predykcji 16 400 wierszy [s] | Rozmiar artefaktu [MB] | Pamięć po wczytaniu [MB] |
|---|---|---|---|---|
| `logistic_regression` (baseline) | 0,562 | 0,047 | 0,01 | 175,04 |
| `ag_fast_medium` | **0,744** | 0,825 | 708,91 | 252,02 |
| `ag_strong_deployment` | 0,733 | 0,102 | 1,56 | 209,12 |

Mierzy to `src/asi_project/system_metrics.py`, wyniki są w summary runów pod `system/*`. Czas to
`predict()` na całym zbiorze testowym, rozmiar to wszystkie pliki modelu, a pamięć to RSS nowego
procesu po wczytaniu modelu, czyli razem z interpreterem i bibliotekami.

## Wybór modelu produkcyjnego

Wybieramy `ag_strong_deployment` (run `toai2xyi`). Ma o ok. 0,01 niższy recall niż `ag_fast_medium`,
czyli przeocza 1211 zamiast 1157 z 4528 `Charged Off`, ale lepsze F1 i precision. Do tego artefakt
jest ok. 450 razy mniejszy, predykcja ok. 8 razy szybsza, a proces zajmuje o 43 MB mniej pamięci.

Baseline jest najmniejszy i najszybszy, tylko że przeocza 1983 niespłacone kredyty, o 772 więcej niż
wybrany model.

Więcej o decyzji w [ADR-2](adr/0002-wybor-modelu-produkcyjnego.md).
