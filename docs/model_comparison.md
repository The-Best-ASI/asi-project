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
