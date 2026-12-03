# Model Card

> Minimalną Model Card wypełnia zespół w Sprincie 3, a aktualizuje w Sprincie 6.

## Model

- Typ modelu i jego wersja (alias `production` w W&B): AutoGluon, konfiguracja
  `ag_strong_deployment`, najlepszy model `LightGBM_BAG_L1_FULL`, wersja pakietu `1.0.0`.
  Opublikowany jako W&B Artifact `the-best-asi/wb-baseline/model-package:v0` z aliasem `production`
  (run treningowy `mjtinod1`, run publikacji `k2hri19q`). Uzasadnienie wyboru konfiguracji jest w
  [porównaniu modeli](model_comparison.md).
- Data utworzenia i autor runu: 03.12.2026, `garnaalpak` w W&B.

## Przeznaczenie

- Problem (binary classification) i klasa pozytywna: target `Loan Status`, klasa pozytywna
  `Charged Off`, czyli kredyt niespłacony.
- Użytkownik systemu i decyzja, którą wspiera model: analityk ryzyka kredytowego. Model wskazuje
  wnioski do sprawdzenia, decyzję podejmuje człowiek.
- Zastosowania, do których model nie jest przeznaczony: automatyczne odrzucanie wniosków i ocena
  klientów z innego banku czy okresu bez ponownej ewaluacji.

## Dane

- Dataset (id z `docs/datasets.md`) i fingerprint danych: `bank_loan_status`,
  `40b2f45ba4bacebb641bdcb0db290cd66c54fbeb334514ee9ba93f6825494894`.
- Strategia splitu z kontraktu i liczebności zbiorów: `stratified_random` 80/20, `random_state` 42.
  Po usunięciu duplikatów `Loan ID` train ma 65 599 rekordów, test 16 400.

## Metryki

- Metryka główna na zbiorze testowym, w porównaniu z DummyClassifier: recall `Charged Off` 0,803,
  Dummy ma 0, baseline LogisticRegression 0,562.
- Pozostałe metryki i macierz pomyłek: precision 0,385, F1 0,520, accuracy 0,591. TN 6058,
  FP 5814, FN 890, TP 3638. Metryki systemowe: czas predykcji 16 400 wierszy 0,182 s, rozmiar
  artefaktu 11,25 MB, pamięć po wczytaniu 176,87 MB.

## Ograniczenia i ryzyka

- Ograniczenia danych (z `docs/datasets.md`): zbiór z Kaggle z 2017 r., licencja „Unknown”, bez
  opisu pochodzenia, więc nie wiemy, z jakiego banku i okresu są dane.
- Znane błędy i sytuacje, w których model zawodzi: dużo fałszywych alarmów, 5814 spłaconych
  kredytów oznacza jako `Charged Off`, a 890 niespłaconych przepuszcza. Etykiety są tylko dla
  udzielonych kredytów, a `Annual Income` i `Home Ownership` mogą zastępować płeć czy wiek, więcej
  w EDA.

## Wersje

- Wersje bibliotek modelu i git SHA treningu: python 3.11.18, autogluon.tabular 1.6.3,
  scikit-learn 1.7.2, pandas 2.3.3, numpy 2.2.6, wandb 0.30.0, git SHA `d266c1b` (z `eval_metric: f1`
  w `conf/base/parameters.yml`).
