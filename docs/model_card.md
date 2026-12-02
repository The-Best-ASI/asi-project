# Model Card

> Minimalną Model Card wypełnia zespół w Sprincie 3, a aktualizuje w Sprincie 6.

## Model

- Typ modelu i jego wersja (alias `production` w W&B): AutoGluon, konfiguracja
  `ag_strong_deployment`, najlepszy model `LightGBM_BAG_L1_FULL` z runu `toai2xyi`. Uzasadnienie
  wyboru jest w [porównaniu modeli](model_comparison.md).
  TODO (#46-#48): wersja artefaktu z aliasem `production`, gdy będzie w W&B. Jeśli pakiet powstanie
  z nowego treningu, zaktualizować też run i metryki.
- Data utworzenia i autor runu: 26.11.2026, `sokolowskipiotr297` w W&B.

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

- Metryka główna na zbiorze testowym, w porównaniu z DummyClassifier: recall `Charged Off` 0,733,
  Dummy ma 0, baseline LogisticRegression 0,562.
- Pozostałe metryki i macierz pomyłek: precision 0,403, F1 0,520, accuracy 0,627. TN 6965,
  FP 4907, FN 1211, TP 3317.

## Ograniczenia i ryzyka

- Ograniczenia danych (z `docs/datasets.md`): zbiór z Kaggle z 2017 r., licencja „Unknown”, bez
  opisu pochodzenia, więc nie wiemy, z jakiego banku i okresu są dane.
- Znane błędy i sytuacje, w których model zawodzi: dużo fałszywych alarmów, 4907 spłaconych
  kredytów oznacza jako `Charged Off`, a 1211 niespłaconych przepuszcza. Etykiety są tylko dla
  udzielonych kredytów, a `Annual Income` i `Home Ownership` mogą zastępować płeć czy wiek, więcej
  w EDA.

## Wersje

- Wersje bibliotek modelu i git SHA treningu: python 3.11.18, autogluon.tabular 1.6.3,
  scikit-learn 1.7.2, pandas 2.3.3, numpy 2.2.6, git SHA `5f0a146` (ten sam kod co `97eebbf`
  na `main`). Runy trenowaliśmy z `eval_metric: f1` ustawionym lokalnie, w repo jest `recall`.
  Na starszym kodzie dwa runy z `recall` dały same `Charged Off`.
