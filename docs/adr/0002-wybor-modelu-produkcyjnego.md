# ADR-2: Wybór modelu produkcyjnego i jego postać jako artefaktu

- **Status:** proponowany
- **Sprint:** S3
- **Autor:** Tomasz Nehring
- **Recenzent:** imię i nazwisko (do uzupełnienia przez osobę robiącą review)

## Kontekst

W Sprincie 3 wybieramy model, który w Sprincie 4 trafi do API. Główną metryką jest recall
klasy `Charged Off` (uzasadnienie jest w README), ale model ma potem działać w usłudze, więc
patrzymy też na czas predykcji, rozmiar artefaktu i pamięć.

Porównujemy runy z W&B (`the-best-asi/wb-baseline`) z 26.11.2026. Runy z tabeli mają ten sam kod,
te same dane i ten sam split, zbiór testowy ma 16 400 wierszy.

## Rozważone opcje

1. **Baseline** (`logistic_regression`, run `jtzjkiuf`): Pipeline ze sklearn ze Sprintu 1, teraz
   trenowany w Kedro.
2. **`ag_fast_medium`** (run `cu11pfwy`): AutoGluon `medium_quality`, limit 60 s.
3. **`ag_strong_deployment`** (run `toai2xyi`): AutoGluon `good_quality` z
   `optimize_for_deployment`, limit 180 s.

Pełne wyniki są w [porównaniu modeli](../model_comparison.md).

## Decyzja

Wybieramy **`ag_strong_deployment`** (najlepszy model to `LightGBM_BAG_L1_FULL`).

Ma recall niższy od `ag_fast_medium` tylko o ok. 0,01 (przeocza 1211 z 4528 niespłaconych
kredytów, a `ag_fast_medium` 1157), ma za to lepsze F1 i precision. Artefakt jest ok. 450 razy
mniejszy, a predykcja ok. 8 razy szybsza. Przy obrazie Dockera i API w Sprincie 4 to się liczy
bardziej niż ten ułamek recallu.

| Wielkość | `ag_strong_deployment` | `ag_fast_medium` | Skąd pochodzi |
|---|---|---|---|
| Recall | 0,733 | 0,744 | W&B, zbiór testowy |
| Rozmiar artefaktu | 1,56 MB | 708,91 MB | W&B |
| Czas predykcji 16 400 wierszy | 0,102 s | 0,825 s | W&B |
| Pamięć po wczytaniu modelu | 209,12 MB | 252,02 MB | W&B |

Baseline ma recall 0,562.

Dalej przekazujemy model jako pakiet z `model_package.py`: podkatalog `model/` z zapisanym
`TabularPredictor` i plik `metadata.json` (cechy, target, metryki, Git SHA, wersje bibliotek). Pakiet
trafi do W&B jako artefakt z aliasem `production`, a API wczyta go przez `load_model_package()`.

## Odrzucone alternatywy

- **`ag_fast_medium`**: ma najwyższy recall z porównywanych, ale artefakt waży 708,91 MB.
  Za ok. 0,01 recallu to za dużo jak na usługę.
- **`logistic_regression`**: najmniejszy i najszybszy, ale przeocza 1983 z 4528 niespłaconych
  kredytów, czyli o 772 więcej niż wybrany model.
- **AutoGluon z `eval_metric: recall`** (runy `ralwndow` i `xfcgstn5`, na starszym kodzie): oba modele zawsze
  zwracają `Charged Off` (recall 1,0, accuracy 0,276), więc w ogóle nie rozróżniają klas.

## Konsekwencje

- Mały artefakt szybko się pobiera z W&B i prawie nie zwiększa obrazu Dockera.
- W obrazie API musi być `autogluon.tabular`, sam sklearn nie wystarczy.
- Precision to tylko 0,403, więc wynik modelu powinien kierować wniosek do sprawdzenia, a nie go
  od razu odrzucać.
- Do zrobienia: w `conf/base/parameters.yml` dalej jest `eval_metric: recall`, a runy z tabeli
  trenowaliśmy z `f1` ustawionym lokalnie. Przed kolejnym treningiem trzeba to
  zmienić na `f1` (ważne dla pakietu `production`, issues #46-#48), bo runy z `recall` dały modele
  zwracające zawsze `Charged Off`.

## Historia

| Data | Zmiana |
|---|---|
| 02.12.2026 | utworzenie |
