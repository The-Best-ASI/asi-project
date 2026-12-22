# ADR-3: Model w usłudze, stan systemu i wdrożenie

- **Status:** proponowany
- **Sprint:** S4 (szkic), uzupełniany w S5 i S6
- **Autor:** Tomasz Nehring
- **Recenzent:** todo (recenzent): wypełnić imię i nazwisko

## Kontekst

W Sprincie 4 model z ADR-2 ma działać w API uruchomionym w kontenerze. Ten szkic opisuje tylko
to, jak model trafia do usługi i obrazu. Model produkcyjny to pakiet `model-package:production`
w W&B (katalog `model/` i `metadata.json`). API wczytuje go raz przy starcie.

## Rozważone opcje

1. **Pakiet w obrazie.** Przed `docker build` pobieramy pakiet z W&B, a Dockerfile kopiuje go
   do obrazu.
2. **Pobieranie z W&B przy starcie kontenera.** Obraz zawiera sam kod, bez plików modelu, a usługa
   pobiera artefakt z aliasem `production`.

## Decyzja

Wybieramy **pakiet w obrazie**. Jeden obraz to jedna wersja modelu, a kontener nie potrzebuje internetu i nie łączy się z usługą W&B.
Pakiet ma tylko 11,25 MB, więc niewiele zwiększa obraz.

| Wielkość | Wartość | Skąd pochodzi |
|---|---|---|
| Rozmiar pakietu `production` | 11,25 MB | W&B, model card |
| Pamięć kontenera po `/predict` | ok. 158 MiB | `docker stats`, `docker/README.md` |

## Odrzucone alternatywy

- **Pobieranie z W&B przy starcie**: kontener potrzebowałby `WANDB_API_KEY` już w S4, a każdy
  start zależałby od sieci i od W&B.

## Konsekwencje

- Kontener nie potrzebuje biblioteki `wandb` ani klucza do W&B.
- Nowy model wymaga zbudowania nowego obrazu.
- Maszyna, która buduje obraz, musi mieć dostęp do W&B.
- W obrazie pakiet leży w domyślnym katalogu `data/06_models/production_package`, reszta `data/`
  do obrazu nie trafia.

## Historia

| Data | Zmiana |
|---|---|
| 21.12.2026 | utworzenie szkicu (S4): jak model trafia do usługi i obrazu |
