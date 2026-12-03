# Sprawozdanie – Laboratorium 8

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów
**Zajęcia nr / temat:** 8 / ResNet – blok rezydualny i głębokie sieci
**Autor / grupa:** Adrian Zygmunt GL 5.4
**Data:** 02.12.2026

## 1. Cel ćwiczenia

Celem laboratorium było zbadanie wpływu głębokości sieci i połączeń rezydualnych na przebieg treningu i trafność klasyfikacji. Zaimplementowano blok `BasicBlock` z przełączanym skrótem (wariant plain i rezydualny), zbudowano cztery modele (dwie głębokości × plain/rezydualny) i wytrenowano je na zbiorze FashionMNIST w identycznych warunkach. Porównano straty treningowe w kolejnych epokach, trafność testową oraz liczbę parametrów, liczbę bloków i rozmiar wejścia z `torchvision.models.resnet18`. Wykonano wyłącznie zakres podstawowy.

## 2. Metoda i implementacja

Wykorzystane narzędzia: Python, PyTorch, torchvision, matplotlib. Obliczenia wykonano w Google Colab na GPU Tesla T4. Zbiór: FashionMNIST (60 000 obrazów treningowych i 10 000 testowych, 10 klas, wejście 1 × 28 × 28), normalizacja średnią 0,2860 i odchyleniem 0,3530, bez augmentacji.

**BasicBlock.** Gałąź główna: splot 3 × 3 → BatchNorm → ReLU → splot 3 × 3 → BatchNorm; krok bloku ustawiony w pierwszym splocie. W wariancie rezydualnym wynik gałęzi głównej jest sumowany ze skrótem, po czym działa ReLU: skrót tożsamościowy przy zgodnych kształtach, a projekcja (splot 1 × 1 z krokiem bloku + BatchNorm) gdy blok zmienia liczbę kanałów lub rozdzielczość. W wariancie plain blok ma tę samą gałąź główną, ale bez sumy i skrótu (flaga `residual=False`).

**Sieć `ResNetSmall`.** Stem (splot 3 × 3, 16 kanałów, BN, ReLU) → trzy etapy po `n` bloków o 16, 32 i 64 kanałach (pierwszy blok etapów 2 i 3 ma krok 2: 16 × 28 × 28 → 32 × 14 × 14 → 64 × 7 × 7) → globalne uśrednianie (GAP) → warstwa liniowa na 10 klas. Zbudowano cztery modele o takim samym układzie bloków i kanałów w gałęzi głównej w obrębie każdej głębokości:

| Model | Układ bloków | Skróty |
|---|---|---|
| Płytsza plain | (2, 2, 2) | nie |
| Płytsza residual | (2, 2, 2) | tak |
| Głębsza plain | (4, 4, 4) | nie |
| Głębsza residual | (4, 4, 4) | tak |

**Konfiguracja treningu (identyczna dla wszystkich modeli).** 10 epok, `batch_size = 128`, optymalizator Adam, `lr = 1e-3`, funkcja straty: entropia krzyżowa, ziarno losowania 42 (to samo ziarno inicjalizacji i tasowania). Podział danych: oficjalny podział FashionMNIST na zbiór treningowy i testowy, wspólny dla wszystkich wariantów. W każdej epoce zapisywano średnią stratę treningową, trafność treningową i trafność testową.

Kod: https://github.com/AdrianZygmunt/Uczenie-g-bokie-do-rozpoznawania-obiekt-w/tree/main/L8

## 3. Wyniki

**Tabela 1: Wyniki czterech wariantów na FashionMNIST (10 epok)**

| Model | Układ bloków | Skróty | Strata tr. (ost. epoka) | Acc tr. (ost.) | **Acc test (po ost. epoce)** | Najwyższa acc test w trakcie* | Różnica tr.–test | Czas treningu [s] |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Płytsza plain | (2, 2, 2) | nie | 0,1375 | 94,98 % | **92,28 %** | 92,43 % | 2,70 pp | 175,0 |
| Płytsza residual | (2, 2, 2) | tak | 0,1317 | 95,24 % | **91,16 %** | 92,12 % | 4,08 pp | 177,3 |
| Głębsza plain | (4, 4, 4) | nie | 0,1847 | 93,27 % | **90,84 %** | 91,86 % | 2,42 pp | 201,5 |
| Głębsza residual | (4, 4, 4) | tak | 0,1184 | 95,61 % | **91,31 %** | 92,16 % | 4,30 pp | 207,2 |

\*Wartość pomocnicza: trafność testowa była liczona po każdej epoce, więc wybór najlepszej epoki na zbiorze testowym jest optymistyczny. Podstawą wniosków jest trafność po ostatniej epoce.

**Tabela 2: Strata treningowa w kolejnych epokach**

| Epoka | Płytsza plain | Płytsza residual | Głębsza plain | Głębsza residual |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 0,5428 | 0,4897 | 0,6401 | 0,4664 |
| 2 | 0,2966 | 0,2919 | 0,3653 | 0,2822 |
| 3 | 0,2497 | 0,2492 | 0,3014 | 0,2392 |
| 4 | 0,2192 | 0,2190 | 0,2634 | 0,2081 |
| 5 | 0,2037 | 0,1999 | 0,2507 | 0,1922 |
| 6 | 0,1845 | 0,1826 | 0,2259 | 0,1705 |
| 7 | 0,1709 | 0,1688 | 0,2171 | 0,1589 |
| 8 | 0,1607 | 0,1550 | 0,2062 | 0,1416 |
| 9 | 0,1502 | 0,1423 | 0,1950 | 0,1291 |
| 10 | 0,1375 | 0,1317 | 0,1847 | 0,1184 |

**Wykresy: Krzywe straty treningowej, trafności treningowej i testowej dla czterech modeli**

![alt text](wykres.png)

**Tabela 3: Porównanie z `torchvision.models.resnet18`**

| Model | Liczba parametrów | Liczba bloków (BasicBlock) | Docelowy rozmiar wejścia (C × H × W) |
|---|---:|:---:|:---:|
| ResNetSmall (2, 2, 2), plain | 172 218 | 6 | 1 × 28 × 28 |
| ResNetSmall (2, 2, 2), residual | 174 970 | 6 | 1 × 28 × 28 |
| ResNetSmall (4, 4, 4), plain | 366 650 | 12 | 1 × 28 × 28 |
| ResNetSmall (4, 4, 4), residual | 369 402 | 12 | 1 × 28 × 28 |
| `torchvision.models.resnet18` | 11 689 512 | 8 | 3 × 224 × 224 |

## 4. Analiza i interpretacja

**Wpływ głębokości w rodzinie plain (degradacja).** Głębsza sieć plain (4, 4, 4) ma wyższą stratę treningową niż płytsza (2, 2, 2) w każdej z 10 epok: 0,6401 wobec 0,5428 w epoce 1 i 0,1847 wobec 0,1375 w epoce 10 (o 34 % więcej), a trafność treningowa jest niższa (93,27 % wobec 94,98 %). Zgodnie z definicją z materiałów zajęć jest to objaw degradacji: dodatkowe warstwy nie poprawiły dopasowania do danych treningowych, lecz je pogorszyły, czyli problem leży w optymalizacji, a nie w przeuczeniu. Trafność testowa po ostatniej epoce także spadła (92,28 % → 90,84 %, −1,44 pp).

**Wpływ głębokości w rodzinie rezydualnej.** W sieciach ze skrótami zależność jest odwrotna: głębsza sieć (4, 4, 4) ma niższą stratę treningową niż płytsza w każdej epoce (0,1184 wobec 0,1317 w epoce 10, o 10 % mniej) i wyższą trafność treningową (95,61 % wobec 95,24 %). Trafność testowa praktycznie się nie zmieniła (91,31 % wobec 91,16 %, +0,15 pp; najwyższa w trakcie treningu 92,16 % wobec 92,12 %).

**Wpływ połączeń rezydualnych przy tej samej głębokości.** Przy (2, 2, 2) skróty dają tylko niewielką poprawę treningu (strata 0,1317 wobec 0,1375, o 4 % mniej; trafność treningowa +0,26 pp). Przy (4, 4, 4) różnica jest duża: strata 0,1184 wobec 0,1847 (o 36 % mniej), trafność treningowa 95,61 % wobec 93,27 % (+2,34 pp). Różnica między siecią plain a rezydualną rośnie więc z głębokością, co jest zgodne z ideą, że skrót ułatwia optymalizację głębszych sieci. Czas treningu rośnie o ok. 15–17 % przy podwojeniu liczby bloków i o 1–3 % po dodaniu skrótów (projekcje są tanie).

**Trafność testowa.** Lepsze dopasowanie do treningu nie przełożyło się na wyraźnie lepszą trafność testową: po ostatniej epoce najwyższy wynik ma płytsza sieć plain (92,28 %), a pozostałe mieszczą się w przedziale 90,84–91,31 %. Sieci rezydualne mają większą różnicę między trafnością treningową a testową (4,1–4,3 pp wobec 2,4–2,7 pp), czyli lepiej dopasowują się do zbioru treningowego, ale nie uogólniają lepiej – podobnie jak w przykładzie z notatnika ćwiczeniowego (niższa strata treningowa przy niemal identycznej trafności końcowej). Trafność testowa zmienia się też z epoki na epokę o 1–3 pp (np. głębsza residual: 89,81 % w epoce 2, 86,40 % w epoce 3, 91,50 % w epoce 4), więc różnice rzędu 1 pp między modelami mieszczą się w tym rozrzucie i nie dają podstaw do rankingu modeli według trafności testowej.

**Porównanie z ResNet-18.** Nasze sieci mają 172–369 tys. parametrów, czyli 32–68 razy mniej niż ResNet-18 (11,7 mln), mimo że wariant (4, 4, 4) ma więcej bloków (12 wobec 8). Wynika to z węższych warstw (16–64 kanały wobec 64–512), prostszego stemu (splot 3 × 3 bez max poolingu zamiast splotu 7 × 7 z krokiem 2 i max poolingu) i mniejszej głowicy (64 → 10 zamiast 512 → 1000). Wejście jest też mniejsze (1 × 28 × 28 wobec 3 × 224 × 224). Różnica 2 752 parametrów między wariantem rezydualnym a plain jest taka sama przy obu głębokościach i pochodzi wyłącznie z projekcji 1 × 1 z BatchNorm przy przejściach 16 → 32 (512 + 64 parametry) i 32 → 64 (2 048 + 128); dodatkowe bloki w głębszym modelu mają skróty tożsamościowe bez parametrów.

**Ograniczenia.** (1) Każdy model trenowano jeden raz z jednym ziarnem, więc nie znamy rozrzutu wyników między uruchomieniami. (2) Zbiór podzielono tylko na trening i test, bez osobnego zbioru walidacyjnego, a trafność testową obliczano po każdej epoce; dlatego jako wynik końcowy użyto trafności po ostatniej epoce, a wartości „najwyższa w trakcie” traktujemy jako pomocnicze i optymistyczne. (3) Trening trwał tylko 10 epok bez augmentacji ani regularyzacji, a FashionMNIST jest zbiorem łatwym (trafność powyżej 90 % dla wszystkich modeli), więc różnice między architekturami są niewielkie. (4) Czas treningu obejmuje ewaluację po każdej epoce i zależy od sprzętu (Tesla T4).

## 5. Wnioski

1. **Głębokość.** W sieciach plain zwiększenie liczby bloków z (2, 2, 2) do (4, 4, 4) pogorszyło trening (strata treningowa wyższa w każdej epoce, 0,1847 wobec 0,1375 na końcu) i trafność testową (92,28 % → 90,84 %), co jest przykładem degradacji. W sieciach rezydualnych ta sama zmiana poprawiła trening (strata 0,1317 → 0,1184), a trafność testowa pozostała praktycznie bez zmian (91,16 % → 91,31 %).
2. **Połączenia rezydualne.** Przy tej samej głębokości skróty obniżyły stratę treningową: nieznacznie dla (2, 2, 2) (o 4 %) i wyraźnie dla (4, 4, 4) (o 36 %), a koszt to zaledwie 2 752 dodatkowe parametry (projekcje) i 1–3 % czasu. Różnica między siecią plain a rezydualną rośnie z głębokością. Poprawa dopasowania do treningu nie przełożyła się jednak na wyższą trafność testową w tym eksperymencie.
3. **Kierunki poprawy.** Wiarygodniejsze wnioski o trafności wymagałyby osobnego zbioru walidacyjnego (np. 55 000 / 5 000 z zachowaniem zbioru testowego do końcowej oceny), kilku powtórzeń z różnymi ziarnami i uśrednienia wyników; warto też sprawdzić trzecią głębokość (np. (6, 6, 6)), zbiór CIFAR-10 oraz normy gradientów w pierwszych warstwach, co powinno jeszcze wyraźniej pokazać różnicę między sieciami plain i rezydualnymi.
