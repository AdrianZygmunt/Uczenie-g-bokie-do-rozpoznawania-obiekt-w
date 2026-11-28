# Sprawozdanie – Laboratorium 7

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów
**Zajęcia nr / temat:** 7 / Gotowe architektury CNN – przegląd i porównanie
**Autor / grupa:** Adrian Zygmunt GL 5.4
**Data:** 28.11.2026

## 1. Cel ćwiczenia

Celem laboratorium było przeprowadzenie własnego benchmarku gotowych architektur CNN z `torchvision.models` (wagi pretrenowane na ImageNet-1K): porównanie ich dokładności top-1 i top-5 (oraz top-3) na samodzielnie zebranych zdjęciach spoza ImageNet, liczby parametrów i czasu inferencji, wskazanie modeli na froncie Pareto, uzasadnienie wyboru modelu dla serwera i dla urządzenia edge/wideo oraz analiza błędów na konkretnych zdjęciach.

## 2. Metoda i implementacja

Wykorzystane narzędzia: Python, PyTorch, torchvision, PIL, matplotlib. Obliczenia wykonano w Google Colab; urządzenie: **cuda**.

**Zbiór zdjęć.** Zebrano 15 zdjęć spoza zbioru ImageNet. Każdemu przypisano jedną klasę referencyjną ImageNet-1K **przed uruchomieniem modeli** (nazwy klas sprawdzono automatycznie względem listy 1000 klas). Zestaw łączy zdjęcia łatwe (pojedynczy, dobrze widoczny obiekt) z trudniejszymi (podobne klasy, mały obiekt, nietypowy kadr lub tło).

| Nr | Plik | Klasa referencyjna |
|---|---|---|
| 1 | 01_tabby.jpg | tabby |
| 2 | 02_golden_retriever.jpg | golden retriever |
| 3 | 03_siberian_husky.jpg | Siberian husky |
| 4 | 04_african_elephant.jpg | African elephant |
| 5 | 05_pizza.jpg | pizza |
| 6 | 06_espresso.jpg | espresso |
| 7 | 07_banana.jpg | banana |
| 8 | 08_school_bus.jpeg | school bus |
| 9 | 09_sports_car.jpg | sports car |
| 10 | 10_airliner.jpg | airliner |
| 11 | 11_lighter.jpg | lighter |
| 12 | 12_volcano.jpg | volcano |
| 13 | 13_laptop.jpg | laptop |
| 14 | 14_acoustic_guitar.jpg | acoustic guitar |
| 15 | 15_mountain_bike.jpg | mountain bike |

**Modele i wagi.** Porównano 6 architektur z wagami ImageNet-1K; liczbę parametrów odczytano z `weights.meta["num_params"]`, a opublikowane metryki z `weights.meta["_metrics"]`. Każdy model otrzymywał obraz przetworzony własnym `weights.transforms()`.

| Model | Wersja wag | Parametry [mln] | Top-1 ImageNet-1K [%] | Top-5 ImageNet-1K [%] |
|---|---|---|---|---|
| AlexNet | IMAGENET1K_V1 | 61,1 | 56,5 | 79,1 |
| VGG-16 | IMAGENET1K_V1 | 138,4 | 71,6 | 90,4 |
| ResNet-18 | IMAGENET1K_V1 | 11,7 | 69,8 | 89,1 |
| ResNet-50 | IMAGENET1K_V2 | 25,6 | 80,9 | 95,4 |
| MobileNetV3-small | IMAGENET1K_V1 | 2,5 | 67,7 | 87,4 |
| EfficientNet-B0 | IMAGENET1K_V1 | 5,3 | 77,7 | 93,5 |

**Metryki.** Dla każdego zdjęcia uporządkowano wszystkie 1000 klas malejąco według logitów. Top-k to odsetek zdjęć, dla których klasa referencyjna jest w pierwszych k pozycjach rankingu. Przy 15 zdjęciach jedno trafienie zmienia wynik o 6,7 pp.

**Pomiar czasu.** Urządzenie: cuda; rozmiar paczki: 1; zakres: sam `forward` (`torch.inference_mode`, tryb `eval`) na wcześniej przygotowanych tensorach, bez wczytywania i preprocessingu. Rozgrzewka: 10 przebiegów, następnie 5 powtórzeń przejścia przez cały zbiór; podano medianę czasu na obraz [ms/obraz]. Przed i po mierzonych przebiegach wywoływano `torch.cuda.synchronize()`.

Kod: https://github.com/AdrianZygmunt/Uczenie-g-bokie-do-rozpoznawania-obiekt-w/tree/main/L7

## 3. Wyniki

**Tabela: Parametry, dokładność na własnym zbiorze i czas inferencji (cuda, batch = 1)**

| Model | Parametry [mln] | Top-1 [%] | Top-3 [%] | Top-5 [%] | Czas [ms/obraz] |
|---|---|---|---|---|---|
| AlexNet | 61,1 | 53,3 | 80,0 | 86,7 | 1,92 |
| VGG-16 | 138,4 | 60,0 | 86,7 | 86,7 | 9,10 |
| ResNet-18 | 11,7 | 60,0 | 80,0 | 80,0 | 2,14 |
| ResNet-50 | 25,6 | 73,3 | 93,3 | 93,3 | 5,55 |
| MobileNetV3-small | 2,5 | 53,3 | 93,3 | 93,3 | 5,24 |
| EfficientNet-B0 | 5,3 | 53,3 | 93,3 | 93,3 | 8,28 |

**Wykres 1: Top-1 na własnych zdjęciach względem liczby parametrów (skala log), z frontem Pareto**

![alt text](fig_pareto.png)

Front Pareto (top-1 na własnym zbiorze): MobileNetV3-small, ResNet-18, ResNet-50. Dla porównania front według opublikowanych top-1 z ImageNet-1K: MobileNetV3-small, EfficientNet-B0, ResNet-50.

**Wykres 2: Pozycja klasy referencyjnej w rankingu 1000 klas (zielone = trafienie top-1)**

![alt text](fig_trafienia.png)

Wszystkie modele rozpoznały (top-1) 7 z 15 zdjęć, a żaden model – 3 z 15. Nierozpoznane przez żaden model: 03_siberian_husky.jpg, 11_lighter.jpg, 13_laptop.jpg.

**Błędy modeli na konkretnych zdjęciach** (klasa referencyjna, predykcja top-1 z prawdopodobieństwem softmax i pozycja klasy referencyjnej w rankingu):

- **01_tabby.jpg** (klasa referencyjna: `tabby`) – AlexNet: tabby (47 %), poz. 1; VGG-16: Egyptian cat (35 %), poz. 3; ResNet-18: Egyptian cat (49 %), poz. 2; ResNet-50: tiger cat (23 %), poz. 2; MobileNetV3-small: tiger cat (42 %), poz. 3; EfficientNet-B0: tiger cat (56 %), poz. 2. Możliwa przyczyna: w ImageNet-1K kilka klas kotów domowych się pokrywa (`tabby`, `tiger cat`, `Egyptian cat`) i różni się głównie subtelnym wzorem sierści, więc model wybiera sąsiednią klasę; poprawna klasa była blisko szczytu (poz. 1–3), a trafił tylko AlexNet.
- **02_golden_retriever.jpg** (klasa referencyjna: `golden retriever`) – AlexNet: clumber (94 %), poz. 10; VGG-16: Great Pyrenees (34 %), poz. 2; ResNet-18: clumber (55 %), poz. 8; ResNet-50: golden retriever (16 %), poz. 1; MobileNetV3-small: clumber (92 %), poz. 3; EfficientNet-B0: kuvasz (23 %), poz. 2. Możliwa przyczyna: modele wskazały inne rasy o jasnej, długiej sierści (`clumber`, `Great Pyrenees`, `kuvasz`), czyli pomyłka dotyczy bliskich ras, a nie rodzaju obiektu; poprawną klasę (poz. 1–10) trafił tylko ResNet-50, i to z niską pewnością (16 %), a AlexNet i MobileNetV3-small były przy tym błędzie bardzo pewne (92–94 %).
- **03_siberian_husky.jpg** (klasa referencyjna: `Siberian husky`) – AlexNet: Eskimo dog (60 %), poz. 2; VGG-16: Eskimo dog (67 %), poz. 2; ResNet-18: Eskimo dog (64 %), poz. 3; ResNet-50: Eskimo dog (45 %), poz. 2; MobileNetV3-small: Eskimo dog (79 %), poz. 3; EfficientNet-B0: Eskimo dog (59 %), poz. 2. Możliwa przyczyna: `Siberian husky` i `Eskimo dog` są klasami bardzo podobnymi wizualnie, więc wszystkie sześć modeli wybrało `Eskimo dog` (45–79 %), a poprawna klasa była tuż za nią (poz. 2–3); to granica rozróżnialności klas, a nie wada pojedynczego modelu.
- **06_espresso.jpg** (klasa referencyjna: `espresso`) – AlexNet: cup (72 %), poz. 3; VGG-16: espresso (47 %), poz. 1; ResNet-18: espresso (47 %), poz. 1; ResNet-50: espresso (47 %), poz. 1; MobileNetV3-small: cup (44 %), poz. 2; EfficientNet-B0: cup (45 %), poz. 2. Możliwa przyczyna: filiżanka z kawą pasuje zarówno do `espresso`, jak i do `cup`; trzy modele (VGG-16, ResNet-18, ResNet-50) wybrały `espresso`, pozostałe `cup`, a poprawna klasa była w obu przypadkach w pierwszej trójce.
- **07_banana.jpg** (klasa referencyjna: `banana`) – AlexNet: jackfruit (30 %), poz. 2; VGG-16: banana (98 %), poz. 1; ResNet-18: banana (79 %), poz. 1; ResNet-50: banana (27 %), poz. 1; MobileNetV3-small: banana (95 %), poz. 1; EfficientNet-B0: banana (79 %), poz. 1. Możliwa przyczyna: tylko najstarszy model, AlexNet, pomylił banana z innym owocem (`jackfruit`, poz. 2); pozostałe pięć modeli rozpoznało go poprawnie.
- **11_lighter.jpg** (klasa referencyjna: `lighter`) – AlexNet: beacon (82 %), poz. 316; VGG-16: beacon (93 %), poz. 353; ResNet-18: beacon (89 %), poz. 777; ResNet-50: beacon (59 %), poz. 267; MobileNetV3-small: beacon (96 %), poz. 444; EfficientNet-B0: beacon (99 %), poz. 866. Możliwa przyczyna: wszystkie modele zgodnie wskazały `beacon` (59–99 %), a klasa referencyjna `lighter` była dopiero na pozycjach 267–866. Tak zgodny wynik sugeruje, że zdjęcie przedstawia latarnię morską (w ImageNet-1K odpowiada jej klasa `beacon`, a nie `lighthouse`), więc pomyłka dotyczy najpewniej doboru klasy referencyjnej, a nie rozpoznania obiektu przez modele.
- **13_laptop.jpg** (klasa referencyjna: `laptop`) – AlexNet: notebook (29 %), poz. 4; VGG-16: notebook (71 %), poz. 2; ResNet-18: notebook (50 %), poz. 2; ResNet-50: notebook (26 %), poz. 3; MobileNetV3-small: notebook (58 %), poz. 2; EfficientNet-B0: notebook (53 %), poz. 3. Możliwa przyczyna: w ImageNet-1K występują dwie bliskoznaczne klasy, `laptop` i `notebook` (komputer przenośny); wszystkie modele wybrały `notebook` (26–71 %), a `laptop` było na pozycjach 2–4, więc pomyłka wynika z niejednoznaczności etykiet, a nie z nierozpoznania obiektu.
- **15_mountain_bike.jpg** (klasa referencyjna: `mountain bike`) – AlexNet: pole (22 %), poz. 3; VGG-16: valley (42 %), poz. 7; ResNet-18: pole (20 %), poz. 7; ResNet-50: mountain bike (22 %), poz. 1; MobileNetV3-small: pole (46 %), poz. 2; EfficientNet-B0: pole (11 %), poz. 2. Możliwa przyczyna: tylko ResNet-50 trafił (22 %); pozostałe modele wskazały `pole` lub `valley`, czyli klasy związane z otoczeniem, co sugeruje, że zareagowały na krajobraz, a nie na rower; zdjęcie ma też najmniejszą rozdzielczość w zestawie (480 × 640).

![alt text](fig_bledy.png)

## 4. Analiza i interpretacja

**Dokładność.** Najwyższe top-1 na własnych zdjęciach (73,3 %) mają: ResNet-50. Kolejność modeli wg top-1 na własnym zbiorze: ResNet-50 (73,3 %) > VGG-16 (60,0 %) > ResNet-18 (60,0 %) > MobileNetV3-small (53,3 %) > EfficientNet-B0 (53,3 %) > AlexNet (53,3 %); według opublikowanych top-1: ResNet-50 (80,9 %) > EfficientNet-B0 (77,7 %) > VGG-16 (71,6 %) > ResNet-18 (69,8 %) > MobileNetV3-small (67,7 %) > AlexNet (56,5 %). Kolejność własna przeczy opublikowanej dla par: EfficientNet-B0 vs VGG-16; EfficientNet-B0 vs ResNet-18 – przy 15 zdjęciach różnice te mogą być efektem doboru zdjęć (jedno zdjęcie = 6,7 pp).

**Parametry i czas.** Najmniej parametrów ma MobileNetV3-small (2,5 mln), najwięcej VGG-16 (138,4 mln, ok. 54 razy więcej). Najszybszy jest AlexNet (1,92 ms/obraz), najwolniejszy VGG-16 (9,10 ms/obraz, ok. 4,7 razy dłużej). Model o najmniejszej liczbie parametrów (MobileNetV3-small) nie jest najszybszy (5,24 ms/obraz) – czas zależy też od kosztu operacji i ich implementacji, a nie tylko od liczby wag.

**Front Pareto.** Na froncie własnego zbioru są: MobileNetV3-small, ResNet-18, ResNet-50. Front według opublikowanych top-1 to: MobileNetV3-small, EfficientNet-B0, ResNet-50, więc różni się od własnego. Przy 15 zdjęciach remisy w top-1 są częste (krok 6,7 pp), więc skład frontu jest wrażliwy na pojedyncze zdjęcie.

**Wybór modelu.** **Serwer (maksymalna dokładność):** ResNet-50 – top-1 73,3 %, top-5 93,3 %, opublikowane top-1 80,9 %; koszt to 25,6 mln parametrów i 5,55 ms/obraz, co przy dostatecznym budżecie czasu i pamięci na serwerze jest akceptowalne. **Edge / wideo (szybkość i mały rozmiar):** ResNet-18 – top-1 60,0 % (najlepszy wynik to 73,3 %), 11,7 mln parametrów; czas 2,14 ms/obraz mieści się w budżecie ok. 18,3 ms na forward przy 30 FPS (33,3 ms minus 15 ms na pozostałe etapy) (pomiar na GPU, CUDA). ResNet-18 leży na froncie Pareto, ma najwyższe top-1 (60,0 %) wśród modeli o mniej niż 25 mln parametrów i jest jednym z najszybszych (2,14 ms; szybszy jest tylko AlexNet, 1,92 ms, ale ma 5 razy więcej parametrów i top-1 53,3 %). MobileNetV3-small jest najmniejszy (2,5 mln parametrów) i też leży na froncie, ale ma niższe top-1 (53,3 %) i w tym pomiarze nie jest szybszy (5,24 ms), bo przy batch = 1 na GPU czas zależy głównie od liczby małych operacji, a nie od liczby wag; na CPU z materiałów zajęć (Apple M4 Pro) ResNet-18 także był szybszy od MobileNetV3-small. Jeśli o wyborze decyduje przede wszystkim rozmiar pamięci, rozsądną alternatywą jest MobileNetV3-small.

**Analiza błędów.** Z 15 zdjęć 7 rozpoznały poprawnie (top-1) wszystkie modele, a 3 (husky, `lighter`, laptop) żaden. Większość błędów to **pomyłki w obrębie bliskich klas**: `tabby` – `tiger cat`/`Egyptian cat`, `Siberian husky` – `Eskimo dog`, `espresso` – `cup`, `laptop` – `notebook` oraz rasy psów podobne do golden retrievera. W takich przypadkach poprawna klasa leży tuż za pierwszą (poz. 2–3), co widać w wynikach top-3 i top-5: MobileNetV3-small i EfficientNet-B0 mają top-1 53,3 %, ale top-3 aż 93,3 %. Ścisła ocena top-1 z jedną etykietą na zdjęcie karze więc także odpowiedzi sensowne semantycznie, zwłaszcza dla `laptop`/`notebook` i `husky`/`Eskimo dog`. Wyjątki, w których poprawna klasa była daleko (poz. 7–10 lub głębiej), to `golden retriever` (AlexNet, ResNet-18), `mountain bike` (VGG-16, ResNet-18) i `lighter` (poz. 267–866): w dwóch pierwszych przypadkach modele wskazały inne rasy albo klasy krajobrazowe (`pole`, `valley`), w trzecim wszystkie modele zgodnie wskazały `beacon`, co wskazuje na problem z etykietą referencyjną (patrz wyżej). Zdjęcia rozpoznane przez wszystkie modele (słoń, pizza, autobus szkolny, samochód sportowy, samolot, wulkan, gitara) to obiekty o wyraźnej, charakterystycznej sylwetce lub teksturze. Najsłabszy pod względem liczby trafień jest AlexNet i modele lekkie (MobileNetV3-small, EfficientNet-B0), które pomyliły się na 7 zdjęciach; ResNet-50 na 4.

**Ograniczenia.** Zbiór liczy 15 zdjęć, więc jedno trafienie to 6,7 pp, a różnice rzędu jednego–dwóch zdjęć nie są istotne statystycznie; przy tak małym zbiorze często zdarzają się remisy w top-1, co zaciera front Pareto. Wyniki zależą od doboru zdjęć i od wersji wag oraz preprocessingu. Czasy zmierzono na GPU (CUDA) dla batch = 1; na docelowym urządzeniu (inne CPU/GPU, inna precyzja) pomiar należy powtórzyć.

## 5. Wnioski

1. Na własnym zbiorze 15 zdjęć najwyższe top-1 uzyskano dla: ResNet-50 (73,3 %); do zastosowań serwerowych wybrano ResNet-50.
2. Do wideo/edge wybrano ResNet-18 (11,7 mln parametrów, 2,14 ms/obraz na GPU); front Pareto własnego zbioru: MobileNetV3-small, ResNet-18, ResNet-50.
3. Liczba parametrów nie przesądza o czasie ani o dokładności: VGG-16 (138,4 mln parametrów, 9,10 ms) ma takie samo top-1 jak ResNet-18 (60,0 %), który ma ok. 12 razy mniej parametrów i działa ok. 4 razy szybciej, a najmniejszy MobileNetV3-small (2,5 mln) nie jest najszybszy. Wniosek ogranicza mały zbiór (15 zdjęć, krok 6,7 pp), obecność bliskich klas ImageNet-1K, które zaniżają top-1 względem top-3/top-5, oraz problem z klasą referencyjną zdjęcia 11, dlatego wybór modelu do realnego zastosowania wymaga większego zbioru i pomiarów na docelowym sprzęcie.
