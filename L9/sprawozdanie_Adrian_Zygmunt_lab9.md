# Sprawozdanie – Laboratorium 9

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów
**Zajęcia nr / temat:** 9 / Klasyfikacja klatek własnego nagrania gotowymi modelami
**Autor / grupa:** Adrian Zygmunt GL 5.4
**Data:** 09.12.2026

## 1. Cel ćwiczenia

Celem było porównanie dwóch gotowych klasyfikatorów ImageNet-1K, ResNet-50 i MobileNetV3-Large, na klatkach własnego nagrania: sprawdzenie, kiedy etykieta top-1 zgadza się z zawartością kadru, oraz czy potok przetwarzania nadąża za tempem nagrania, także przy wywoływaniu modelu co N klatek.

## 2. Metoda i implementacja

Narzędzia: Python, PyTorch, torchvision, OpenCV, pandas, matplotlib, Google Colab (GPU).

**Nagranie i adnotacje.** Film (15,5 s, 540 × 960 px, pionowy) przedstawia trzy przedmioty z różnych klas ImageNet-1K, pokazane osobno, a na końcu razem: myszkę (`mouse`), klawiaturę (`computer keyboard`) i długopis kulkowy (`ballpoint`, zbliżenie). Odcinki oznaczono przed uruchomieniem modeli na podstawie oglądu filmu (granice z dokładnością ok. 0,1 s), przedziałami `[początek, koniec)`. Czas klatki to `i / FPS`.

**Modele.** ResNet-50 i MobileNetV3-Large, oba z wagami `IMAGENET1K_V2`, z `weights.transforms()` (skalowanie do 232 px, wycinek środkowy 224 × 224, normalizacja), `model.eval()`, `torch.inference_mode()` i konwersją BGR → RGB. Etykieta top-1 z prawdopodobieństwem jest nakładana na pełną klatkę, a film zapisywany w rozdzielczości i z tempem wejścia. Dla każdego modelu zapisano CSV (klatka, czas, top-1, top-2, top-3).

**Pomiar czasu.** Po wczytaniu wag i rozgrzewce zegar obejmuje odczyt, preprocessing, inferencję, nanoszenie etykiet i zapis pliku. Sprawdzono N = 1, 2, 4 i 8 (między wywołaniami pokazywana jest ostatnia predykcja; odczyt i zapis dotyczą wszystkich klatek), po 3 przebiegi, mediana czasu.

Kod: https://github.com/AdrianZygmunt/Uczenie-g-bokie-do-rozpoznawania-obiekt-w/tree/main/L9

## 3. Wyniki

**Statystyki pliku:** 540 × 960, nominalny FPS 30,0, klatki w metadanych 465, odczytane 465, długość 465 / 30 = 15,5 s.

**Tabela 1: Odcinki**

| Nr | Odcinek | Przedział [s) | Klatki | Typ | Klasy |
|---|---|---|---|---|---|
| 0 | mysz | [0,0; 2,9) | 0–86 | jeden przedmiot | mouse |
| 1 | przejście mysz → klawiatura | [2,9; 3,9) | 87–116 | przejście | – |
| 2 | klawiatura | [3,9; 6,9) | 117–206 | jeden przedmiot | computer keyboard |
| 3 | przejście klawiatura → długopis | [6,9; 7,7) | 207–230 | przejście | – |
| 4 | długopis (zbliżenie) | [7,7; 9,8) | 231–293 | jeden przedmiot | ballpoint |
| 5 | przejście długopis → ujęcie ogólne | [9,8; 11,8) | 294–353 | przejście | – |
| 6 | kilka przedmiotów | [11,8; 15,5) | 354–464 | kilka przedmiotów | klawiatura, długopis, mysz |

**Tabela 2: Zgodność top-1 w odcinkach z jednym przedmiotem (N = 1)**

| Odcinek (klasa) | Klatek | ResNet-50 top-1 | ResNet-50 top-3 | MobileNetV3-L top-1 | MobileNetV3-L top-3 |
|---|---|---|---|---|---|
| mysz (`mouse`) | 87 | 87 (100 %) | 87 (100 %) | 87 (100 %) | 87 (100 %) |
| klawiatura (`computer keyboard`) | 90 | 0 (0 %) | 90 (100 %) | 0 (0 %) | 90 (100 %) |
| długopis (`ballpoint`) | 63 | 2 (3,2 %) | 3 (4,8 %) | 0 (0 %) | 21 (33,3 %) |
| razem | 240 | 89 (37,1 %) | – | 87 (36,2 %) | – |

**Wykres 1: Zgodność top-1 na osi czasu**

![alt text](1.png)

**Wykres 2: Etykieta referencyjna i predykcje obu modeli na osi czasu**

![alt text](2.png)

**Przykładowe pomyłki** (czerwony prostokąt – obszar przekazany modelowi):

| Klatka | Klasa docelowa | ResNet-50 (top-3) | MobileNetV3-Large (top-3) |
|---|---|---|---|
| 117 (3,90 s) | `computer keyboard` | `space bar` (25 %), `hand-held computer`, `computer keyboard` | `space bar` (41 %), `computer keyboard`, `typewriter keyboard` |
| 192 / 193 (6,40 / 6,43 s) | `computer keyboard` | `space bar` (25 %), `computer keyboard`, `typewriter keyboard` | `space bar` (43 %), `computer keyboard`, `typewriter keyboard` |
| 293 (9,77 s) | `ballpoint` | `shovel` (16 %), `hammer`, `hatchet` | `swab` (14 %), `drumstick`, `ballpoint` |

**Wykres 3: Klatki z pomyłkami ResNet-50**

![alt text](3.png)

**Wykres 4: Klatki z pomyłkami MobileNetV3-Large**

![alt text](4.png)

**Przejścia.** W przejściu mysz → klawiatura ResNet-50 utrzymywał `mouse` do klatki 100 (3,33 s), MobileNetV3-Large do klatki 104 (3,47 s); potem oba podawały `space bar`. W przejściach z rozmyciem (klatki 294–305) etykiety są przypadkowe (`cocktail shaker`, `mousetrap`, `wardrobe`, `beer glass`).

**Kilka przedmiotów (klatki 354–464).** Etykiety top-1: ResNet-50 – `space bar` 64,9 %, `computer keyboard` 35,1 %; MobileNetV3-Large – `computer keyboard` 98,2 %, `space bar` 1,8 %. Żaden model nie podał w top-1 myszy ani długopisu. Na czterech pokazanych klatkach `mouse` jest trzecie w top-3 u obu modeli w klatkach 390, 427 i 464, długopisu w top-3 nie ma.

**Wykres 5: Ujęcie z kilkoma przedmiotami**

![alt text](5.png)

**Tabela 3: Przepustowość potoku (mediana z 3 przebiegów, nominalny FPS = 30,0)**

| Model | N | Klatek | Wywołań modelu | Czas [s] | Przepustowość [kl./s] | Osiąga 30 kl./s |
|---|---|---|---|---|---|---|
| ResNet-50 | 1 | 465 | 465 | 11,67 | 39,9 | tak |
| ResNet-50 | 2 | 465 | 233 | 8,08 | 57,5 | tak |
| ResNet-50 | 4 | 465 | 117 | 5,19 | 89,6 | tak |
| ResNet-50 | 8 | 465 | 59 | 4,09 | 113,6 | tak |
| MobileNetV3-Large | 1 | 465 | 465 | 10,92 | 42,6 | tak |
| MobileNetV3-Large | 2 | 465 | 233 | 7,03 | 66,2 | tak |
| MobileNetV3-Large | 4 | 465 | 117 | 4,87 | 95,5 | tak |
| MobileNetV3-Large | 8 | 465 | 59 | 4,07 | 114,2 | tak |

Najmniejsze sprawdzone N osiągające nominalny FPS: **N = 1 dla obu modeli**.

**Wykres 6: Przepustowość w zależności od N**

![alt text](6.png)

**Opóźnienie pierwszej poprawnej etykiety od początku odcinka [ms]:** mysz – 0 dla obu modeli i wszystkich N; długopis, ResNet-50 – 0 (N = 1, 2, 4) i 33 (N = 8). Dla klawiatury i dla długopisu u MobileNetV3-Large nie było poprawnego top-1, więc opóźnienia nie da się wyznaczyć.

## 4. Analiza i interpretacja

**Mysz.** Oba modele trafiły w każdej klatce (100 %): przedmiot jest duży, wyraźny i leży na jednolitym tle.

**Klawiatura: 0 % top-1, 100 % top-3.** Przez cały odcinek oba modele podawały `space bar`, a `computer keyboard` było drugie lub trzecie. To nie brak rozpoznania, tylko niejednoznaczność zbioru etykiet: ImageNet-1K ma osobną klasę `space bar`, a zbliżenie rzędów klawiszy może ją przypominać. Ścisłe top-1 względem jednej klasy karze więc oba modele, a top-3 daje pełną zgodność.

**Długopis.** ResNet-50 trafił w 2 z 63 klatek, MobileNetV3-Large w żadnej (`ballpoint` jest w jego top-3 w 21 klatkach). Prawdopodobne przyczyny (hipotezy z jednego nagrania): wycinek środkowy 224 × 224 (ok. 520 px z 540 × 960) obcina końcówkę i część klipsa, więc zostaje wąski, wydłużony przedmiot na drewnie (`shovel`, `hammer`, `hatchet`, `swab`, `drumstick`), a kartonowy korpus i brak typowego kontekstu utrudniają rozpoznanie. ResNet-50 podawał `ballpoint` w klatkach 226 i 228–232 (7,53–7,77 s), gdy długopis był mniejszy w kadrze, co sugeruje wpływ skali.

**Przejścia.** Etykieta zmienia się z opóźnieniem względem kadru (`mouse` utrzymuje się 0,4–0,6 s po początku przejścia, bo myszka jest jeszcze w kadrze), a w rozmytych klatkach jest przypadkowa, bo żadna klasa nie opisuje takiego obrazu.

**Kilka przedmiotów.** Etykieta dotyczy całej klatki, więc model wskazuje przedmiot dominujący (klawiaturę). MobileNetV3-Large jest stabilny, a ResNet-50 przełącza się między `space bar` i `computer keyboard`. Obecność `mouse` na trzecim miejscu nie wskazuje położenia ani liczby przedmiotów.

**Porównanie modeli.** Zgodność top-1 jest niemal identyczna (37,1 % i 36,2 %) i zdominowana przez odcinek z myszką. Różnią się top-3 dla długopisu (4,8 % vs 33,3 %) i stabilnością w ujęciu z kilkoma przedmiotami. Przy jednym nagraniu nie wynika z tego ogólna ocena modeli.

**Przepustowość.** Oba modele przekraczają 30 FPS już przy N = 1 (39,9 i 42,6 kl./s), więc potok na pliku nadąża za nagraniem. MobileNetV3-Large ma ok. 4,7 razy mniej parametrów, a jest tylko o ok. 7 % szybszy, więc czas potoku zależy w dużej mierze od elementów wspólnych: dekodowania, preprocessingu, nakładki i zapisu. Przy N = 8 oba potoki zbliżają się do ok. 114 kl./s. Przy rzadszej inferencji etykieta może się spóźnić najwyżej o (N − 1) / FPS, czyli 33, 100 i 233 ms dla N = 2, 4 i 8; zmierzone 33 ms (ResNet-50, długopis, N = 8) mieści się w tej granicy. Czasy przebiegów rozrzucają się (np. 4,09 / 6,55 / 4,09 s dla N = 8), stąd mediana. Pomiar dotyczy pliku, nie przechwytywania na żywo.

**Ograniczenia.** Jedno krótkie nagranie, trzy przedmioty, jedno tło; granice odcinków oznaczone ręcznie; wyniki zależą od ścisłej klasy referencyjnej i od sprzętu (GPU Colaba).

## 5. Wnioski

1. Oba modele rozpoznały myszkę w 100 % klatek, ale klawiaturę w top-1 w 0 % (zawsze `space bar`) przy 100 % w top-3; wynika to z niejednoznaczności klas, więc przed nagraniem warto sprawdzić nazwy klas, a ocenę uzupełnić o top-3.
2. Długopis w zbliżeniu jest prawie niewykrywalny w top-1 (3,2 % i 0 %); możliwe przyczyny to przycięcie środkowe, skala i wygląd przedmiotu.
3. Etykieta dotyczy całej klatki: przy kilku przedmiotach model wskazuje dominujący; do lokalizacji potrzebna jest detekcja.
4. Potok nadąża za nagraniem już przy N = 1 (39,9 i 42,6 kl./s wobec 30 FPS); N = 8 zwiększa przepustowość do ok. 114 kl./s kosztem opóźnienia etykiety do 233 ms.
