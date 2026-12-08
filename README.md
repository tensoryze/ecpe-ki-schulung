# KI für Produktionsprozesse: Notebooks zu Tag 1

Notebook-Reihe zur ECPE-Schulung "KI für Produktionsprozesse von Komponenten elektrischer Antriebssysteme".
Datensatz: 754 Prüfbilder von Schweißnähten mit dem Urteil OK oder NOK.

## Notebooks

| Nr. | Notebook | Inhalt | Öffnen |
|---|---|---|---|
| 00 | [`00_Datensatz_Schweissnaehte.ipynb`](00_Datensatz_Schweissnaehte.ipynb) | Steckbrief, Klassenverteilung, Mittelwertbilder, Grenzmuster, Aufteilung, Datensatz austauschen | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/00_Datensatz_Schweissnaehte.ipynb) |
| 01 | [`01_Was_ist_ein_Bild.ipynb`](01_Was_ist_ein_Bild.ipynb) | Pixel, Graustufen, RGB, Bit-Tiefe, Auflösung, Histogramm, Punktoperationen, Schwellwert | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/01_Was_ist_ein_Bild.ipynb) |
| 02 | [`02_Bildoperationen_Filter.ipynb`](02_Bildoperationen_Filter.ipynb) | Filterkern, Korrelation, Faltung, Kanten, gestörte Bilder retten, Vorlagensuche, Morphologie | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/02_Bildoperationen_Filter.ipynb) |
| 03 | [`03_Merkmale_und_klassisches_ML.ipynb`](03_Merkmale_und_klassisches_ML.ipynb) | Handmerkmale, HOG, k-NN, logistische Regression, SVM, Konfusionsmatrix, PCA, t-SNE, Überanpassung | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/03_Merkmale_und_klassisches_ML.ipynb) |
| 04 | [`04_Neuronale_Netze_Grundlagen.ipynb`](04_Neuronale_Netze_Grundlagen.ipynb) | Neuron, Perzeptron, Gradientenabstieg, Backpropagation, Tensoren, Autograd, MLP | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/04_Neuronale_Netze_Grundlagen.ipynb) |
| 05 | [`05_CNN_eigene_Architektur.ipynb`](05_CNN_eigene_Architektur.ipynb) | Faltungsschicht, Pooling, rezeptives Feld, TinyNet, Merkmalskarten, Augmentierung | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/05_CNN_eigene_Architektur.ipynb) |
| 06 | [`06_ResNet_und_Transfer_Learning.ipynb`](06_ResNet_und_Transfer_Learning.ipynb) | Residualverbindung, ResNet-18, **das Prüfmodell**, Grad-CAM, Abdecktest, Abkürzungslernen | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/06_ResNet_und_Transfer_Learning.ipynb) |
| 07 | [`07_Validierung_Detektion_Deployment.ipynb`](07_Validierung_Detektion_Deployment.ipynb) | Schlupf, Pseudoausschuss, Recall, Precision, Schwellwert nach Kosten, Detektion mit NMS, ONNX, Drift | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/07_Validierung_Detektion_Deployment.ipynb) |

## Weg A: Google Colab, ohne Installation

1. In der Tabelle auf *Colab* klicken und mit einem Google-Konto anmelden.
2. *Laufzeit > Alle ausführen*; den Hinweis auf die fremde Quelle mit *Trotzdem ausführen* bestätigen.

Bilder und Hilfsfunktionen holt das Notebook selbst. Die Notebooks 00 bis 03 sind bereits ausgeführt, alle Ergebnisse sind ohne Start sichtbar.
Die Notebooks 04 bis 07 fordern eine GPU an; ohne GPU rechnen sie länger.

## Weg B: eigener Rechner

Voraussetzung: Python 3.12 (getestet).

```
git clone https://github.com/tensoryze/ecpe-ki-schulung.git
cd ecpe-ki-schulung
pip install -r requirements.txt
jupyter lab
```

## Ordner

| Ordner | Inhalt |
|---|---|
| `helpers` | Hilfsfunktionen der Notebooks 00 bis 03: Daten laden, Grafiken, Animationen |
| `images` | Abbildungen in den Textzellen |

## Daten

`schweissnaht.zip` enthält 768 Bilder (1.296 x 966 Pixel, Graustufen, WebP) und `labels.csv` mit relativem Bildpfad, Klasse und Menge:
505 Bilder Training, 116 Validierung, 133 Test, 14 ohne Label. Beschreibung und Austausch gegen eigene Bilder: Notebook 00.

## Ergebnisse

| Verfahren | Trefferquote Test |
|---|---|
| Urteil "immer NOK" | 67 % |
| eine Schwelle auf ein Handmerkmal (Notebook 03) | 57 bis 77 % |
| SVM mit 8 Handmerkmalen / mit HOG (Notebook 03) | 89 % / 98 % |
| MLP (Notebook 04), TinyNet (Notebook 05) | 97 %, 94 bis 95 % |
| **Prüfmodell ResNet-18 (Notebook 06)** | **95 bis 98 %**, Validierung 99 %, AUC 0,99 |
| ResNet-18-Merkmale, Kreuzvalidierung über alle 754 Bilder (Notebook 07) | 98 %, AUC 0,99 |

Das Training auf der GPU ist nicht bitgenau wiederholbar, die Werte schwanken je Lauf um 1 bis 2 Prozentpunkte.

## Rechenzeit

Geprüft am 08.12.2026, jedes Notebook in einem eigenen Ordner, alle ohne Fehler: mit GPU (NVIDIA RTX A5000) und ohne GPU mit 4 CPU-Threads.
Colab ist langsamer; dort nicht gemessen.

| Notebook | mit GPU | ohne GPU |
|---|---|---|
| 00 | 0 min 22 s | 0 min 21 s |
| 01 | 0 min 27 s | 0 min 33 s |
| 02 | 0 min 31 s | 0 min 32 s |
| 03 | 0 min 38 s | 0 min 40 s |
| 04 | 0 min 34 s | 0 min 32 s |
| 05 | 0 min 43 s | 3 min 12 s |
| 06 | 1 min 31 s | 4 min 25 s |
| 07 | 1 min 19 s | 2 min 49 s |

Ohne GPU trainieren 05 bis 07 kürzer oder mit kleineren Bildern; das Prüfmodell erreicht dann 94 %.
