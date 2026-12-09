# KI für Produktionsprozesse: Notebooks zu Tag 1

Notebook-Reihe zur ECPE-Schulung "KI für Produktionsprozesse von Komponenten elektrischer Antriebssysteme".
Datensatz: 754 Prüfbilder von Schweißnähten mit der Annotation OK oder NOK.

## Notebooks

| Nr. | Notebook | Inhalt | Öffnen |
|---|---|---|---|
| 00 | [`00_Datensatz_Schweissnaehte.ipynb`](00_Datensatz_Schweissnaehte.ipynb) | Steckbrief, Klassenverteilung, Mittelwertbilder, Grenzmuster, Aufteilung, Störungen | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/00_Datensatz_Schweissnaehte.ipynb) |
| 01 | [`01_Merkmale_und_klassisches_ML.ipynb`](01_Merkmale_und_klassisches_ML.ipynb) | Handmerkmale, HOG, Standardisierung, SVM, Entscheidungsbaum, Überanpassung, Konfusionsmatrix, Modellvergleich | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/01_Merkmale_und_klassisches_ML.ipynb) |
| 02 | [`02_CNN_eigene_Architektur.ipynb`](02_CNN_eigene_Architektur.ipynb) | Faltungsschicht, Pooling, rezeptives Feld, TinyNet, Feature Maps, Augmentierung | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/02_CNN_eigene_Architektur.ipynb) |
| 03 | [`03_ResNet_und_Transfer_Learning.ipynb`](03_ResNet_und_Transfer_Learning.ipynb) | Residualverbindung, ResNet-18, Prüfmodell, Grad-CAM, Abkürzungslernen | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/03_ResNet_und_Transfer_Learning.ipynb) |
| 04 | [`04_Validierung_und_Deployment.ipynb`](04_Validierung_und_Deployment.ipynb) | Schlupf, Pseudoausschuss, Recall, Precision, F1-Score, Schwellwert nach Kosten, Vertrauensbereich, ONNX, Drift | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/04_Validierung_und_Deployment.ipynb) |

## Take-Home Assignments

Grundlagen der Bildverarbeitung, Objektdetektion und Grundlagen neuronaler Netze zum Selbststudium nach der Schulung.

| Nr. | Notebook | Inhalt | Öffnen |
|---|---|---|---|
| 1 | [`Take-Home_1_Was_ist_ein_Bild.ipynb`](Take-Home_1_Was_ist_ein_Bild.ipynb) | Pixel, Graustufen, RGB, Bit-Tiefe, Auflösung, Histogramm, Punktoperationen, Schwellwert | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/Take-Home_1_Was_ist_ein_Bild.ipynb) |
| 2 | [`Take-Home_2_Bildoperationen_Filter.ipynb`](Take-Home_2_Bildoperationen_Filter.ipynb) | Filterkern, Korrelation, Faltung, Kanten, Korrektur gestörter Bilder, Vorlagensuche, Morphologie | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/Take-Home_2_Bildoperationen_Filter.ipynb) |
| 3 | [`Take-Home_3_Objektdetektion.ipynb`](Take-Home_3_Objektdetektion.ipynb) | Objektdetektion, Sliding Window, IoU, Non-Maximum Suppression | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/Take-Home_3_Objektdetektion.ipynb) |
| 4 | [`Take-Home_4_Neuronale_Netze_Grundlagen.ipynb`](Take-Home_4_Neuronale_Netze_Grundlagen.ipynb) | Neuron, Perzeptron, Gradientenabstieg, Backpropagation, Tensoren, MLP | [Colab](https://colab.research.google.com/github/tensoryze/ecpe-ki-schulung/blob/main/Take-Home_4_Neuronale_Netze_Grundlagen.ipynb) |

## Weg A: Google Colab, ohne Installation

1. In der Tabelle auf *Colab* klicken und mit einem Google-Konto anmelden.
2. *Laufzeit > Alle ausführen* wählen und den Hinweis auf die fremde Quelle mit *Trotzdem ausführen* bestätigen.

Bilder und Hilfsfunktionen werden automatisch heruntergeladen. Alle Notebooks wurden bereits ausgeführt, sodass die Ergebnisse auch ohne Start sichtbar sind.
Die Notebooks 02 bis 04 und die Take-Homes 3 und 4 fordern eine GPU an. Ohne GPU dauert die Berechnung länger.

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
| `helpers` | Hilfsfunktionen der Notebooks: Daten laden, Grafiken, Animationen |
| `images` | Abbildungen in den Textzellen |

## Daten

`schweissnaht.zip` enthält 768 Bilder (1.296 x 966 Pixel, Graustufen, WebP) und `labels.csv` mit relativem Bildpfad, Klasse und Menge:
505 Bilder Training, 116 Validierung, 133 Test, 14 ohne Annotation. Beschreibung: Notebook 00.

## Ergebnisse

| Verfahren | Trefferquote Test |
|---|---|
| Vorhersage "immer NOK" | 67 % |
| eine Schwelle auf ein Handmerkmal (Notebook 01) | 57 bis 77 % |
| Entscheidungsbaum mit 8 Handmerkmalen (Notebook 01) | 83 % |
| SVM mit 8 Handmerkmalen / mit HOG (Notebook 01) | 89 % / 98 % |
| MLP (Take-Home 4), TinyNet (Notebook 02) | 96 %, 95 bis 96 % |
| **Prüfmodell ResNet-18 (Notebook 03)** | **95 bis 98 %**, Validierung 98 %, AUC 0,99 |
| ResNet-18-Merkmale, Kreuzvalidierung über alle 754 Bilder (Notebook 04) | 97 %, AUC 0,99 |

Das Training auf der GPU ist nicht bitgenau wiederholbar, die Werte schwanken je Lauf um 1 bis 2 Prozentpunkte.
