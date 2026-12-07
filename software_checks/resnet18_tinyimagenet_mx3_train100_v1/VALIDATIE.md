# Softwarevalidatie vóór levering

Datum: 1 december 2026. Omgeving: Linux, Python 3.12.14,
PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu. Er is hier geen CUDA-training of
100-epochonderzoeksrun uitgevoerd. De onderstaande controles zijn software-QA.

## Uitgevoerd en geslaagd

| Controle | Resultaat |
|---|---|
| Complete unittestset | 85 tests, allemaal geslaagd; geen skips |
| Echte ResNet-18, synthetische CPU-batch 2 | `CHECK PASS`; één volledige MX3-SGD-update; vier evaluaties inclusief FP32-kalibratie |
| BN/gradientcontrole echte architectuur | 142 parametertensors gewijzigd door SGD; alle 60 MX-BN-banken eenmaal bijgewerkt; evaluatie verandert de trainingstoestand niet |
| FP32-kopie echte architectuur | 20 afzonderlijk gekalibreerde BN-banken; geen parameterupdates; model, gradients, mode en RNG behouden |
| Hervatten | Drie continue fixture-epochs exact gelijk aan twee plus één hervatte epoch voor model, optimizer, RNG, metrics, histogrammen en FP32-BN-staat |
| Bestandsbehoud | Eerdere runmap blijft byte-identiek tijdens hervatten; histories lopen van 1 tot N door |
| Automatische selectie | Hoogste volledige epoch; checksum, ambiguïteit, beschadiging, blokgrens en 100-epochlimiet getest |
| Onderbreking tijdens aliaskopie | Geïnjecteerde fout tussen .pt en .sha256; progress, metrics en hersteladvies blijven bij het gezonde immutable checkpoint. Een beschadigde optionele best-kopie blokkeert hervatten niet |
| Foutafhandeling evaluatie | Fabriek-, kalibratie- en validatiefouten herstellen RNG/modus; onbedoelde staatwijzigingen worden gemeld |
| Behoud MX-pad | Numerieke MX-metrics en voorspellingen exact gelijk aan de oude pilot-engine op een compacte fixture |
| Kalibratieselectie | Alle 10.000 indices, relatieve paden, labels en hun volgorde exact gelijk aan de geslaagde eerdere FP32-diagnose |
| Datasetstructuur | Officiële lokale JPEG-indeling met 100.000 train-/10.000 validatiebeelden en 200 klassen gecontroleerd |
| Notebook | Alle cellen uitgevoerd op 5-, 10- en 100-epochfixtures, hervatte historie, pad met spaties en incomplete onderbroken tail; figuren visueel nagekeken |
| Notebook databehoud | Ruwe input-CSV's byte-identiek; dubbele rijen en ontbrekende middenepochs geweigerd |
| Provenance | Model, dataloader, kwantisatie en codecs byte-identiek aan de pilot; trainingsfuncties en diagnosekern ongewijzigd |

De integratietest gebruikt een klein model en zes synthetische beelden. Alleen
de drie omvangconstanten voor het hervatvalidatiepad worden in die fixture
vervangen: zes trainbeelden, zes validatiebeelden en twee updates per epoch.
De echte train-, evaluatie-, kalibratie-, checkpoint- en hervatfuncties draaien;
de aparte continuation-tests controleren de productieaantallen van
100.000/10.000/3.125. Dit is geen verkleinde wetenschappelijke benchmark.

De CPU-check gebruikte batch 2 om de technische uitvoering hier klein te houden.
De meegeleverde standaardopdracht gebruikt **batch 32 op cuda:0** en moet eerst
op de laptop worden uitgevoerd. Geen CUDA-prestatie of geheugenlimiet is op
deze CPU-omgeving opnieuw vastgesteld. De CPU-hervattest bewijst geen absolute
bitidentiteit van CUDA-kernels met `cudnn.benchmark=True`.

## Reproduceerbare controles

Vanuit de pakketmap, in een omgeving met de genoemde dependencies:

```powershell
python -m unittest discover -s tests -v
```

Voor de gebruikscontrole op de laptop gelden de opdrachten in `README.md`.
Het pakket bevat uitsluitend broncode, documentatie en een notebook zonder
outputs. Synthetische QA-runs en de bestaande onderzoeksfeedback zijn niet
mee verpakt als nieuwe resultaten.

## Hashes en herkomst

`provenance/TRAIN100_SOURCE_MANIFEST.json` beschrijft de projectbronnen,
ongewijzigde modules en selectiecontrole. `PACKAGE_SHA256.json` geeft de hashes
van de geleverde bestanden. De runtime maakt eigen codehashes en gebruikt die
bij hervatten; wijzig de trainingscode niet halverwege deze proef.
