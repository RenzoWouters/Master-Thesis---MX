# Uitgevoerde softwarevalidatie vóór levering

Datum: 30 november 2026. Deze controles zijn **geen uitvoering van de vijf-
epochproef** en bevatten geen Tiny ImageNet-onderzoeksaccuracies.

## Geslaagde controles

**Bij de oorspronkelijke levering slaagden 45 automatische tests**, uitgevoerd met:

```text
python -m unittest discover -s tests -v
```

De tests dekken onder meer:

- De drie codecbestanden zijn byte-identiek aan de eerdere eigen ×64-bundel.
- `G(W)`, broncodes, afgeleide codes, schalen, gedecodeerde FP32-bits en STE-
  gradients komen overeen met de daadwerkelijk herladen legacy-implementatie.
- Alle eindige E4M3-elementcodes, signed zero, padding, RNE-ties, subnormals en
  het overflowbeleid van schaalcode +6 zijn gecontroleerd.
- De volledige ResNet-18 doorloopt drie afzonderlijke backwardpasses met
  precies 19 E4M3-encoderingen; alle 142 parameter-tensors ontvangen eindige gradients.
- De raw-FP32-route komt overeen met de oorspronkelijke Mammoth-forward bij
  gelijke masters en E4M3-BN-toestand; training in FP32 en AMP worden geweigerd.
- De recursieve teachers, gesommeerde verliezen en precies één SGD-update
  zijn onafhankelijk tegen de verwachte berekening gecontroleerd.
- Evaluatie verandert geen parameters, BN-statistieken of aanwezige gradients.
- Checkpoints ondersteunen veilig tensorladen, checksumcontrole en herstel van
  Python-, NumPy- en Torch-RNG. Op een kleine fixture levert hervatting op een
  epochgrens dezelfde voortzetting als een ononderbroken run; oude runbytes blijven intact.
- Inconsistente configuratiemetadata en een ander worker-aantal bij hervatten
  worden geweigerd.
- Datasetlabels, splits, onvolledige data, reproduceerbare loaders en foutieve
  downloads/archieven zijn met tijdelijke fixtures getest.

Daarnaast is het echte `check`-commando op de volledige ResNet-18 uitgevoerd
met een **synthetische CPU-minibatch van twee beelden**. Dat gaf `CHECK PASS`,
met één SGD-update en vier evaluaties. Alle 142 parameter-tensors veranderden;
elke BN-bank werd tijdens de training eenmaal bijgewerkt en bleef tijdens
evaluatie onveranderd. De standaard laptopcheck gebruikt batchgrootte 32.

Vastgestelde modelgrootte: **11.290.632 trainbare parameters**, inclusief de
drie BN-banken. Daarvan zijn **11.157.504 gewichten** opgenomen in de 19 MX-
convoluties. Er zijn 20 BN-posities met elk drie banken.

## Officiële Tiny ImageNet-distributie

De officiële ZIP is werkelijk gedownload, veilig uitgepakt en geïndexeerd.

| Controle | Resultaat |
|---|---|
| Downloadgrootte | 248.100.043 bytes; gelijk aan HTTP Content-Length |
| ZIP-CRC | Geslaagd voor de uitgepakte bestanden |
| Klassen | 200 |
| Train | 100.000; precies 500 per klasse |
| Gelabelde validatie | 10.000; precies 50 per klasse |
| Beelddecodering | Eindige FP32 RGB-tensors van 3×64×64 |
| Train- en val-loader, workers=0 | Beide een correcte batch van 32 beelden |

Zelf berekende SHA-256 van de gedownloade ZIP:

```text
6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821
```

Indexdigest van de klassevolgorde, relatieve bestandsnamen en labels:

```text
248466c1bd2809254a66ff7c4c68a146e7d85b1d8b2191cc51fff5fa52dcd009
```

Dit is een eigen referentiemeting van de officiële download, geen verificatie
tegen een afzonderlijk gepubliceerde uitgeverschecksum. Er is geen model op
deze echte beelden getraind tijdens de datasetcontrole.

## Notebook en pakket

Het notebookformaat is gevalideerd met `nbformat`. Alle zeven codecellen zijn
in volgorde in één IPython-sessie uitgevoerd op expliciet synthetische logs
buiten het pakket. Tabellen en figuren werden gegenereerd; de accuracyfiguren
zijn visueel gecontroleerd. De geleverde notebook bevat geen uitgevoerde
output of voorbeeldaccuracies. De kopieerfunctie is ook gecontroleerd met een
absolute runmap die spaties bevat, inclusief de automatisch ingevulde runmap.

## Beperkingen van deze controleomgeving

Runtime: Python 3.12.14, PyTorch 2.10.0+cpu en torchvision 0.25.0+cpu op Linux.
CUDA en de Windowsomgeving van de gebruiker waren hier niet beschikbaar.

Deze omgeving weigert lokale IPC-sockets. Daardoor konden de echte-data-loader
met twee workers en een los gestart Jupyterkernelproces hier niet volledig
draaien. De datasetloader met nul workers en de opeenvolgende notebookcellen
in een bestaande IPython-sessie zijn wel geslaagd. De Windows-picklability van
de workerinitializer is afzonderlijk getest. Er wordt geen geslaagde CUDA-,
Windows- of Jupyterprocesstart geclaimd.

De lokale laptopcheck en de eerste echte trainingsbatches meten nog het GPU-
geheugen, de batch-32-uitvoering en de werkelijke trainingssnelheid. De volledige
vijf epochs, accuracies op echte data en vergelijking tussen precisies volgen
pas wanneer de gebruiker de proef uitvoert.

## Aanvullende controle van de CUDA-startcorrectie — 30 november 2026

Na de gemelde startfout zijn zeven gerichte regressietests toegevoegd en uitgevoerd:

```text
python -m unittest discover -s tests -p test_device_selection.py -v
```

Resultaat: **7 tests, OK**, met PyTorch 2.10.0+cpu. Gecontroleerd zijn automatische
en expliciete CUDA-selectie, het aanvullen van een ontbrekende GPU-index, behoud
van een expliciete index, CPU-selectie en duidelijke fouten bij onbeschikbare
CUDA of een niet-ondersteund apparaattype. De CUDA-API's zijn gemockt; dit is
geen controle van modeluitvoering op een echte GPU. De eerdere 45 tests zijn
voor deze beperkte startcorrectie niet opnieuw uitgevoerd.
