# Uitgevoerde controles

## Afbakening

Gecontroleerd op 7 december 2026 in een Linux-omgeving met Python 3.12 en PyTorch 2.10.0+cpu / torchvision 0.25.0+cpu. Er is hier **geen echte pilottraining, Windows-/CUDA-training of GPU-tijdmeting** uitgevoerd. De code gebruikt de bestaande Windows-/CUDA-route en standaard `cuda:0`; de lokale gebruikerscontrole en vijf-epochpilot leveren de praktijkvalidatie op die omgeving.

## Resultaten

| Controle | Uitkomst |
|---|---|
| 9 regressietests voor data en selectie | Geslaagd |
| 10 regressietests voor checkpoints, integriteit en herstel | Geslaagd |
| 4 regressietests voor CLI, taakmetrics, feedback en pilot/hervatten | Geslaagd |
| Echte ResNet-18 MX3-technische controle op CPU, synthetische batch 2 | Geslaagd; één optimizerupdate en alle vier evaluatieroutes |
| FP32-kalibratie/evaluatie behoudt oorspronkelijke model- en BN-toestand | Geslaagd in de echte-modelcontrole |
| Alle 10 splits gecontroleerd tegen volledige lokale Tiny ImageNet-index | 10.000 train en 1.000 kalibratiebeelden per taak; val groeit van 1.000 naar 10.000; geen trainingoverlap tussen taken |
| Notebookcode | Alle codecellen compileren; geen opgeslagen resultaten |
| Notebook met synthetische fixtures | Lege resultaten, pilot5, twee volledige taken, feedback-ZIP, ontbrekende checkpointtijden en onderbroken metingen correct afgehandeld |
| Notebook met echte artifactfuncties en synthetische waarden | CSV/ZIP-schema-integratie en tijdschaling geslaagd |
| Numerieke broncode tegenover vorige offline proef | 10 bestanden byte voor byte identiek; zie `provenance/UNCHANGED_CORE.json` |

De pilot/hervattest voert de echte runner uit met kleine synthetische vervangers voor de zware data- en netwerkberekening. Deze controle toont dat de runner na vijf epochs stopt, vanaf epoch zes met dezelfde toestand verdergaat en bestaande metingen behoudt; zij voorspelt geen modelaccuracy of GPU-snelheid. Een afzonderlijke CPU-toytraining controleert dat model, SGD-momentum en Python/NumPy/Torch-RNG na opslaan/hervatten dezelfde volgende updates geven als ononderbroken uitvoering.

De echte ResNet-18-controle gebruikt uitsluitend synthetische beelden, een beperkte CPU-batch en de ongewijzigde numerieke pipeline. Die controle is geen representatieve GPU-benchmark en de synthetische accuracies worden niet als onderzoeksresultaat geleverd.

## Extra integriteitsbevindingen

- Native volledige datasetindex-SHA-256: `248466c1bd2809254a66ff7c4c68a146e7d85b1d8b2191cc51fff5fa52dcd009`, gelijk aan de vorige proef.
- Klassevolgorde-SHA-256: `1e409a5f1b31a6ed24cdad9dcb88d6b5d692b3b88ad30527689cbe5c9bb305e7`.
- Kalibratieselectie voor taak 1: `69e6a26d67a683e1531770d9333f888ab09a571ad807e94273bd7086b8173c4a`.
- Het protocol weigert offline checkpoints, configuratie-/code-/runtimeafwijkingen, gewijzigde datasetindex of volgorde, ontbrekende eerdere meetrecords en tegenstrijdige voortgang.
- Beschadiging van het actieve checkpoint geeft een fout. Een onvolledig inactief checkpoint blijft bewaard en wordt als zodanig gemeld.
- Een onderbreking tussen archiefkopie en checksum kan bij gelijke bevestigde bytes worden hersteld; een tegenstrijdige checksum wordt geweigerd.
- Feedback sluit checkpoints, afbeeldingen, caches en verborgen bestanden uit.

## Zelf regressietests uitvoeren

Vanuit de pakketmap, in een omgeving met de genoemde PyTorch-afhankelijkheden:

```powershell
python -m unittest discover -s tests -v
```

Dit gebruikt synthetische testfixtures, voert geen echte datasettraining uit en wijzigt geen bestaande onderzoeksresultaten. Deze regressietests zijn aanvullend; de standaard `check` controleert ook de aanwezige dataset en de werkelijke geselecteerde GPU.
