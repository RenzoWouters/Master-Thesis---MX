# Class-incrementalproef vanaf nul — blokken van 25 epochs

## Korte beschrijving

Deze volledige proef begint **opnieuw vanaf epoch 0**, met nieuw geïnitialiseerde modelgewichten, optimizer en BatchNorm-banken. De eerdere vijf-epochpilot blijft als afzonderlijke proef bewaard. Er worden geen gewichten of meetrecords uit die pilot ingeladen.

We onderzoeken catastrophic forgetting bij ResNet-18 op Tiny ImageNet: tien opeenvolgende taken van twintig klassen, in de gecontroleerde Mammoth-volgorde, telkens honderd epochs. Het volledige traject telt 1.000 epochs. Iedere opdracht voert alleen het volgende blok uit.

| Onderdeel | Instelling |
|---|---|
| Eerste opdracht | Taak 1, epochs 1–25, vanuit een nieuw model |
| Volgende opdrachten | Tot de volgende grens van 25 epochs; vier blokken per taak |
| Training per taak | 10.000 beelden van uitsluitend de huidige twintig klassen |
| Optimizer | SGD lr 0,03; batch 32; momentum 0; weight decay 0; geen scheduler |
| MX-precisies | E4M3, E2M3, E2M1; schaalfactor 64 en dezelfde mantissaschaal |
| Distillatie | Bestaande recursieve distillatie tussen de drie precisies behouden |
| MX BatchNorm | Eigen tijdens training opgebouwde banken; geen kalibratie achteraf |
| FP32-evaluatie | G(W) met afzonderlijke BN-kalibratie op 50 trainingsbeelden per huidige klasse, 1.000 in totaal |
| Evaluatie | Alle vier precisies na iedere epoch; validatie op de reeds geleerde taken; alle 200 uitgangen actief |
| Forgettingmaatregel | Geen replay, EWC of oude-taakdistillatie |

De seed blijft 20261009. De numerieke trainings- en evaluatiemethode blijft dezelfde als in de eerdere proef; de nieuwe start, de blokorganisatie en de gescheiden resultatenopslag zijn expliciet vastgelegd.

## 1. Plaats het pakket

Pak de ZIP uit zodat dit bestand bestaat:

```text
C:\Users\renzo\master-thesis-mx\software_checks\resnet18_tinyimagenet_mx3_classil_fromzero25_v1\run_train.py
```

Gebruik de bestaande `.venv-train`, met de reeds geteste GPU-instellingen: `cuda:0`, workers 2 en vier CPU-threads. De standaarddatasetlocatie is `data\tiny-imagenet-200`. Bij een andere locatie geef je `--data-root "VOLLEDIG_PAD"` mee. Er wordt standaard niets gedownload.

De geslaagde eerdere pilot heeft de werking op jouw GPU al gecontroleerd. Een nieuwe technische `check` of herinstallatie is niet nodig. De numerieke regressiecontroles van dit pakket staan in `VALIDATIE.md`.

## 2. Start één keer vanaf nul

Voer deze opdracht **één keer** uit om de nieuwe trainingslijn te beginnen:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"
$clPython = ".\.venv-train\Scripts\python.exe"
$clProef = ".\software_checks\resnet18_tinyimagenet_mx3_classil_fromzero25_v1\run_train.py"

& $clPython $clProef start --device cuda:0
```

Deze opdracht maakt een nieuwe resultaatmap, begint met epoch 1 en stopt na epoch 25 van taak 1. De gewichten van de oude pilot worden niet geladen.

Op basis van de gemeten snelheid van die pilot duurt dit eerste blok **ongeveer 48 minuten**. Dit is een raming, geen al gemeten resultaat van deze nieuwe proef. Bij latere taken groeit de validatieset en duurt een blok langer. Opstarten, rapportage, feedbackbundeling en eventuele onderbrekingen komen daar nog bij. Bron voor de raming: `timing.csv` van de eerdere pilotrun `20261207-202728_training`.

## 3. Daarna telkens `next`

Gebruik na ieder voltooid blok deze opdracht voor het volgende blok:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_classil_fromzero25_v1\run_train.py" next --device cuda:0
```

| Voltooide voortgang | Volgende opdracht |
|---|---|
| Taak 1, epoch 25 | Taak 1, epochs 26–50 |
| Taak 1, epoch 50 | Taak 1, epochs 51–75 |
| Taak 1, epoch 75 | Taak 1, epochs 76–100 |
| Taak 1, epoch 100 | Taak 2, epochs 1–25 |
| Alle tien taken voltooid | Geen verdere training |

Na de eerste `start` gebruik je dus `next`. Opnieuw `start` uitvoeren maakt een afzonderlijke nieuwe trainingslijn.

De resultaten komen in een nieuwe map onder:

```text
mx_runs\resnet18_tinyimagenet_mx3_classil_fromzero25\
```

`next` selecteert automatisch de enige onvoltooide run van deze nieuwe proef. Bij meerdere trainingslijnen kies je expliciet met `--run-dir "VOLLEDIG_PAD_NAAR_RUNMAP"`. Oude pilot- en offline checkpoints worden door het nieuwe protocol geweigerd, ook als je expliciet een oude runmap aanwijst.

Alleen de voortgang bekijken, zonder training:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_classil_fromzero25_v1\run_train.py" status
```

Tijdens deze nieuwe trainingslijn blijven gewichten, optimizer en alle MX BN-banken behouden tussen blokken en bij taakovergangen. De herinitialisatie gebeurt uitsluitend bij `start`.

## 4. Onderbreken en bewaren

Na iedere volledige epoch worden het checkpoint en de meetresultaten opgeslagen. Na `BLOK KLAAR` kun je stoppen en de computer uitzetten.

Eén keer **Ctrl+C** vraagt stoppen na de lopende epoch. Nogmaals Ctrl+C stopt onmiddellijk; een onafgewerkte epoch moet dan opnieuw worden gedaan. Een latere `next` werkt verder tot de eerstvolgende grens van 25. Stop je bijvoorbeeld na epoch 17, dan hervat hij epochs 18–25. Een eventueel bestand `STOP_AFTER_EPOCH` in de runmap moet worden verwijderd voordat je verder wilt trainen.

Er zijn twee wisselende checkpointslots. Daarnaast blijven epoch 25 van taak 1 en alle taakeinden als afzonderlijke archiefcheckpoints bewaard. Ruwe epochmetingen blijven ongewijzigd; overzichten en voortgang worden bijgewerkt. De eerdere pilot en andere proeven behouden hun eigen resultaatmappen.

Verander de modelcode, configuratie, runtime of dataset niet tussen blokken; hervatten controleert deze gegevens. Door de bestaande CUDA-instellingen is hervatten niet gegarandeerd bit voor bit gelijk aan één ononderbroken GPU-sessie.

## 5. Notebook en feedback

De console toont de nieuwe resultaatmap. Daar vind je:

- `ResNet18_TinyImageNet_MX3_classil_fromzero25_analyse.ipynb`: accuracies per precisie, tijdmetingen, raming van de resterende duur en — zodra meer taken zijn voltooid — retentie en forgetting per taak.
- `feedback_bundle.zip`: resultaten, configuratie en controles, zonder datasetbeelden of modelgewichten.
- `metrics.csv`, `task_metrics.csv` en `timing.csv`: afgeleide meetoverzichten.
- `epochs/`: onveranderlijke meetrecords; `checkpoints/`: hervatbare trainingstoestand.
- `VOLGENDE_STAP.txt`: de juiste vervolgopdracht.

De notebook gebruikt uitsluitend de meetreeks van deze nieuwe run. De eerste vijf epochs van de eerdere pilot worden niet eraan toegevoegd. Vul zo nodig bovenaan `RUN_DIR` of `FEEDBACK_ZIP` in als de kernel in een andere werkmap start. Er is geen GPU nodig voor de analyse; gebruik alleen bij ontbrekende pakketten `requirements_notebook.txt`.

Stuur na het eerste blok de nieuwe feedbackbundel terug. Opnieuw bundelen, bijvoorbeeld na notebookuitvoering:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_classil_fromzero25_v1\run_train.py" feedback --run-dir "VOLLEDIG_PAD_NAAR_NIEUWE_RUNMAP"
```

Houd resultaatmappen, checkpoints en feedback buiten Git; `GITIGNORE_AANVULLING.txt` bevat daarvoor de regels. `PROTOCOL.md` beschrijft de referentiebronnen, meetdefinities en interpretatiebeperkingen.
