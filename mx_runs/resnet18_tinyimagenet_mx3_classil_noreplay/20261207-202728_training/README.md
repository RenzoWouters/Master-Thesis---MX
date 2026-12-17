# ResNet-18 / Tiny ImageNet: Class-IL zonder replay

## Doel en eerste stap

Deze proef meet later hoeveel het bestaande MX3-model vergeet wanneer nieuwe klassen worden aangeleerd. Eerst loopt **alleen een pilot van vijf epochs op de eerste twintig klassen**. Daarmee controleren we werking, accuracies en rekentijd. Er is in deze pilot nog geen oudere taak en dus nog geen meetbare catastrophic forgetting.

| Onderdeel | Instelling |
|---|---|
| Model | ResNet-18 met kleine-image-stem; nieuw geïnitialiseerd, geen pretrained of offline checkpoint |
| Dataset | Bestaande officiële Tiny ImageNet JPEG-data, 64 × 64 |
| Volgorde | Gecontroleerde Mammoth-volgorde in `class_order/tinyimagenet_class_order.json` |
| Volledig traject | 10 taken × 20 klassen × 100 epochs; 1.000 epochs in totaal |
| Eerste opdracht | Taak 1, uitsluitend epochs 1–5; stopt daarna automatisch |
| Training per taak | 10.000 beelden, alleen uit de huidige twintig klassen |
| Training | Batch 32, SGD lr 0,03, momentum 0, weight decay 0, geen scheduler |
| Precisies | E4M3, E2M3, E2M1; bestaande MX3-training, schaal ×64 en distillatie behouden |
| FP32-evaluatie | G(W), zonder MX, met geïsoleerde eigen BN-kalibratie |
| Kalibratie | 50 trainingsbeelden per huidige klasse: 1.000 beelden; vaste selectie, geen augmentatie |
| MX-evaluatie | Eigen tijdens training opgebouwde BN-banken, geen extra kalibratie |
| Class-IL-score | Argmax over alle 200 uitgangen; validatiebeelden van alleen de geleerde taken |
| Forgettingmechanisme | Geen replay, EWC of oude-taakdistillatie |

De interprecisiedistillatie E4M3 → E2M3 → E2M1 blijft onderdeel van onze training. Dat is geen distillatie van een opgeslagen ouder model. Na een taak worden gewichten, optimizer en alle MX BN-banken behouden.

## 1. Plaats het pakket

Pak de ZIP uit zodat dit bestand bestaat:

```text
C:\Users\renzo\master-thesis-mx\software_checks\resnet18_tinyimagenet_mx3_classil_noreplay_v1\run_train.py
```

Gebruik de bestaande `.venv-train`; installeer geen andere PyTorch-versie als die omgeving al werkt. De standaarddatasetlocatie is dezelfde als in de vorige proef: `data\tiny-imagenet-200`. Bij een andere locatie geef je bij **check, pilot en resume** `--data-root "VOLLEDIG_PAD"` mee. Er wordt standaard niets gedownload.

## 2. Korte controle en uitsluitend de pilot

PowerShell, vanuit de projectmap:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"
$clPython = ".\.venv-train\Scripts\python.exe"
$clProef = ".\software_checks\resnet18_tinyimagenet_mx3_classil_noreplay_v1\run_train.py"

& $clPython $clProef check --device cuda:0
if ($LASTEXITCODE -eq 0) {
    & $clPython $clProef pilot --device cuda:0
}
```

`check` controleert de datasetindeling en doet één update plus vier evaluatieroutes op **synthetische beelden**. De controle gebruikt batch 32 om ook het geheugen op jouw GPU te controleren. Deze gewichten en accuracies worden niet gebruikt als onderzoeksresultaat. `pilot` maakt daarna een nieuw model aan en stopt na epoch 5. Er is geen automatische opdracht die vervolgens alle 1.000 epochs start.

`cuda:0` is de expliciete standaard zoals bij de eerdere proef; de console en het omgevingsrapport registreren de daadwerkelijk gebruikte GPU. Alleen voor een kleine lokale CPU-codecontrole: `check --device cpu --workers 0 --check-batch-size 2`.

## 3. Resultaten en feedback

De console toont de nieuwe resultaatmap onder:

```text
mx_runs\resnet18_tinyimagenet_mx3_classil_noreplay\DATUM_training\
```

De controle heeft een afzonderlijke map met suffix `_check`. Gebruik voor de pilotresultaten de map met suffix `_training`.

In de trainingmap staan:

- `feedback_bundle.zip`: stuur deze bundel terug na de vijf epochs.
- `ResNet18_TinyImageNet_MX3_classil_noreplay_analyse.ipynb`: uitvoerbare analyse zonder GPU of dataset. Vul zo nodig bovenaan de afgedrukte resultaatmap in bij `RUN_DIR`, of kies een feedback-ZIP bij `FEEDBACK_ZIP`.
- `metrics.csv`, `task_metrics.csv`, `timing.csv`: afgeleide overzichten voor accuracies en tijdmetingen.
- `epochs/`: onveranderlijke ruwe meetrecords met technische controles en isolatie-audits.
- `status.json`, `progress.json`, `VOLGENDE_STAP.txt`: voortgang en de juiste hervatopdracht.
- `checkpoints/`: hervatbare gewichten, optimizer- en RNG-toestand; niet opgenomen in feedback.

Voor de notebook zijn pandas, matplotlib, NumPy, ipykernel en Jinja2 nodig. Alleen als deze ontbreken: installeer `requirements_notebook.txt` in de gekozen notebookomgeving. De notebook kan een reeds gemaakte feedback-ZIP rechtstreeks lezen, zonder die uit te pakken.

De tijdschatting onderscheidt training, kalibratie en validatie. Validatie groeit van 1.000 naar 10.000 beelden; training en kalibratie blijven respectievelijk 10.000 en 1.000 beelden per epoch. De schatting uit vijf epochs is indicatief. Datasetcontrole bij hervatten, het schrijven van meetoverzichten, feedbackbundeling en pauzes vallen buiten de gemeten epochduur; GPU-kloksnelheid en warmte kunnen de werkelijke looptijd verder wijzigen. Deze PyTorch-emulatie meet geen hardware-energievoordeel van de MX-formaten.

## 4. Later verder trainen

Beoordeel eerst de vijf-epochfeedback. Daarna hervat je dezelfde run met:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_classil_noreplay_v1\run_train.py" resume --latest --device cuda:0
```

Dit voert standaard vijf **extra** epochs uit, dus na de pilot epochs 6–10 van taak 1. De opdracht stopt ook aan een taakgrens. Na epoch 100 van taak 1 begint de volgende hervatopdracht met epoch 1 van taak 2. Voor een langer blok kan later `--epochs-per-run 100` worden toegevoegd; dit gaat nooit over het einde van de huidige taak heen.

`--latest` werkt uitsluitend als er precies één onvoltooide trainingslijn is. Bij meerdere trainingslijnen gebruik je `resume --run-dir "VOLLEDIG_PAD_NAAR_TRAININGMAP"`; er wordt niet geraden. Gebruik na de pilot niet opnieuw `pilot`, want dat begint een onafhankelijke nieuwe training.

De map bevat de exacte opdracht in `VOLGENDE_STAP.txt`, inclusief eventueel afwijkende data-, worker- en device-instellingen. Software/configuratie, datasetindex en klassevolgorde worden bij hervatten gecontroleerd. Verander deze niet tussen blokken. Door CUDA-algoritmen uit de eerdere configuratie is hervatten niet gegarandeerd bit voor bit gelijk aan één ononderbroken GPU-sessie.

**Stoppen:** na `BLOK KLAAR` is alles opgeslagen en kan de computer worden uitgezet. Eén keer Ctrl+C vraagt stoppen na de lopende epoch. Nogmaals Ctrl+C onderbreekt onmiddellijk; een onafgewerkte epoch moet dan opnieuw worden gedaan. Een bestand `STOP_AFTER_EPOCH` in de runmap vraagt eveneens stoppen na de epoch; verwijder dat bestand vóór verder trainen.

Er wordt na iedere voltooide epoch een hervatcheckpoint geschreven. Twee wisselende checkpointslots begrenzen het opslaggebruik; daarnaast blijven epoch 5 en alle tien taakeinden als afzonderlijke archiefcheckpoints bewaard. Er wordt dus niet voor alle 1.000 epochs een volledige gewichtskopie bewaard. Ruwe meetrecords en eerdere experimenten blijven behouden. De feedbackbundel bevat geen gewichten of dataset.

## 5. Git en opnieuw bundelen

Neem de regels uit `GITIGNORE_AANVULLING.txt` over in de bestaande `.gitignore` om datasets, checkpoints, resultaatmappen en feedbackbundels buiten Git te houden. Dit verwijdert of herschrijft geen bestaande Git-historiek.

Feedback opnieuw maken, bijvoorbeeld na notebookuitvoering:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_classil_noreplay_v1\run_train.py" feedback --run-dir "VOLLEDIG_PAD_NAAR_TRAININGMAP"
```

## Bronnen en grenzen

Zie `PROTOCOL.md` voor de vastgelegde broninstellingen, de exacte definitie van forgetting, de klassevolgorde en de beperkingen van de vergelijking. `VALIDATIE.md` vermeldt welke controles hier zijn uitgevoerd. Dit pakket bevat **geen al gemeten pilot- of continual-learningresultaten**.
