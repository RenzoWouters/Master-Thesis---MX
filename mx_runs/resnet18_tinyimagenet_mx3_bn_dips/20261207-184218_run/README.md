# ResNet-18 / Tiny ImageNet — diagnose van de MX-validatiedips

Deze proef vergelijkt de opgeslagen en opnieuw gekalibreerde BN-statistieken van **epochs 96, 97 en 98**. Ze gebruikt de bestaande training en dataset. Het programma voert geen training of gewichtsupdates uit.

## 1. Plaats het pakket

Pak de ZIP uit zodat dit bestand bestaat:

```text
C:\Users\renzo\master-thesis-mx\software_checks\resnet18_tinyimagenet_mx3_bn_dips_v1\run_diagnose.py
```

Gebruik de bestaande `.venv-train`; vervang de geïnstalleerde CUDA-versie van PyTorch niet. Het pakket installeert en downloadt niets tijdens de proef.

## 2. Korte controle

Voer in PowerShell uit:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_bn_dips_v1\run_diagnose.py" check
```

De controle zoekt de drie checkpoints in `mx_runs\resnet18_tinyimagenet_mx3_train100`, controleert hun herkomst en checksums en vergelijkt de dataset- en kalibratie-index met de oorspronkelijke training. Daarna test ze de drie MX-routes op een kleine selectie echte beelden, inclusief de kalibratie met een kleinere laatste batch.

Verwachte afronding: **`CONTROLE GESLAAGD`** en **`Status: checked`**. De korte controle levert geen nieuwe volledige accuracyresultaten op.

## 3. Volledige diagnose

Na een geslaagde controle:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_bn_dips_v1\run_diagnose.py" run
```

De diagnose doorloopt twee fasen:

1. De negen oorspronkelijke evaluaties: drie epochs × drie MX-precisies. Deze moeten aansluiten op de opgeslagen accuracies, met maximaal vijf correcte beelden verschil op 10.000 beelden (0,05 procentpunt). Een grotere afwijking stopt de diagnose vóór de BN-interventie.
2. Dezelfde negen combinaties op verse modelkopieën, nu met opnieuw gekalibreerde BN-statistieken. Iedere precisie behoudt haar eigen affine BN-parameters en de oorspronkelijke MX-berekening.

Kalibratie gebruikt telkens dezelfde **10.000 trainingsbeelden**, zonder augmentatie; validatie gebruikt telkens alle **10.000 validatiebeelden**. FP32 wordt in deze proef niet opnieuw geëvalueerd.

Het programma gebruikt standaard **`cuda:0`**, twee workers en vier CPU-threads, zoals de vorige proeven. Er is geen stille CPU-fallback.

## 4. Resultaten en notebook

Iedere uitvoering krijgt een nieuwe map:

```text
mx_runs\resnet18_tinyimagenet_mx3_bn_dips\<tijdstip>_check
mx_runs\resnet18_tinyimagenet_mx3_bn_dips\<tijdstip>_run
```

De volledige run bevat onder meer:

- `metrics.csv`: achttien volledige evaluaties;
- `anchor_checks.csv`: vergelijking van de negen oorspronkelijke evaluaties;
- `calibration_reports.json`: controles dat uitsluitend de actieve BN-statistieken veranderden;
- `prediction_counts.csv`: voorspellingen en correcte aantallen per klasse;
- `bn_first_batch_diagnostics.csv`: verkennende BN-metingen op de eerste validatiebatch;
- `run_report.json`, `environment.json` en een broncodekopie;
- **`MX3_BN_dips_analyse.ipynb`**: tabellen, grafieken per precisie en de verandering in dipdiepte;
- **`feedback_bundle.zip`**: de bundel om terug te sturen.

Open het notebook uit de **`_run`-map** in VS Code en voer alle cellen uit. De bestaande notebookomgeving met pandas, NumPy en matplotlib volstaat; Torch en de dataset zijn voor de analyse niet nodig. De grafieken en afgeleide tabellen verschijnen in `analysis/`.

Stuur de `feedback_bundle.zip` uit de volledige **`_run`-map** terug. Ook wanneer de proef stopt, worden het foutbericht en de reeds voltooide resultaten gebundeld. Een onderbroken diagnose kan met hetzelfde `run`-commando opnieuw beginnen in een nieuwe map.

## Afwijkende paden

Wanneer de bronrun of dataset is verplaatst, geef expliciet de juiste paden mee aan zowel `check` als `run`. Bijvoorbeeld:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_bn_dips_v1\run_diagnose.py" check --source-root ".\mx_runs\resnet18_tinyimagenet_mx3_train100\20261207-161916_resume" --data-root ".\data\tiny-imagenet-200"
```

De geselecteerde bestanden heten `checkpoints\epoch_00096.pt`, `epoch_00097.pt` en `epoch_00098.pt`, elk met een bijbehorende `.pt.sha256`. Gebruik de bestaande bronmappen; kopiëren of hernoemen is niet nodig. Identieke herstelkopieën worden herkend; conflicterende kopieën worden niet willekeurig gekozen.

De proef schrijft uitsluitend naar haar nieuwe diagnosemap. De oorspronkelijke checkpoints, checksumfiles, trainingsresultaten en dataset worden niet gewijzigd.

Zie `PROTOCOL.md` voor de vastgelegde werkwijze en beperkingen, en `VALIDATIE.md` voor de uitgevoerde softwarecontroles.
