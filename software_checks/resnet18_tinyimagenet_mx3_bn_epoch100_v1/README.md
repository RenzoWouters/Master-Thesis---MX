# ResNet-18 / Tiny ImageNet — BN-evaluatie van epoch 100

Deze proef voert dezelfde vergelijking uit als de eerdere BN-diagnose, nu op het oorspronkelijke **eindcheckpoint van epoch 100**. Ze meet E4M3, E2M3 en E2M1 met hun opgeslagen en opnieuw gekalibreerde BN-statistieken. Er zijn geen gewichtsupdates.

## 1. Uitpakken

Plaats de nieuwe pakketmap naast de vorige proeven, zodat dit bestand bestaat:

```text
C:\Users\renzo\master-thesis-mx\software_checks\resnet18_tinyimagenet_mx3_bn_epoch100_v1\run_diagnose.py
```

Gebruik de bestaande `.venv-train`. De proef installeert of downloadt niets en gebruikt standaard `cuda:0`, twee workers en vier CPU-threads.

## 2. Controle en uitvoering

Dit PowerShell-blok voert eerst de korte controle uit en start de volledige evaluatie alleen wanneer de controle slaagt:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"
$mxPython = ".\.venv-train\Scripts\python.exe"
$mxProef = ".\software_checks\resnet18_tinyimagenet_mx3_bn_epoch100_v1\run_diagnose.py"

& $mxPython $mxProef check
if ($LASTEXITCODE -eq 0) {
    & $mxPython $mxProef run
}
```

De korte controle zoekt en valideert het bestaande epoch-100-checkpoint, controleert de dataset- en kalibratie-index en test de drie MX-routes op een kleine selectie beelden. Verwachte status: `checked`.

De volledige proef doet daarna:

1. Drie evaluaties met de oorspronkelijke BN-banken. De gemeten accuracies moeten overeenkomen met **58,81% (E4M3), 56,19% (E2M3) en 55,59% (E2M1)**, met maximaal vijf correcte beelden verschil op 10.000 beelden. Een grotere afwijking stopt de proef vóór kalibratie.
2. Drie evaluaties op verse kopieën van hetzelfde checkpoint, met opnieuw gekalibreerde BN-statistieken. De gewichten en eigen affine BN-parameters blijven gelijk.

Iedere kalibratie gebruikt dezelfde 10.000 trainingsbeelden zonder augmentatie; iedere volledige evaluatie gebruikt alle 10.000 validatiebeelden. Verwachte eindstatus: `completed`.

## 3. Resultaten

Iedere uitvoering krijgt een nieuwe map onder:

```text
mx_runs\resnet18_tinyimagenet_mx3_bn_epoch100\<tijdstip>_check
mx_runs\resnet18_tinyimagenet_mx3_bn_epoch100\<tijdstip>_run
```

Open de notebook **`MX3_BN_epoch100_analyse.ipynb` uit de `_run`-map** en voer alle cellen uit. De notebook toont:

- de drie accuracies vóór en na BN-kalibratie, met de verschillen in procentpunten;
- aparte grafiekpanelen per precisie, met percentages bij de punten;
- de eerder gemeten **FP32-score van 59,64%**, uitsluitend als historische referentie op hetzelfde checkpoint;
- de controle op volledige evaluaties, oorspronkelijke accuracies en BN-isolatie.

Er worden zes nieuwe MX-metingen uitgevoerd. FP32 wordt niet opnieuw gemeten en staat daarom apart van `metrics.csv` in `historical_fp32_epoch100.json`.

Stuur **`feedback_bundle.zip` uit de `_run`-map** terug. De bundel bevat resultaten, controles, broncode en de notebook, zonder grote checkpoint- of datasetbestanden. Ook bij een fout of onderbreking worden beschikbare resultaten en het foutbericht bewaard.

## Andere locaties

De proef zoekt standaard in `mx_runs\resnet18_tinyimagenet_mx3_train100` naar het originele `checkpoints\epoch_00100.pt` met zijn `.pt.sha256`. Zij verifieert ook de SHA256 die in de oorspronkelijke feedback van de voltooide training is opgenomen. `last_checkpoint.pt` of een best-checkpoint wordt niet als vervanging gebruikt.

Als bronresultaten of data verplaatst zijn, voeg aan beide commando's de juiste paden toe:

```powershell
& $mxPython $mxProef check --source-root ".\mx_runs\resnet18_tinyimagenet_mx3_train100\20261207-161916_resume" --data-root ".\data\tiny-imagenet-200"
```

Gebruik daarna dezelfde argumenten bij `run`. Bij een onderbreking kan `run` opnieuw worden gestart; er komt een nieuwe resultaatmap. De eerdere training, checkpoints en evaluatieresultaten worden niet gewijzigd.

Zie `PROTOCOL.md`, `WIJZIGINGEN.md` en `VALIDATIE.md` voor de vastgelegde werkwijze en softwarecontroles.
