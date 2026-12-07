# FP32-diagnose op het bestaande ResNet-18-checkpoint

Deze nacontrole onderzoekt waarom de ruwe FP32-uitvoering na de MX3-pilot
0,50% accuracy behaalde. Ze leest het bestaande epoch-5-checkpoint en voert
vijf evaluaties uit. Er zijn geen optimizerstappen of gewichtsupdates.

## Uitpakken en uitvoeren

Pak de map uit deze ZIP uit onder `software_checks`. Dit is een afzonderlijk
pakket naast de eerdere pilot. Het volgende bestand moet bestaan:

`C:\Users\renzo\master-thesis-mx\software_checks\resnet18_tinyimagenet_fp32_diagnose_v1\run_diagnose.py`

Voer in PowerShell uit:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_fp32_diagnose_v1\run_diagnose.py" --run-dir ".\mx_runs\resnet18_tinyimagenet_mx3_pilot5\20261130-185705_run" --device cuda:0
```

De geselecteerde runmap moet `last_checkpoint.pt` en `last_checkpoint.pt.sha256`
bevatten. Die staan in de volledige lokale runmap, niet in de feedback-ZIP.
De bestaande dataset wordt gebruikt uit `data\tiny-imagenet-200`. Staat ze
elders, voeg dan `--data-root "VOLLEDIG_PAD"` toe. Er worden geen pakketten
geïnstalleerd en geen data gedownload. Bij problemen met dataloaderworkers
kan dezelfde diagnose afzonderlijk met `--workers 0` worden uitgevoerd;
de selectie, volgorde en batchgrootte blijven gelijk.

## Vergelijkingen

| Variant | Gewichten in de 19 MX-convoluties | BatchNorm |
|---|---|---|
| E4M3_saved | De oorspronkelijke E4M3-route | Opgeslagen E4M3-bank |
| FP32_raw_saved | Ruwe FP32-mastergewichten W | Opgeslagen E4M3-bank |
| FP32_G_saved | G(W) in FP32, zonder MX-kwantisatie | Opgeslagen E4M3-bank |
| FP32_raw_calibrated | Ruwe FP32-mastergewichten W | Opnieuw bepaalde statistieken |
| FP32_G_calibrated | G(W) in FP32, zonder MX-kwantisatie | Opnieuw bepaalde statistieken |

De stem en classifier gebruiken bij alle varianten hun oorspronkelijke ruwe
FP32-gewichten. Elke variant begint met een verse kopie van hetzelfde checkpoint.
Eerst worden E4M3 en de oude ruwe FP32-route gecontroleerd tegen de opgeslagen
accuracies. Meer dan vijf afwijkende correcte beelden op 10.000 (0,05 procentpunt)
stopt de diagnose; iedere kleinere afwijking wordt ook gemeld.

Kalibratie gebruikt exact dezelfde 10.000 trainingsbeelden voor beide betrokken
varianten: 50 per klasse, vast gekozen en geshuffeld, zonder augmentatie. Alleen
de running mean, running variance en batchtellers van de E4M3-BN-bank veranderen
in de tijdelijke modelkopie. Alle geleerde parameters, inclusief de BN-affine-
parameters, blijven vast. Validatie gebruikt alle 10.000 gelabelde validatiebeelden.

## Resultaten en notebook

De console toont de voortgang en eindigt bij succes met **DIAGNOSE VOLTOOID**.
Elke uitvoering krijgt een nieuwe map onder:

`mx_runs\resnet18_tinyimagenet_fp32_diagnose\<tijdstip>_diagnose\`

Open daarin **FP32_diagnose_analyse.ipynb**, kies je bestaande notebookkernel
en voer Run All uit. De notebook toont de vijf accuracies, de vier FP32-varianten
als 2×2-tabel, verschillen in procentpunten en het aandeel van de dominante klasse.
De dotplot toont voor elke variant één punt met het percentage ernaast.

De runner maakt direct **feedback_bundle.zip** in dezelfde resultaatmap.
Deel die ZIP na afloop. Zij bevat de tabellen, controles en lege analysetemplate,
maar geen zware checkpointbestanden. Later uitgevoerde notebookoutput hoeft
niet opnieuw mee voor beoordeling: alle meetgegevens staan al in de bundel.

Aanvullende tabellen zijn `weight_diagnostics.csv` (grootte van W versus G(W))
en `bn_first_batch_diagnostics.csv` (BN-input tegenover de gebruikte statistieken
voor de eerste validatiebatch). Die laatste tabel is een beperkte laagprobe,
geen momentmeting over de volledige validatieset.

De uitkomsten volgen pas na lokale uitvoering. Ook een goed werkende FP32-
variant is hiermee geen onafhankelijk getrainde FP32-baseline. Zie PROTOCOL.md
voor de precieze werkwijze en interpretatiegrenzen.
