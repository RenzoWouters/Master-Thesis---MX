# ResNet-18 + Tiny ImageNet — MX3 ×64, pilot van vijf epochs

Dit pakket voert de afgesproken eerste proef uit: alle 200 klassen samen trainen,
vanaf een verse initialisatie, met E4M3, E2M3 en E2M1. Na elke epoch worden ook de
FP32-mastergewichten geëvalueerd. De notebook leest achteraf de opgeslagen resultaten.

## 1. Uitpakken en kort controleren

Pak de map uit de ZIP uit onder `software_checks`, zodat dit bestand bestaat:

`C:\Users\renzo\master-thesis-mx\software_checks\resnet18_tinyimagenet_mx3_pilot_v1\run_train.py`

Voer in PowerShell uit met dezelfde `.venv-train` als bij de vorige proeven:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_pilot_v1\run_train.py" check
```

Deze korte controle gebruikt het echte ResNet-18 met één synthetische minibatch
van 32 beelden. Ze controleert de drie trainingspasses, gradients, BatchNorm,
één SGD-update en de vier evaluatiemodi. Ze downloadt geen dataset en levert
geen onderzoeksaccuracy op. Bij een technische fout staat de foutmelding in
de eigen resultaatmap, samen met `feedback_bundle.zip`.

## 2. Vijf epochs trainen

Na `CHECK PASS`:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_pilot_v1\run_train.py" run --download
```

**CUDA-startcorrectie (30 november 2026):** deze pakketversie zet automatische
GPU-selectie en `--device cuda` om naar een expliciet apparaatnummer voordat
PyTorch het apparaat selecteert. De fout `Expected a torch.device with a
specified index or an integer, but got:cuda` is daarmee verholpen. Gebruik je
nog de oorspronkelijke pakketversie, voeg dan `--device cuda:0` toe aan zowel
het `check`-commando als het `run`-commando. De correctie verandert geen
trainingsinstellingen. De aanvullende controle staat in `VALIDATIE.md`.

`--download` haalt de officiële Tiny ImageNet-ZIP op als de data ontbreken.
Standaard wordt `data\tiny-imagenet-200` gebruikt. Bestaande data worden gecontroleerd
en behouden. Staat de dataset elders, voeg dan `--data-root "VOLLEDIG_PAD"` toe.
Er worden geen Pythonpakketten automatisch geïnstalleerd of geüpgraded.

De runner maakt een **nieuwe** resultaatmap onder:

`mx_runs\resnet18_tinyimagenet_mx3_pilot5\<tijdstip>_run\`

De eerste drie gewone trainingsbatches worden extra gerapporteerd: eindige
gradients, broncodehergebruik, tijd en GPU-geheugen. Deze controle voegt geen
extra trainingupdates toe. De werkelijke looptijd wordt tijdens de run zichtbaar.

| Instelling | Deze proef |
|---|---|
| Model | ResNet-18 uit de DER/Mammoth-opzet: 3×3-stem, stride 1, geen initiële maxpool |
| Data | 100.000 trainbeelden; 10.000 gelabelde validatiebeelden; 64×64 RGB |
| Training | Alle 200 klassen samen, vanaf nul, vijf volledige epochs |
| Optimizer | SGD, lr 0,03 constant, momentum 0, weight decay 0 |
| Batchgrootte | 32 beelden; geen `drop_last` |
| Gewichten | FP32-masters; MX-blokken van 32 gewichten |
| Precisies in training | E4M3 → E2M3 → E2M1 |
| Truncatie | Exponenttruncatie met schaal ×64; mantissatruncatie behoudt die schaal |
| Distillatie | Harde CE voor E4M3; vervolgens detached E4M3- en E2M3-teachers |
| Update | Drie losses optellen zonder deling door drie; één SGD-stap |
| Activaties | FP32; geen AMP of TF32 |
| Evaluatie | E4M3, E2M3, E2M1 en raw FP32 na elke epoch |

**FP32 is hier alleen een extra evaluatieroute.** Deze gebruikt de ruwe
mastergewichten en de E4M3-BatchNormbank, zonder afzonderlijke kalibratie. Ze
slaat zowel de eerdere gewichtsvoorbewerking `G(W)` als MX-kwantisatie over.
Daarom is dit geen afzonderlijk getrainde FP32-referentie en is het verschil
met MX geen geïsoleerde meting van de kwantisatiefout.

## 3. Notebook achteraf uitvoeren

Open **`ResNet18_TinyImageNet_MX3_pilot5_analyse.ipynb` in de nieuwe resultaatmap**
in VS Code/Jupyter, kies de Pythonkernel en voer **Run All** uit. De runner
kopieert de lege notebook automatisch naar die map; de logbestanden worden
daar automatisch gevonden. De oorspronkelijke runmap is ook in de gekopieerde
notebook ingevuld, zodat een andere VS Code-werkdirectory geen verkeerde run
selecteert. Ook na uitpakken van een feedbackbundel werkt de lokale detectie.

De notebook toont:

- train- en validatieaccuracy per epoch, met afzonderlijke panelen per precisie;
- alle vier accuracies op hetzelfde laatste complete checkpoint, met verschillen in procentpunten;
- het beste E4M3-epoch binnen deze pilot;
- de drie trainingslosses, tijd en GPU-geheugen;
- controles op ontbrekende metingen, voorbeelddekking en ongeldige waarden.

De notebook vereist alleen NumPy, pandas, matplotlib en een notebookkernel;
geen dataset, PyTorch of GPU. Afgeleide tabellen en figuren komen in `analysis/`.
De ruwe CSV-bestanden blijven intact. Ontbreken notebookpakketten in de gekozen
omgeving, dan bevat `requirements_notebook.txt` de afzonderlijke lijst.

Bewaar de volledige runmap en deel na afloop **`feedback_bundle.zip`**. Deze
bevat code, instellingen, rapporten, tabellen en notebook; datasets en zware
checkpoints blijven lokaal. Om ook later uitgevoerde notebookoutput mee te nemen:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_pilot_v1\run_train.py" feedback --run-dir "VOLLEDIG_PAD_NAAR_RUNMAP"
```

## Stoppen en hervatten

Eenmaal `Ctrl+C` vraagt om de lopende epoch af te werken en op te slaan. Nogmaals
`Ctrl+C` onderbreekt direct; alleen volledige epochcheckpoints zijn hervatbaar.
Een bestand met naam `STOP_AFTER_EPOCH` in de actieve resultaatmap vraagt ook
om een stop na de huidige epoch. Een vooraf geplande korte stop kan met
`run --download --stop-after-epoch 1`.

Hervatten gebeurt in een **nieuwe** resultaatmap, tot uiterlijk epoch 5:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_pilot_v1\run_train.py" resume --checkpoint "VOLLEDIG_PAD_NAAR_RUNMAP\last_checkpoint.pt"
```

Het checkpoint en het bijbehorende `.pt.sha256` moeten aanwezig zijn. De
trainingscode, configuratie en dataset-index moeten overeenkomen. Ook het
worker-aantal en het device-type (CPU/CUDA) moeten gelijk blijven. Het laatste
en het beste E4M3-checkpoint worden bewaard, naast de afzonderlijke complete
epochcheckpoints. De lagere precisies krijgen geen apart geselecteerd beste model.
Hervatten bewaart RNG- en optimizerstaat; CUDA met `cudnn.benchmark=True` geeft
geen garantie op bitidentieke herhaling over apparaten of softwareversies.

## Bronnen en interpretatie

De SGD-instellingen, preprocessing en modelopbouw volgen de oorspronkelijke
JOINT-code bij Buzzega et al., *Dark Experience for General Continual Learning:
a Strong, Simple Baseline* (NeurIPS 2020). Hun JOINT-training duurt 100 epochs;
deze pilot stopt na vijf. Onze bestaande MX-truncatie en distillatie vervangen
de FP32-trainingsroute uit die referentie. Dit is dus geen volledige reproductie.

`PROTOCOL.md` bevat de bronverwijzingen en exacte keuzes.
`CODEWIJZIGINGEN.md` documenteert het hergebruik van de vorige proef.
`VALIDATIE.md` beschrijft wat vóór levering daadwerkelijk is gecontroleerd.

Deze pilot bevat nog geen continual learning of replay. Vijf epochs zijn bedoeld
om de grotere opzet technisch te beoordelen; ze bewijzen geen eindconvergentie.
De MX-formaten worden numeriek nagebootst met FP32-convoluties. De gemeten
softwarelooptijd is geen meting van native MX-energie of hardwareversnelling.
