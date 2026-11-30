# Vijf MX-gewichtsformaten — twee truncatietrainingen van vijf epochs

Deze proef voert **twee afzonderlijke gezamenlijke trainingen vanaf nul** uit.
Beide gebruiken E4M3, E5M2, E2M3, E3M2 en E2M1. Alleen de route waarmee de
E3M2-gewichten worden gemaakt, verschilt:

- **A:** E4M3 → E3M2, met een vaste shared-scalefactor ×16.
- **B:** E5M2 → E3M2, met een vaste shared-scalefactor ×2048.

De bron van de gewichten en de distillatieteacher zijn twee verschillende
keuzes: **E3M2 krijgt in beide trainingen de losgekoppelde voorspellingen van
E5M2 als trainingsdoel**. De gezamenlijke loss, initialisatie en overige
instellingen blijven gelijk. Het volledige protocol staat in `PROTOCOL.md`.

## 1. Uitpakken

Pak de map uit de zip uit onder `software_checks`, zodat dit bestand bestaat:

`C:\Users\renzo\master-thesis-mx\software_checks\mx_weights_five_truncation_pilot5_v1\run_train.py`

Gebruik de bestaande `.venv-train` met Python 3.13, torch 2.10.0 en
torchvision 0.25.0. De gebruikersproef vereist CUDA. Het script installeert of
upgradet niets en schakelt niet stilzwijgend naar CPU over.

## 2. Eerst de technische check

Open PowerShell in je projectmap:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"

& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_pilot5_v1\run_train.py" check
```

De check controleert de gehele numerieke truncatie, de QAT-routes van beide
armen, de straight-through-gradiënt, formaatselectie, BatchNorm-banken,
distillatiedoelen, gezamenlijke gewichtsupdate en exportreconstructie.
Hiervoor wordt synthetische invoer gebruikt. Er wordt geen SVHN-accuracy
gemeten en geen dataset gedownload.

De **laatste terminalregel** is:

```text
GLOBAAL RESULTAAT: PASS
```

of:

```text
GLOBAAL RESULTAAT: FAIL
```

Bij FAIL staat de oorzaak in de voorgaande uitvoer en het rapport. Stuur dan
de nieuwe `feedback_bundle.zip` terug voordat je de training start.

## 3. Beide vijf-epochtrainingen uitvoeren

Na een geslaagde check:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_pilot5_v1\run_train.py" train
```

Dit ene commando voert eerst **A, vijf volledige epochs** uit, gevolgd door
**B, vijf volledige epochs**. Elke arm krijgt een afzonderlijk proces en
dezelfde verse initialisatie met seed 20261009. B begint opnieuw vanaf nul;
er wordt geen checkpoint van A, de directe referentie of epoch 100 ingeladen.
Er zijn 2.865 Adam-updates per arm, dus 5.730 voor de volledige vergelijking.

De dataset wordt standaard gezocht onder `data\svhn`. Als zij elders staat:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_pilot5_v1\run_train.py" train --data-root "VOLLEDIG_PAD_NAAR_SVHN"
```

Alleen als de dataset ontbreekt, kun je `--download` toevoegen. Bestaande
ruwe bestanden worden gecontroleerd en niet overschreven. De volledige
SVHN train-split en officiële testset worden gebruikt, zonder extra-split.

Dit pakket heeft geen hervat-CLI. Een nieuwe `train`-opdracht start een
nieuwe vergelijking vanaf nul en maakt een nieuwe resultaatmap. Checkpoints
van volledig opgeslagen epochs blijven beschikbaar voor controle. Een
afgebroken of gedeeltelijke vergelijking krijgt geen globale PASS.

## Welke gewichten worden gebruikt?

| Formaat | Training A | Training B | Vaste scalecorrectie t.o.v. bron |
|---|---|---|---|
| E4M3 | Direct uit actuele `G(W)` | Direct uit actuele `G(W)` | Direct bepaald |
| E5M2 | Direct uit actuele `G(W)` | Direct uit actuele `G(W)` | Direct bepaald |
| E2M3 | E4M3 → E2M3 | E4M3 → E2M3 | ×64 |
| E3M2 | E4M3 → E3M2 | E5M2 → E3M2 | A: ×16; B: ×2048 |
| E2M1 | E4M3 → E2M3 → E2M1 | E4M3 → E2M3 → E2M1 | ×64 totaal |

De lagere precisies worden tijdens iedere forward-pass werkelijk uit de
broncodes en bijbehorende E8M0-schaal gemaakt. Er zijn geen onafhankelijk
geleerde shared scales. De oorspronkelijke afgeleide van de
gewichtsvoorbewerking `G(W)` blijft behouden, met een identity-STE over de
volledige quantisatie- en truncatieroute. Activaties blijven A32 en de
MX-blokgrootte blijft 32.

E4M3 en E5M2 leren met echte labels. E2M3 leert van de losgekoppelde
E4M3-kansen en E3M2 van de losgekoppelde E5M2-kansen. E2M1 leert van het
gemiddelde van de E2M3- en E3M2-kansen, na softmax en losgekoppeld. Alle vijf
lossgewichten zijn 1; temperatuur is 1. Er gebeuren vijf forward/backward-
passes en één Adam-update per minibatch. E2M1 heeft één lossbijdrage.

De instellingen blijven CNN-8 (`svhnq`, expand=2), batch 128, Adam met
lr 0,001 en weight decay 0. De lr-mijlpalen 50/75/90 blijven vastgelegd;
binnen deze vijf epochs blijft de lr constant. Ieder formaat heeft zijn
eigen BatchNorm-bank. A en B krijgen dezelfde beginstaat, samplevolgorde
en RNG-toestanden op de gecontroleerde epochgrenzen. De oorspronkelijke
CUDA-backendinstellingen blijven behouden; dit garandeert geen
bitidentieke CUDA-berekeningen.

## Resultaten en vergelijking

Iedere opdracht maakt een nieuwe map onder:

`mx_runs\mx_weights_five_truncation_pilot5_v1\<tijdstip>_<opdracht>\`

Na de volledige training bevat deze onder andere:

- `report.json`: hoofdstatus, opdracht en uitvoeringsinformatie;
- `paired_report.json`: controles van de koppeling tussen A en B;
- `arms/A/` en `arms/B/`: eigen rapporten, epochmetingen, voorspellingen,
  checkpoints en compacte exports;
- `paired_metrics.csv`: alle beschikbare nieuwe meetrijen met armnaam;
- `pair_comparison.csv`: de epoch-5-vergelijking per formaat;
- `reference_direct5/`: ongewijzigde gegevens van de historische directe
  vijf-epochpilot, inclusief bronmanifest;
- `MX_five_truncation_pilot5_resultaten.ipynb`: de resultatennotebook;
- `feedback_bundle.zip`: één bundel voor de hele vergelijking.

Open bij voorkeur de notebook in de **bovenliggende resultaatmap**, kies
de bestaande `.venv-train`-kernel en voer alle cellen uit. Zij gebruikt
deze run of de geconfigureerde resultaatmap. Als geen eenduidige map kan
worden gevonden, vul je `RUN_DIR` expliciet in. Kies niet de submap van
één arm. Er wordt niet stilzwijgend tussen meerdere eerdere runs gekozen.

De notebook vergelijkt **epoch 5 met epoch 5**: A, B en de eerder gemeten
directe vijf-epochpilot. Zij toont accuracies en verschillen in procentpunten,
curves per formaat, harde test-cross-entropy en gemeten looptijden. De
accuracyfiguren hebben afzonderlijke panelen per formaat, dezelfde ronde
markers en percentageannotaties. De primaire vergelijking verschijnt alleen
wanneer beide nieuwe armen volledig opgeslagen en geslaagd zijn en de
koppelingscontroles slagen. Gedeeltelijke metingen blijven herkenbaar.
Een afzonderlijke tabel toont welke gecontroleerde kenmerken van de
historische directe run overeenkomen met A. Verschillen in die historische
context worden zichtbaar gemaakt en veranderen de A/B-controles niet.

Een technische PASS betekent geen accuracywinst. Deze pilot onderzoekt
correctheid, leerverloop en praktische looptijd met één seed. Een latere
honderd-epochproef of herhalingen over seeds zijn nog niet uitgevoerd.
Looptijden van deze FP32-emulatie zijn geen meting van native MX-hardware.

Stuur na afloop de **`feedback_bundle.zip` uit de bovenliggende resultaatmap**
terug. Bewaar daarnaast de volledige runmap op je laptop. De optionele
figuurexport in de notebook schrijft naar een nieuwe analysemap en behoudt
alle ruwe onderzoeksdata.
