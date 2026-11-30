# Twee afzonderlijke truncatietrainingen van honderd epochs

Deze proef behoudt de goedgekeurde vijf-epochopzet en voert die tot epoch
100 uit. **A en B worden afzonderlijk gestart.** Geen enkel trainingscommando
start automatisch de andere arm. Je kunt na de voltooide training A de pc
uitzetten en training B op een andere dag uitvoeren.

- **A:** E3M2-gewichten via E4M3 → E3M2, met shared scale ×16.
- **B:** E3M2-gewichten via E5M2 → E3M2, met shared scale ×2048.

Alle andere routes, teachers, lossgewichten en basisinstellingen blijven
gelijk. Elke nieuwe arm begint volledig vanaf nul. De eerdere vijf-epoch-
checkpoints worden niet als startpunt gebruikt.

## 1. Uitpakken en controleren

Pak de map uit de ZIP uit onder `software_checks`, zodat dit bestand bestaat:

`C:\Users\renzo\master-thesis-mx\software_checks\mx_weights_five_truncation_train100_v1\run_train.py`

Gebruik de bestaande `.venv-train`; het script installeert of upgradet niets.
Open PowerShell in je projectmap en voer de technische check uit:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"

& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_train100_v1\run_train.py" check
```

De check gebruikt synthetische invoer en controleert beide QAT-routes,
numerieke conversies, gradiënten, distillatie, updates, BatchNorm en exports.
Hij meet geen SVHN-accuracy en downloadt geen dataset.

De laatste terminalregel is altijd:

```text
GLOBAAL RESULTAAT: PASS
```

of `GLOBAAL RESULTAAT: FAIL`. Bij een onverwachte FAIL staat de oorzaak in
de uitvoer en de feedbackbundel; stuur die bundel terug voordat je traint.

## 2. Training A afzonderlijk uitvoeren

Na een geslaagde check:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_train100_v1\run_train.py" train --arm A
```

Dit traint uitsluitend A tot epoch 100, maakt de exports en schrijft een
eigen `feedback_bundle.zip`. Wacht op de eindstatus en het teruggekeerde
PowerShell-prompt voordat je de pc uitzet. De volledige resultaatmap blijft
op schijf staan; bewaar die map.

## 3. Training B later uitvoeren

Na een herstart kun je op dezelfde manier de projectmap openen en B starten:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"

& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_train100_v1\run_train.py" train --arm B
```

B begint met dezelfde verse seed en beginvoorwaarden, zonder gewichten of
optimizerstaat van A over te nemen. B heeft een eigen resultaatmap en
feedbackbundel. De volgorde A/B is geen numerieke voorwaarde; de vergelijking
controleert beide beginvoorwaarden achteraf.

De vijf-epochmetingen geven een raming van ongeveer **3 uur 45 minuten per
arm**. Dit is geen gemeten honderd-epochduur en kan variëren. De dataset wordt
standaard gezocht onder `data\svhn`. Gebruik bij een andere locatie
`--data-root "VOLLEDIG_PAD_NAAR_SVHN"`. Alleen bij ontbrekende data kun je
`--download` toevoegen. Bestaande ruwe bestanden worden niet overschreven.

## 4. Beide resultaten vergelijken

Nadat beide armen volledig zijn geslaagd:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_train100_v1\run_train.py" compare
```

Dit start geen training en vereist geen GPU-berekening. Het kiest alleen
automatisch als er precies één geldige voltooide A-run en één geldige
voltooide B-run onder de standaard resultaatmap staan. Bij meerdere kandidaten
wordt niet de nieuwste of de best scorende run gekozen. Geef dan de mappen
expliciet op:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_train100_v1\run_train.py" compare --run-a "PAD_NAAR_DE_VOLLEDIGE_A_RUNMAP" --run-b "PAD_NAAR_DE_VOLLEDIGE_B_RUNMAP"
```

De vergelijking maakt een nieuwe map met de A/B-controles, tabellen,
notebook en één compacte gezamenlijke `feedback_bundle.zip`. Zij verandert
de oorspronkelijke armruns niet. De compacte bundel bevat onder meer de
meetgeschiedenis, voorspellingen, beeldvolgorden, epochcontroles, exports en
de laatste checkpoints. Alle eerdere checkpoints en de volledige
minibatchlogs blijven in de oorspronkelijke armruns en hun eigen bundels.
De opgenomen en weggelaten bestanden zijn expliciet vastgelegd in
`bundle_scope.json` en `comparison_sources.json`.

Stuur bij voorkeur de **feedbackbundel van `compare`** terug voor de volledige
beoordeling. Je kunt de afzonderlijke feedbackbundel van A al eerder
doorsturen. Bewaar steeds de volledige oorspronkelijke runmappen.

## Notebook

Iedere resultaatmap bevat `MX_five_truncation_train100_resultaten.ipynb`.
Gebruik de bestaande `.venv-train`-kernel. In de map van één arm toont de
notebook die arm tegenover de historische directe honderd-epochreferentie.
In de vergelijkingsmap toont hij A, B en direct samen, inclusief verschillen
in procentpunten en volledige curves per formaat.

Het vaste eindpunt is **epoch 100**, zonder keuze van het beste testepoch.
Ontbrekende of mislukte runs worden niet als volledig voorgesteld. De
historische directe vijf-epochpilot wordt niet gebruikt als honderd-epoch-
referentie. De bijgeleverde gemeten directe honderd-epochgegevens worden
ongewijzigd gekopieerd en met hun hashes gecontroleerd.

Open bij voorkeur de notebook vanuit de betreffende resultaatmap. Als
geen eenduidige map wordt gevonden, vul je `RUN_DIR` in de eerste codecel
expliciet in. Optionele figuurexport schrijft naar een nieuwe analysemap.

## Optioneel: één training pauzeren en hervatten

Ook binnen één arm wordt na ieder volledig epoch een checkpoint opgeslagen.
Je kunt vooraf een stopgrens kiezen, bijvoorbeeld:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_train100_v1\run_train.py" train --arm A --stop-after-epoch 50
```

Tijdens training vraagt één keer `Ctrl+C` een stop na het huidige volledige
epoch aan. Wacht op de bevestiging en het PowerShell-prompt. Een tweede keer
`Ctrl+C` breekt onmiddellijk af; dan is alleen het laatst volledig opgeslagen
checkpoint gegarandeerd beschikbaar.

Een geplande pauze krijgt status `STOPPED_AT_EPOCH_BOUNDARY`. De laatste
globale regel is dan **FAIL omdat de honderd-epochproef nog niet voltooid
is**. Dit is niet automatisch een fout in het opgeslagen checkpoint. De
uitvoer en het rapport geven het concrete hervatcommando.

Hervatten gebruikt dezelfde arm en hetzelfde pakket:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_train100_v1\run_train.py" train --arm A --resume "PAD_NAAR_A_RUN\checkpoints\epoch_00050.pt"
```

Er wordt een nieuwe resultaatmap gemaakt met het gecontroleerde eerdere
bewijs en de vervolgmetingen. De bronrun blijft ongewijzigd. Gebruik later
de voltooide hervatte run voor `compare`. Alleen eigen honderd-epoch-
checkpoints van dezelfde arm op epochs 1–99 worden geaccepteerd; oude
pilotcheckpoints, checkpoints van de andere arm en voltooide epoch-100-
checkpoints worden afgewezen. Een vaste seed en hervatte RNG-staat garanderen
geen bitidentieke CUDA-uitvoering.

## Vastgelegde onderzoeksopzet

Het volledige protocol staat in `PROTOCOL.md`. Kernpunten zijn CNN-8
`svhnq`, expand=2, gedeelde FP32-masters, vijf formaatgebonden BN-banken,
A32, MX-blokken van 32, seed 20261009, batch 128 en Adam zonder weight decay.
De lr is 0,001 in epochs 1–50, 0,0001 in 51–75, 0,00001 in 76–90 en
0,000001 in 91–100. Per arm zijn er 57.300 optimizerupdates.

Een technische PASS bevestigt de uitvoering en controles. Zij doet geen
uitspraak over accuracywinst, variatie over meerdere seeds of hardwarekosten.
