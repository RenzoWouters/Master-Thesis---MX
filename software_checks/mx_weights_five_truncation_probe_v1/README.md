# Vijf MX-formaten — numerieke en post-hoctruncatieproef

Deze proef onderzoekt vijf bitomzettingen en **dertien inferentievarianten**
op het bestaande directe vijf-formaatmodel van epoch 100. De drie volledige
8 → 6 → 4-bitketens worden alle drie afzonderlijk uitgevoerd en gerapporteerd.
Er wordt niet getraind. Activaties blijven A32, de MX-blokgrootte blijft 32
en iedere variant gebruikt de vastgezette BatchNorm-bank van zijn doelformaat.

De benodigde oorspronkelijke modelbestanden en bronmetingen zijn in de zip
opgenomen. Je hoeft geen oude resultaatmap of checkpointpad in te vullen.
De SVHN-testset blijft een lokaal databestand; zij is niet in de zip opgenomen.

## 1. Uitpakken

Pak de map uit onder `software_checks`, zodat dit bestand bestaat:

`C:\Users\renzo\master-thesis-mx\software_checks\mx_weights_five_truncation_probe_v1\run_probe.py`

Gebruik de bestaande `.venv-train` met Python 3.13, PyTorch 2.10.0 en
torchvision 0.25.0. De normale opdrachten gebruiken CUDA. Het script installeert
of upgradet geen afhankelijkheden en heeft geen automatische CPU-fallback.

## 2. Eerst de numerieke en technische check

Open PowerShell in `C:\Users\renzo\master-thesis-mx` en voer uit:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_probe_v1\run_probe.py" check
```

Deze opdracht controleert de bitconversies, schaalgrenzen, bronbestanden,
modelreconstructie en synthetische uitvoering. Zij downloadt of evalueert
geen SVHN-beelden. De numerieke diagnostiek op de werkelijke gewichten is
afzonderlijk herkenbaar; er wordt tijdens `check` geen SVHN-accuracy gemeten.

De **laatste terminalregel** is:

```text
GLOBAAL RESULTAAT: PASS
```

of `GLOBAAL RESULTAAT: FAIL`. Stuur bij FAIL de bijbehorende feedbackbundel
terug voordat je de post-hocevaluatie start.

## 3. De post-hocevaluatie

Na een geslaagde check:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\mx_weights_five_truncation_probe_v1\run_probe.py" evaluate
```

De proef verwacht standaard het bestaande bestand
`data\svhn\test_32x32.mat`. Staat de dataset elders, voeg dan toe:

```powershell
--data-root "VOLLEDIG_PAD_NAAR_SVHN"
```

Het databestand wordt gecontroleerd en gelezen. Er is geen automatische
download en bestaande ruwe data worden niet overschreven. Alle 26.032 officiële
testbeelden worden gebruikt, in dezelfde volgorde als de bronmeting.

De vijf directe controles worden vergeleken met de oorspronkelijke
epoch-100-metingen. De drie volledige ketens krijgen ieder hun eigen
forward-pass, voorspellingen en metricrij. Bij een afwijkende broncontrole,
een inconsistentie tussen de E4M3-ketens of een onvoltooide evaluatie blijft
de diagnostiek beschikbaar, maar krijgt de proef geen globale PASS.

## Omzettingen en varianten

| Omzetting | Verwijderde bits | Schaalfactor |
|---|---|---:|
| E4M3 → E2M3 | Twee laagste exponentbits | ×64 |
| E2M3 → E2M1 | Twee laagste mantissabits | ×1 |
| E5M2 → E3M2 | Twee laagste exponentbits | ×2048 |
| E4M3 → E3M2 | Laagste exponentbit en laagste mantissabit | ×16 |
| E3M2 → E2M1 | Laagste exponentbit en laagste mantissabit | ×4 |

De dertien varianten bestaan uit:

- Vijf directe controles: E4M3, E5M2, E2M3, E3M2 en E2M1.
- De vijf afzonderlijke omzettingen in de tabel. Iedere afzonderlijke
  omzetting begint bij de originele directe export van haar bronformaat.
- E4M3 → E2M3 → E2M1, E4M3 → E3M2 → E2M1 en
  E5M2 → E3M2 → E2M1. De tweede stap gebruikt hier werkelijk het resultaat
  van de eerste stap.

De twee E4M3-ketens behouden dezelfde bronbits en hebben allebei een totale
schaalfactor ×64. Hun gelijkheid wordt op codes, schalen, gewichten en
modeluitvoer gecontroleerd. Ze staan toch beide in de accuracyvergelijking.
Ze tellen niet als onafhankelijke herhalingen. De E5M2-keten heeft factor ×8192.

## Resultaten en notebook

Iedere opdracht maakt een nieuwe map onder:

`mx_runs\mx_weights_five_truncation_probe_v1\<tijdstip>_<opdracht>\`

Belangrijke bestanden:

- `report.json`: technische status, broncontrole, omgeving en tijdmetingen;
- `numeric_report.json`: numerieke controles;
- `numerical_mapping.csv`: alle 884 afzonderlijke codeomzettingen bij bronschaal 1;
- `source_validation.json` en `path_equivalence.json`: bron- en routecontroles;
- `weight_diagnostics.csv`: afwijkingen van de gedecodeerde gewichten per laag;
- `conversion_steps.csv`: schaalcorrecties en grensgevallen per stap;
- `storage.csv`: MX-payload en auxiliaire tensoropslag;
- `metrics.csv`: dertien volledige metingen na een voltooide evaluatie;
- `predictions.npz`: nieuwe voorspellingen voor onafhankelijke controle;
- `MX_five_truncation_probe_resultaten.ipynb`: resultatennotebook;
- `reference_data/`: oorspronkelijke bronmetingen en hun identiteit;
- `feedback_bundle.zip`: het bestand om terug te sturen.

Bij een afgebroken evaluatie worden beschikbare deelmetingen als zodanig
bewaard. Ze worden niet als een volledige SVHN-evaluatie gepresenteerd.

Open de notebook **uit de resultaatmap** met je `.venv-train`-kernel en voer
alle cellen uit. De notebook toont een tabel van alle varianten en afzonderlijke
accuracyfiguren voor de doelformaten E2M3, E3M2 en E2M1. De methoden staan op
de categorische as, met dezelfde ronde stippen en percentage bij ieder punt.
Beide E4M3-ketens hebben een eigen rij. Een verschil in procentpunten gebruikt
steeds de directe referentie van hetzelfde doelformaat.

De lege notebooktemplate in de pakketmap bevat geen nieuwe meetresultaten.
Een technische `check` levert evenmin accuracyfiguren. Optionele figuurexport
schrijft naar een nieuwe analysemap, zonder meetbestanden te vervangen.

Stuur na afloop de feedbackbundel van **`evaluate`** terug. Bewaar de volledige
resultaatmap op je laptop.

## Wat deze proef wel en niet vaststelt

De proef meet de gevoeligheid van het bestaande direct getrainde model voor
de voorgestelde truncaties. De schaalcorrecties zijn vooraf bepaald uit het
projectschaalbeleid en worden niet op de testaccuracy afgestemd.

De resultaten voorspellen niet rechtstreeks de uitkomst van een latere
truncatiebewuste training. De modelgewichten en doel-BatchNorm zijn immers
geleerd voor directe kwantisatie. De bestaande E4M3-afleiding blijft voorlopig
de primaire E2M1-route; de E5M2-afleiding is een verkennend alternatief.

Opslagcijfers betreffen de representatie en tensors; ze zijn geen gemeten
hardware-oppervlakte, energie of native MX-versnelling. E4M3 en E5M2 blijven
twee afzonderlijke 8-bitbronrepresentaties. Zie `PROTOCOL.md` voor de exacte
numerieke afspraken en bronverwijzingen.
