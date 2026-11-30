# Lokale validatie — afzonderlijke honderd-epochtrainingen

## Reikwijdte

De lokale controles gebruiken Python 3.12, PyTorch 2.10.0+cpu en het echte
CNN-8, met synthetische invoer. Er is geen nieuwe SVHN-training uitgevoerd
en er is geen nieuwe onderzoeksaccuracy gemeten. De gebruikersproef blijft
de bestaande Python 3.13/CUDA-omgeving gebruiken. Windows en de GPU zijn
hier niet opnieuw getest.

De twee synthetische honderd-epochtrajecten gebruiken elk twee trainbeelden,
twee testbeelden en batchgrootte twee: honderd echte optimizerupdates per
arm. Dit controleert alle honderd epochovergangen en opslagmomenten. De
echte SVHN-run heeft 573 updates per epoch en 57.300 updates per arm.

## Uitkomsten en bewijs

| Controle | Uitkomst | Rapport |
|---|---|---|
| Trainingsfuncties en byte-identiek hergebruik van de adapter | PASS | `runner_static_review.json` |
| Beide afzonderlijke echte honderd-epochlussen op synthetische CPU-data | PASS | `runner_cpu_report.json` |
| Alle LR-grenzen 50/51, 75/76 en 90/91 | PASS | `runner_cpu_report.json` |
| Tien epoch-100-exports met juiste routegewichten | PASS | `runner_cpu_report.json` |
| Hervatten van A op epoch 49 tot 51 en B op epoch 99 tot 100 | PASS, exacte CPU-staat | `runner_cpu_report.json` |
| Verkeerde arm, pilotcheckpoint en voltooid checkpoint afgewezen | PASS | `runner_cpu_report.json` |
| Gesimuleerde opslagfout bij epoch 100 | Verwachte fout correct afgehandeld | `runner_cpu_report.json` |
| Selectie van afzonderlijke A/B-runs en foutgevallen | PASS | `comparison_unit_report.json` |
| Alle honderd epochs van beide echte synthetische trajecten offline gecontroleerd | PASS | `comparison_actual_fixture_report.json` |
| Compacte kopie en behoud van oorspronkelijke bronbytes | PASS | `comparison_actual_fixture_report.json` |
| Notebook met één arm, vergelijking, pauze, ontbrekende data en fouten | PASS | `notebook_validation_report.json` |
| Publieke CLI-check, foutafhandeling, feedbackarchieven en globale terminalfooter | PASS | `cli_integration_report.json` |

## Behoud van de onderzoeksopzet

Alle functies in `joint_support.py` zijn AST-identiek aan de geslaagde
truncatiepilot, behalve het argument en de tekst voor het totale aantal
epochs in de voortgangsmelding. De loss, teacherdoelen, updates, evaluatie
en gewichtsregistratie zijn ongewijzigd. Zeventien bronbestanden zijn
byte-identiek hergebruikt; hun herkomst staat in `REUSE_MANIFEST.json`.

De publieke `check` is integraal uitgevoerd op CPU. Deze controle omvat
225.420 code-/schaalcombinaties, de onafhankelijke numerieke referentie,
beide QAT-routes, identity-STE en de oorspronkelijke `G(W)`-afgeleide,
de handmatig gereconstrueerde gezamenlijke trainingsstap, BatchNorm en
compacte exportreconstructie. De laatste terminalregel was
`GLOBAAL RESULTAAT: PASS`.

## Afzonderlijke uitvoering en hervatten

`train` vereist expliciet A of B. Een ontbrekende arm en de waarde `both`
worden afgewezen voordat een trainingsmap wordt gemaakt. Er is geen
subproces of lus die automatisch de andere training start.

De twee synthetische honderd-epochruns zijn ieder in een verse interpreter
uitgevoerd. Hun oorspronkelijke modelstaat, initiële RNG-toestand en alle
honderd RNG-/beeldvolgordeparen komen overeen. De uiteindelijke getrainde
gewichten verschillen tussen A en B.

Hervatten over de eerste learningrategrens en over de laatste epochgrens
levert op CPU exact dezelfde modelstaat, Adamstaat, scheduler, RNG en metrics
als doorlopend trainen. Deze exactheid wordt niet gegarandeerd voor CUDA.
De hervatcontrole accepteert alleen checkpoints van dezelfde arm en dezelfde
honderd-epochproef. Oude pilotresultaten vormen geen startpunt.

Bij een gesimuleerde fout in de opslag van checkpoint 100 blijft het aantal
bevestigde epochs 99, terwijl de ruwe uitvoer van epoch 100 behouden blijft.
Een geplande pauze wordt als onvoltooid gerapporteerd, met een concreet
hervatcommando. De eerste Ctrl+C wordt in de epochlus afgehandeld; buiten
die lus of bij een tweede Ctrl+C kan direct worden onderbroken.

## Offline vergelijking en gegevensintegriteit

De comparator controleert de echte opgeslagen orderbestanden zonder NumPy
of torch te importeren. Op de synthetische honderd-epochruns zijn vierhonderd
orderbestanden, tweehonderd checkpointchecksums, alle epochbestanden, tweeduizend
metricregels en tien exports gecontroleerd. Alle achttien A/B-controles
slagen. De publieke selectie weigert synthetische ontwikkelfixtures.

De eerste integratietest vond een onjuiste verwachte bestandsnaam voor
`epoch_audit_*.json`. Alleen die verwachting is gecorrigeerd. De definitieve
volledige vergelijking en compacte kopie zijn opnieuw uitgevoerd en geslaagd.
Er is geen brondata aangepast.

De gegenereerde resultaatnotebook mag na analyse gewijzigde uitvoer bevatten
of ontbreken. Alleen dat afgeleide bestand is uitgezonderd van een strikte
hashvergelijking; oorspronkelijke en waargenomen hashes worden vastgelegd.
De comparator voert die notebook niet uit en gebruikt haar niet voor scores.
Gewijzigde metrics, rapporten, referenties, code of checkpoints blijven een fout.

De compacte vergelijking bewaart alle meetgeschiedenissen, testvoorspellingen,
beeldvolgorden, epochaudits, exports en de twee definitieve checkpoints. De
exacte weglatingen zijn gedocumenteerd. Volledige oorspronkelijke armrunmappen
blijven nodig voor een nieuwe vergelijking of hervatting; compacte kopieën
zijn daarvoor geen bron.

De offline comparator controleert checkpointbestanden via hashes en laadt
hun tensorinhoud niet met torch. De runner- en hervattests hebben de
daadwerkelijke checkpointinhoud wel geladen en vergeleken. Er wordt tijdens
`compare` geen nieuwe SVHN-inferentie uitgevoerd.

## Notebook en CLI-foutgevallen

Veertien notebookcontroles slagen, waaronder zelfstandige A/B-runs, de
volledige vergelijking, pauze op epoch 49, een lege afgebroken meettabel,
een fout na epoch 100, inconsistente accuracies, een verkeerde LR-grens en
een gewijzigde historische referentie. Eindpuntfiguren en honderd-epochcurves
zijn visueel gecontroleerd. De meegeleverde notebook bevat geen uitgevoerde
synthetische resultaten.

De publieke CLI is getest bij ontbrekende afhankelijkheden, een ontbrekende
arm, een ongeldige `both`-keuze, een ongeoorloofde CPU-training en een
vergelijking zonder beschikbare voltooide runs. De verwachte fouten leveren
de globale FAIL-regel. Runtimefouten behouden een leesbare notebook en
feedbackbundel. De feedbackarchieven zijn op CRC en alle bestandshashes
gecontroleerd.

Na deze geslaagde integrale CLI-controle zijn alleen deze validatiedocumentatie
en de definitieve pakketmanifesten toegevoegd. Er zijn geen wijzigingen aan
de uitvoerbare proefcode gemaakt. Een technische PASS bevestigt de werking
van de proef en zegt niets over de nog te meten SVHN-accuracy of hardwarekosten.
