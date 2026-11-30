# Lokale verificatie van de truncatieproef

## Afbakening

De lokale controles gebruiken Python 3.12.14 en PyTorch 2.10.0+cpu.
De productieproef gebruikt de bestaande Windows/CUDA-omgeving van de gebruiker.
Er is hier geen nieuwe SVHN-accuracy gemeten en geen training uitgevoerd.
Synthetische evaluatiegegevens en testfiguren zijn niet als onderzoeksresultaat
in het pakket opgenomen. De oorspronkelijke epoch-100-bron is ongewijzigd.

## Numerieke omzettingen

`test_truncation_numeric.py` gebruikt een onafhankelijke implementatie met
bitstringselectie en exacte `Fraction`-waarden. Het rapport staat in
`numeric_validation_report.json`.

Alle 225.420 combinaties van eindige broncodes en geldige E8M0-schalen voor
de vijf afzonderlijke omzettingen zijn gecontroleerd. De test controleert
packed roundtrips, tekennul, padding, broninvariantie, schaalbegrenzing en
nulcanonicalisatie. Vijfentwintig ongeldige invoeren zijn terecht geweigerd.
De drie volledige ketens zijn eveneens tegen het onafhankelijke orakel
getoetst. De twee E4M3-ketens zijn voor alle 64.770 broncode/schaalparen exact
gelijk in eindcode, schaal en waarde.

Geldige MX-encoderingen kunnen bij extreme schalen een waarde buiten eindig
FP32 voorstellen. De tests onderscheiden dat van een conversiefout en
controleren de expliciete weigering door de bestaande FP32-decoder.

## Werkelijk bronmodel

`test_probe_models.py` reproduceert de modelcontrole op het echte
epoch-100-checkpoint; `model_validation_report.json` bevat het resultaat.
De dertien originele bronbestanden zijn gecontroleerd op hash en omvang.
Alle dertig oorspronkelijke MX-laagrepresentaties stemmen exact overeen met
directe kwantisatie uit het checkpoint. De vijf oorspronkelijke directe
testvoorspellingsreeksen zijn opnieuw geteld.

Alle dertien bevroren modellen zijn op synthetische invoer uitgevoerd. De
vijf directe modellen hebben dezelfde logits als het oorspronkelijke model;
het maximale gemeten verschil op CPU is 0. Beide afzonderlijk opgebouwde
E4M3-ketens hebben exact dezelfde codes, schalen, gewichten en synthetische
logits. De doel-BatchNorm-banken en alle modeltensors blijven onveranderd.
Bij de echte modelgewichten trad geen schaalbegrenzing op in de 66
laag/conversiestapcombinaties.

Ook de volledige evaluatiefunctie is met het echte broncheckpoint uitgevoerd
op twee synthetische batches met in totaal drie beelden. Alle dertien
varianten kregen zelfstandige forwards en een eigen metricrij; beide
E4M3-ketens hadden exact gelijke logits. De modelstaat bleef onveranderd.
Zie `integration_validation_report.json`. Dit is uitsluitend een test van
de samenhang tussen modelopbouw en evaluatielus, geen SVHN-meting.

## Evaluatielus en foutafhandeling

`test_probe_runner.py` en `runner_validation_report.json` behandelen acht
gerichte scenario's met vijf synthetische beelden: volledige dertienvoudige
evaluatie, afwijkende historische voorspellingen, niet-eindige logits,
ongelijke ketens, gewijzigde buffers, onvolledige dekking, verkeerde volgorde
en vier ongeldige CLI-aanroepen. Er wordt gecontroleerd dat onvolledige
metingen herkenbaar blijven en dat de terminal eindigt met globale FAIL
wanneer de technische proef niet slaagt.

## Notebook

`test_probe_notebook.py` en `notebook_validation_report.json` behandelen
veertien scenario's, waaronder volledige maar lage accuracies, check-only,
onvolledige evaluaties, ontbrekende routes/controles, gewijzigde brondata en
ongeldige metrics. De layout is visueel gecontroleerd. De template bevat
lege uitvoercellen; pas de gebruikersopdracht `evaluate` levert nieuwe
SVHN-resultaten op.

## Gebruik

Voer eerst `run_probe.py check` uit op de laptop. Na een geslaagde check
voert `run_probe.py evaluate` de volledige SVHN-testsplit uit met alle
dertien varianten. Een technische PASS bevat geen accuracydrempel: ook een
sterke accuracydaling is een geldig onderzoeksresultaat wanneer bron,
uitvoering, dekking en invarianten kloppen.
