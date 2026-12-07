# Protocol: post-hoc FP32-diagnose

## Aanleiding en status

Verkennende diagnose, vooraf vastgelegd vóór uitvoering op het onderzoekscheckpoint.
Bron: feedback_bundle(20261201-161815).zip, run 20261130-185705_run.
De bestaande vijf-epochpilot eindigde op E4M3 40,28%, E2M3 37,37%, E2M1 36,66%
en ruwe FP32 0,50% validatieaccuracy. De FP32-route voorspelde per epoch één
klasse voor alle 10.000 validatiebeelden. Deze gegevens zijn waarnemingen uit
metrics.csv en prediction_counts.csv, geen nieuwe diagnoseresultaten.

De eerdere code gebruikt in de MX-lagen Q(G(W)), maar bij FP32 rechtstreeks W.
De FP32-route neemt de E4M3-BN-bank over. Daarom veranderen gewichtsbewerking
en aansluiting op de opgeslagen normalisatiestatistieken tegelijkertijd.
De huidige diagnose onderscheidt deze twee factoren via een 2×2-vergelijking.

## Bron en vaste modeltoestand

- Lees last_checkpoint.pt van de expliciet gekozen pilotrun, plus zijn SHA-256-sidecar.
- Laad uitsluitend met torch.load(weights_only=True, map_location='cpu').
- Vereis schema, epoch 5, de oorspronkelijke configuratie en alle twaalf
  codehashes van de uitgevoerde pilot. De gekopieerde mxpilot-bron blijft byte-identiek.
- Elke variant krijgt een vers model dat de ongewijzigde checkpointstate strikt laadt.
- Houd alle parameters bevroren, met torch.no_grad(), zonder optimizer.
- Batchgrootte 32, FP32-activaties, geen AMP of TF32. CuDNN benchmark blijft aan,
  overeenkomstig de pilot; bitidentieke GPU-uitvoering is niet gegarandeerd.
- De diagnostische output gaat naar een nieuwe map. Checkpointbytes en sidecar
  worden vóór en na gecontroleerd; het bronmodel wordt ook via een statedigest bewaakt.

## Interventies

E4M3_saved gebruikt de oorspronkelijke Q(G(W))-route en E4M3-BN. De vier
FP32-varianten kruisen W versus G(W) met opgeslagen versus gekalibreerde BN.
G(W) is exact de eerdere gewichtsvoorbewerking:

    G(W) = tanh(W) / max(abs(tanh(W))) * mean(abs(W)).detach()

De bestaande nulbeveiliging blijft behouden. G wordt alleen toegepast op de
negentien MX-convoluties en precies eenmaal; de stem en classifier blijven raw.
Er wordt geen factor 64 toegevoegd aan de FP32-route. Die factor hoort bij de
lagere afgeleide MX-formaatschalen, niet bij deze gewichtsvoorbewerking.

Beide referenties worden eerst vergeleken met hun opgeslagen epoch-5-accuracy.
De vooraf gekozen tolerantie is maximaal vijf correcte beelden verschil op
10.000, dus 0,05 procentpunt. Alle afwijkingen worden gerapporteerd; een grotere
afwijking stopt de diagnose vóór verdere interpretatie. De controle betreft
accuracy, niet bewezen gelijkheid van alle logits of voorspellingen per beeld.

## BN-kalibratie

Selectie: 50 trainingsbeelden zonder teruglegging per klasse, gevolgd door een
globale shuffle, met Python Random-seed 20261009. De lijst van 10.000 geselecteerde
beelden en haar volgorde worden opgeslagen. Beide varianten krijgen dezelfde
beelden en batchvolgorde. Er is geen augmentatie en geen kalibratie op validatie.
Een expliciete wijziging van --calibration-per-class wordt geregistreerd en
maakt er een afzonderlijke diagnose van; er is geen automatische subsettuning.

Per variant: begin weer met het oorspronkelijke checkpoint, reset uitsluitend
de twintig actieve interne E4M3-BN-banken met reset_running_stats(), en zet alleen
die interne nn.BatchNorm2d-modules tijdelijk in trainmodus. Hun wrappers en de
rest van het model blijven in evalmodus. De gamma- en beta-parameters blijven
die uit de MX-training en worden niet aangepast.

Per batch met n beelden na s eerdere beelden wordt BN-momentum n/(s+n).
Daardoor krijgt de laatste batch van zestien beelden het juiste samplegewicht.
Dit berekent gewogen gemiddelden van de batchgemiddelden en de onbevooroordeelde
binnen-batchvarianties. Het is geen exacte gepoolde globale variantie: variatie
tussen batchgemiddelden wordt niet als extra variantieterm opgenomen. Diepere
lagen zien tijdens kalibratie bovendien upstream batchnormalisatie. De beperkte
kalibratieset en deze schattingswijze zijn onderdeel van de diagnose.

Na kalibratie gaat alles terug naar evalmodus. Alleen de zestig buffers
running_mean, running_var en num_batches_tracked van de twintig E4M3-banken
mogen veranderd zijn. Andere BN-banken en alle parameters moeten bytegelijk
blijven. Tijdens validatie mag geen enkele modeltensor veranderen.

## Meetwaarden en interpretatie

Alle vijf varianten worden op dezelfde volledige gelabelde validatieset gemeten.
De datasetindex, klassevolgorde en aantallen moeten overeenkomen met het checkpoint.
Accuracy, gewone cross-entropy, aantal voorspelde klassen, dominante klasse,
dominante fractie, gemiddelde maximale softmaxkans en maximale logitgrootte
worden opgeslagen. De klassehistogrammen controleren de dekking en collapse.

De twee eenvoudige effecten van G worden afzonderlijk bekeken bij opgeslagen
en gekalibreerde BN. De twee effecten van BN-kalibratie worden afzonderlijk
bekeken bij W en G(W). Verschillende effecten kunnen op een interactie wijzen;
ze rechtvaardigen geen exclusieve toeschrijving van de oorspronkelijke collapse
aan één factor zonder de overige resultaten te bekijken.

Een herstelde G(W)-route met passende BN is een nuttige ongekwantiseerde uitvoering
van dit MX-getrainde model. Geen van deze varianten is een zelfstandig met FP32-
loss getrainde referentie. Een tegenvallende kalibratie bewijst evenmin dat een
andere goed gedefinieerde kalibratie of aparte FP32-training niet zou werken.
Er worden geen native MX-snelheid, energie, eindconvergentie of forgetting gemeten.

## Bronnen

- Eigen code en data: de genoemde feedbackbundel, met name config.json,
  source/mxpilot/model.py, source/mxpilot/quantization.py en de meettabellen.
- PyTorch 2.10 BatchNorm2d-documentatie: running-statistieken, BN-momentum,
  affineparameters en het onderscheid tussen batch- en running-variantie:
  https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm2d.html
- PyTorch 2.10 torch.load-documentatie: map_location en weights_only:
  https://docs.pytorch.org/docs/2.10/generated/torch.load.html

De specifieke diagnoseopzet en de keuzes voor subset en toleranties zijn eigen
methodologische keuzes voor deze proef; ze zijn geen overgenomen paperresultaten.
