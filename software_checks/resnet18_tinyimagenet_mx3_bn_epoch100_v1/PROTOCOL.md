# Protocol — MX-BN-evaluatie op epoch 100

## Doel en onderzoeksstatus

Deze vervolgproef vult de vooraf gekozen primaire eindvergelijking op **epoch 100** aan met een post-hoc evaluatie met opnieuw gekalibreerde MX-BN-statistieken. De keuze om kalibratie toe te voegen volgt uit de eerdere diagnose op epochs 96–98. De uitkomsten op epoch 100 zijn bij het opstellen van dit pakket nog onbekend.

De huidige vraag is hoeveel de drie MX-accuracies op het vaste eindcheckpoint veranderen door uitsluitend BN-statistieken te vervangen. Met één checkpoint wordt geen dipdiepte of spreiding over epochs berekend.

## Bron en vaste referenties

- Training-ID: `20261202-133918_run`.
- Trainingsexperiment: `resnet18_tinyimagenet_mx3_scale64_train100_v1`.
- Checkpoint: `checkpoints/epoch_00100.pt`.
- SHA256 uit de oorspronkelijke voltooide training: `f068df45b2507c916294c0f1b7a330f3929417352fbd7fd9cea72fa51cb59ace`.
- Oorspronkelijke feedback-ZIP: `feedback_bundle(20261207-164808).zip`, SHA256 `09d16bb79984a42cadba898e54459f0d52db226b32a90ebd924f6af683ec6310`.

Oorspronkelijke validatieaccuracies uit `reference/metrics.csv`: E4M3 **58,81%**, E2M3 **56,19%**, E2M1 **55,59%**. De historische FP32-score met G(W) en BN-kalibratie is **59,64%**. De FP32-context wordt niet aan de zes nieuw gemeten MX-rijen toegevoegd.

## Ongewijzigde berekening

De model-, quantisatie-, codec-, data- en BN-kalibratiecode zijn byte-identiek aan de eerdere diagnose. De veertien bestanden met deze berekeningen worden in de herkomstcontrole vergeleken; de vijftien historische trainingsbron-/configuratiehashes blijven daarnaast gecontroleerd.

ResNet-18 behoudt de oorspronkelijke small-image-stem, 200 uitgangen, drie precisiebanken per BN-laag en 19 MX-convoluties. De G(W)-voorbewerking, truncatieroute E4M3→E2M3→E2M1, exponentcorrectie ×64, shared scales, A32-activaties en FP32-uitzonderingen blijven gelijk. Iedere precisie behoudt haar eigen affine BN-parameters.

Iedere variant begint met een verse kopie van dezelfde checkpointstaat. Er zijn geen optimizerstappen, backward-passes of updates van gewichten of affine BN-parameters.

## Fase 1 — oorspronkelijke evaluatie

Alle drie de MX-precisies worden eerst geëvalueerd met hun opgeslagen BN-statistieken. Iedere evaluatie gebruikt 10.000 validatiebeelden, 50 doelbeelden per klasse, batchgrootte 32, geen augmentatie en geen shuffle.

De hoeveelheid correcte voorspellingen wordt vergeleken met de oorspronkelijke nauwkeurigheid. Nul verschil geeft status `exact`; één tot vijf beelden verschil geeft `within_tolerance` en wordt gemeld. Een grotere afwijking geeft `failed` en stopt de proef vóór de BN-interventie. De tolerantie van 0,05 procentpunt is een uitvoeringscontrole, geen significantietoets.

## Fase 2 — dezelfde gewichten met gekalibreerde BN

Voor iedere precisie wordt opnieuw een verse checkpointkopie gemaakt. Alle parameters worden bevroren. Alleen de actieve inner-BN-bank krijgt tijdelijk de modus voor minibatchstatistieken; oudermodules, quantizers en andere banken blijven in evaluatiemodus.

Kalibratie gebruikt exact de vorige selectie: 50 trainingsbeelden per klasse, in totaal 10.000 beelden, seed 20261009, zonder augmentatie. Selectiedigest: `0c4f02965062c224159c7c74f2e8ecaec49671ead3a20da2edd041539a03189c`. Dit zijn trainingsbeelden, gescheiden van validatie. De indexdigests identificeren klassevolgorde, paden en labels, niet alle afbeeldingsbytes.

De running statistics worden gereset. Bij een minibatch met n beelden en s eerder verwerkte beelden is de BN-momentum n/(s+n). De procedure neemt daarmee het naar beeldental gewogen gemiddelde van minibatchgemiddelden en onbevooroordeelde minibatchvarianties, inclusief de laatste batch van 16. Dit is dezelfde procedure als bij de eerdere diagnose; het is geen exact gepoolde variantie over de volledige kalibratieset.

Alleen `running_mean`, `running_var` en `num_batches_tracked` van de actieve precisiebank mogen veranderen: 60 buffers bij 20 BN-lagen. Andere modeltensors en de bronstate blijven identiek. Daarna wordt op de volledige validatieset geëvalueerd.

## Analyse en interpretatie

De primaire tabel bevat per MX-precisie de opgeslagen-BN-accuracy, gekalibreerde-BN-accuracy en het verschil in procentpunten. De drie gekalibreerde precisies worden onderling vergeleken op exact hetzelfde epoch-100-checkpoint.

De historische FP32-evaluatie staat als afzonderlijk gelabelde context naast de MX-metingen. Ze betreft dezelfde oorspronkelijke training en hetzelfde checkpoint; FP32 is niet afzonderlijk getraind en wordt hier niet opnieuw gemeten. Bij ontbrekende historische context kan de MX-vergelijking nog geldig zijn, maar ontbreekt de FP32-vergelijking.

Een volledige conclusie vereist zes geldige meetrijen, drie geslaagde oorspronkelijke evaluaties en drie geslaagde kalibratie-audits. Onvolledige of tegenstrijdige resultaten worden expliciet gemeld. Er worden geen statistische significantie, onafhankelijke herhalingen of energiewaarden uit deze proef afgeleid.

De oorspronkelijke eindresultaten blijven behouden als resultaten van het oorspronkelijke BN-beleid. De aanvullende metingen zijn een uitbreiding van de evaluatie; de oorspronkelijke training is niet herhaald of aangepast. De nieuwe resultaten zijn geen bewijs dat alle eerdere epochs dezelfde stabiliteit zouden hebben.

## Afbakening voor later continual learning

Dit blijft een offline evaluatie met alle 200 klassen beschikbaar. De huidige kalibratieset kan bij een toekomstige class-incremental proef niet automatisch bij elke stap worden gebruikt. Daarvoor moet later een beleid worden gekozen dat past bij de toegestane gegevens en het replay-/geheugenbudget.

## Bronnen

1. Eigen onderzoeksdata: `reference/metrics.csv`, `reference/source_run.json`, `reference/historical_fp32_epoch100.json`, `reference/dataset_manifest.json` en `reference/fp32_calibration_manifest.json`.
2. Gevalideerde eigen implementatie: ongewijzigde `bn_dip_core.py`, `diagnostic_core.py`, `mxpilot/` en de vorige proef `resnet18_tinyimagenet_mx3_bn_dips_v1`.
3. [PyTorch 2.10 — BatchNorm2d](https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm2d.html), beschrijving van running statistics, affine parameters en momentum; geraadpleegd bij de voorgaande implementatie op 7 december 2026.
4. [PyTorch 2.10 — torch.load](https://docs.pytorch.org/docs/2.10/generated/torch.load.html), laden met `weights_only=True` en CPU-mapping; geraadpleegd bij de voorgaande implementatie op 7 december 2026.
