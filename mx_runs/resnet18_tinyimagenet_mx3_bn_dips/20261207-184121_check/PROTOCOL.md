# Protocol — verkennende MX-BN-diagnose

Vastgelegd op 7 december 2026 vóór de uitvoering van deze diagnose. De keuze van epochs 96–98 is achteraf gemaakt op basis van de voltooide offline training; dit is een verkennende casus en geen vooraf gekozen onafhankelijke bevestigingstest.

## Onderzoeksvraag

Wordt de validatiedip op epoch 97 kleiner wanneer uitsluitend de opgeslagen BN-statistieken worden vervangen door opnieuw gekalibreerde statistieken, bij identieke gewichten, MX-precisie en validatiebeelden?

## Onderzoeksgegevens en herkomst

Bronrun: `training_id=20261202-133918_run`, experiment `resnet18_tinyimagenet_mx3_scale64_train100_v1`. De bron is de door de onderzoeker aangeleverde feedback van 7 december, met SHA256 `09d16bb79984a42cadba898e54459f0d52db226b32a90ebd924f6af683ec6310`.

De volgende oorspronkelijke accuracies staan in de meegeleverde, ongewijzigde `reference/metrics.csv`:

| Epoch | E4M3 | E2M3 | E2M1 |
|---|---:|---:|---:|
| 96 | 59,15% | 55,91% | 55,58% |
| 97 | 56,62% | 48,54% | 46,79% |
| 98 | 59,15% | 55,54% | 55,35% |

Dit zijn bestaande onderzoeksresultaten. De uitkomsten met opnieuw gekalibreerde MX-BN zijn bij het opstellen van het pakket nog onbekend.

## Gecontroleerde factoren

- ResNet-18 met de oorspronkelijke small-image-stem, 200 uitgangen en 20 precisiegebonden BN-lagen.
- E4M3, E2M3 en E2M1; dezelfde G(W)-voorbewerking, oorspronkelijke truncatieroute, exponentcorrectie ×64, shared scales en A32-activaties.
- Eerste convolutie en classifier behouden de oorspronkelijke FP32-route.
- De model-, quantisatie-, codec-, data- en oorspronkelijke evaluatiecode zijn byte-identiek gekopieerd. De vijftien historische bronhashes worden gecontroleerd; het oorspronkelijke trainingsscript is uitsluitend als provenance opgenomen.
- Elke combinatie van epoch, precisie en BN-beleid begint met een verse, strikt geladen kopie van dezelfde checkpointstaat. Er zijn geen optimizerstappen, backward-passes of updates van affine BN-parameters.
- Iedere MX-precisie houdt haar eigen gamma/beta-parameters; de E4M3-affine parameters worden niet naar de lagere precisies gekopieerd.

## Fase 1: oorspronkelijke evaluatie reproduceren

Alle negen combinaties van drie epochs en drie MX-precisies worden eerst geëvalueerd met hun opgeslagen BN-banken. Batchgrootte 32, geen augmentatie, geen shuffle, volledige validatieset van 10.000 beelden met 50 doelbeelden per klasse.

Per combinatie wordt het aantal correcte voorspellingen vergeleken met het oorspronkelijke resultaat. Een afwijking van nul heet `exact`; één tot vijf beelden verschil heet `within_tolerance` en wordt expliciet gemeld. Meer dan vijf beelden verschil heet `failed` en stopt de diagnose vóór kalibratie.

Deze vooraf vastgelegde tolerantie van 0,05 procentpunt laat kleine numerieke uitvoeringsverschillen toe. Ze is geen statistische significantietoets. Dezelfde niet-deterministische cuDNN-instellingen als tijdens de oorspronkelijke evaluatie worden gebruikt; AMP en TF32 staan uit.

## Fase 2: uitsluitend BN-statistieken vervangen

Voor elke combinatie wordt opnieuw een verse checkpointkopie gemaakt. Alle parameters worden bevroren. Alleen de actieve inner-BN-bank krijgt tijdelijk de modus waarin minibatchstatistieken worden berekend; oudermodules, quantizers en andere banken blijven in evaluatiemodus.

Kalibratie gebruikt dezelfde geordende, gebalanceerde selectie als de bestaande FP32-evaluatie: 50 trainingsbeelden per klasse, samen 10.000, seed 20261009, zonder augmentatie. De index/path/label-digest is `0c4f02965062c224159c7c74f2e8ecaec49671ead3a20da2edd041539a03189c`. De selectie is gescheiden van validatiebeelden. De digests identificeren klassevolgorde en bestandspaden/labels, niet de bytes van alle beeldbestanden.

De actieve running statistics worden gereset. Bij iedere batch met n beelden en s eerder verwerkte beelden is de BN-momentum n/(s+n). Dit geeft een naar aantal beelden gewogen gemiddelde van minibatchgemiddelden en onbevooroordeelde minibatchvarianties. De laatste batch van 16 krijgt daarmee half het gewicht van een batch van 32. Het is **geen exact gepoolde variantie over de volledige kalibratieset**. Deze methode is gelijk aan onze bestaande FP32-kalibratie.

Alleen `running_mean`, `running_var` en `num_batches_tracked` van de actieve precisiebank mogen veranderen: 60 buffers bij 20 BN-lagen. Andere modeltensors en de bronstate moeten bitidentiek blijven. Na kalibratie wordt weer in evaluatiemodus op de volledige validatieset gemeten. Bij fouten worden eventuele gedeeltelijke wijzigingen van de diagnosekopie teruggedraaid en wordt de fout bewaard.

## Analyse en beslisregel

Primair worden per precisie en epoch de oorspronkelijke en gekalibreerde accuracies en het verschil in procentpunten getoond. Ter beschrijving van de dip gebruiken we voor ieder BN-beleid:

`dipdiepte = (accuracy_epoch96 + accuracy_epoch98) / 2 - accuracy_epoch97`.

Een positieve waarde betekent dat epoch 97 onder het gemiddelde van de omliggende epochs ligt. Het verschil `dipdiepte_saved - dipdiepte_calibrated` beschrijft hoeveel de dip kleiner wordt. Er is geen gekozen grens voor statistische significantie en er worden geen p-waarden of betrouwbaarheidsintervallen uit deze drie afhankelijke checkpoints afgeleid.

Wordt vooral de dip kleiner, dan ondersteunt dat een rol van BN-statistieken in deze casus. Verbetert ieder checkpoint evenveel, dan verklaart een algemene accuracywinst door kalibratie de specifieke dip niet. Blijft de dip bestaan, dan is BN-kalibratie volgens deze methode onvoldoende. Ook een duidelijke verbetering bewijst niet dat BN de enige historische oorzaak was.

Het notebook maakt geen volledige dipvergelijking bij ontbrekende resultaten of mislukte oorspronkelijke evaluaties. Eerste-batch-BN-probes zijn slechts aanvullende verkennende aanwijzingen; ze vertegenwoordigen niet de hele validatieset.

## Afbakening

Deze diagnose verandert het trainingsprotocol niet. Er worden geen nieuwe gewichten geleerd, geen andere quantizers ingesteld, geen nieuwe FP32-resultaten berekend en geen continual-learningdata geïntroduceerd. Een eventuele blijvende evaluatieaanpassing of onderzoek van quantisatiesprongen is een afzonderlijke vervolgbeslissing.

## Bronnen

1. Eigen onderzoeksdata: `reference/metrics.csv`, `reference/source_run.json`, `reference/dataset_manifest.json` en `reference/fp32_calibration_manifest.json`, afkomstig uit de feedbackbundel hierboven.
2. Eigen gevalideerde implementatie: `diagnostic_core.py`, `mxpilot/full_eval.py`, `mxpilot/model.py`, `mxpilot/quantization.py` en hun historische hashes in `reference/code_hashes.json`.
3. [PyTorch 2.10 — BatchNorm2d](https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm2d.html): beschrijving van running statistics, affine parameters en de momentum-update. Geraadpleegd op 7 december 2026.
4. [PyTorch 2.10 — torch.load](https://docs.pytorch.org/docs/2.10/generated/torch.load.html): laden op CPU met `weights_only=True`. Geraadpleegd op 7 december 2026.
