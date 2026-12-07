# Protocol — volledige MX3-training op ResNet-18 / Tiny ImageNet

## Status en doel

Dit is de vooraf afgesproken **offline basisproef van 100 epochs**, met alle
200 klassen tegelijk. Doel is de learning curves en eindaccuracy van één
truncation-ready model bij drie MX-precisies en de afgesproken FP32-uitvoering
te meten. De vijf-epochpilot en de daaropvolgende FP32-diagnose zijn de
projectbronnen. Dit pakket bevat geen nieuwe gemeten onderzoeksresultaten.
Continual learning, replay en catastrophic forgetting worden pas in latere
proeven toegevoegd.

## 1. Wetenschappelijke bron versus eigen methode

Referentie: P. Buzzega, M. Boschini, A. Porrello, D. Abati en S. Calderara,
*Dark Experience for General Continual Learning: a Strong, Simple Baseline*,
NeurIPS 2020, §4.1, p. 5.
[Paper](https://papers.nips.cc/paper_files/paper/2020/file/b704ea2c39778f07c617f6b7ce480e9e-Paper.pdf).

De paper vermeldt 100 epochs per taak voor Sequential Tiny ImageNet. Voor de
hier gebruikte offline JOINT-instelling is ook de oorspronkelijke implementatie
gecontroleerd: de `neurips2020`-versie van
[Mammoth](https://github.com/aimagelab/mammoth/tree/neurips2020), lokaal bewaard
in `provenance/DER_neurips2020/`.

| Keuze | Controleerbare bron in het pakket |
|---|---|
| 100 epochs, batch 32, lr 0,03 | `best_args.py`: `seq-tinyimg`, `sgd`, buffer `-1` |
| JOINT gebruikt deze SGD-instellingen | `main.py`: mapping van `joint` naar `sgd` |
| Alle klassen samen, nieuw model, 100 totale epochs | `joint.py`: offline lus met `n_epochs` |
| SGD zonder momentum/weight decay/scheduler | `joint.py`: oorspronkelijke SGD-aanroep |
| Architectuur en augmentatie | `ResNet18.py` en `seq_tinyimagenet.py` |

De numerieke MX-methode, drie BN-banken, distillatie en FP32-kalibratie zijn
**eigen projectkeuzes**. Dit is daarom geen exacte reproductie van de
FP32-resultaten uit de paper. Ook de oorspronkelijke `.npy`-dataconversie is
niet byte voor byte vergeleken met onze officiële JPEG-splits. Eén seed levert
geen foutenmarge of statistisch onderbouwde superioriteitsclaim.

## 2. Architectuur, data en optimalisatie

- ResNet-18 met 3×3/stride-1-stem, geen initiële maxpool, stages `[2,2,2,2]`,
  breedtes 64/128/256/512, global average pooling en classifier voor 200 klassen.
- Alle 19 convoluties binnen residualblokken en shortcuts gebruiken MX.
  Stemconvolutie en eindclassifier blijven raw FP32. Twintig BN-posities
  hebben elk drie eigen banken, inclusief eigen affine parameters.
- Officiële Tiny ImageNet-JPEG-data: 100.000 trainingsbeelden en 10.000
  gelabelde validatiebeelden, 200 klassen, 64×64 RGB. Challenge-test niet gebruikt.
  Bron: [Stanford](https://cs231n.stanford.edu/tiny-imagenet-200.zip).
- Class mapping volgt `wnids.txt`. Train: random crop 64 met padding 4 en
  horizontale flip. Normalisatie: mean `(0.4802,0.4480,0.3975)` en standaardafwijking
  `(0.2770,0.2691,0.2821)`. Validatie en kalibratie hebben geen augmentatie.
- 100 epochs **vanaf nul**, seed `20261009`, batch 32, SGD lr `0.03`, momentum 0,
  weight decay 0, nesterov false, geen scheduler. Eén epoch telt 3.125 updates;
  100 epochs tellen 312.500 updates. De blokken veranderen deze globale planning niet.
- FP32-masters en activaties, geen AMP of TF32. `cudnn.benchmark=True` blijft
  behouden. De software-emulatie gebruikt dezelfde codecs als de pilot.

Datasetbestanden worden niet overschreven. Het manifest legt aantallen,
klassemapping en de indexhash vast. De indexhash dekt geordende relatieve paden
en labels, **niet** de bytes van alle beelden. Bij een download worden ZIP-hash,
CRC en structuur gecontroleerd; een niet-beschikbare officiële checksum wordt
niet ingevuld. Bestaande data worden ter plaatse gevalideerd.

## 3. Ongewijzigde MX-training

Voor te kwantiseren lagen:

`G(W) = tanh(W) / max(abs(tanh(W))) * mean(abs(W)).detach()`.

De nultensorguard, per-outputkanaalgroepen van 32, nulpadding, nearest-even
E4M3-broncode, gedeelde broncache en identity-STE naar G(W) blijven gelijk.
Er wordt geen factor 64 op de gradient gezet. De codec en de trainingsfuncties
zijn onveranderd overgenomen; hun herkomst staat in `provenance/`.

Exponenttruncatie houdt de hoogste twee exponentbits over en behoudt drie
mantissabits. De E8M0-schaalcode wordt met 6 verhoogd: schaal ×64. Overflow
boven 254 stopt met een fout; er is geen clipping of wraparound. Mantissatruncatie
naar E2M1 gebruikt `code_e2m3 >> 2` met **dezelfde E2M3-schaal**, dus zonder
nogmaals ×64 toe te passen.

Per minibatch:

1. E4M3: harde cross-entropy met labels, backward.
2. E2M3: soft cross-entropy met detached E4M3-softmax, backward.
3. E2M1: soft cross-entropy met detached E2M3-softmax, backward.
4. Eén SGD-update op de opgetelde gradients; geen deling door drie.

Temperatuur is 1. De oorspronkelijke `bmm`-reductie blijft behouden. De lagere
precisies krijgen geen extra harde CE-loss. Hun trainaccuracy gebruikt wel de
labels. Er is geen FP32-loss, extra teacher of extra SGD-update.

## 4. FP32-evaluatie en scheiding van training

Na iedere epoch wordt een aparte modelkopie gemaakt van de actuele masters.
Voor de 19 MX-lagen gebruikt deze kopie G(W), zonder MX-codec. Stem en classifier
blijven zoals in de training. De kopie krijgt de actuele E4M3-affine BN-parameters
(gamma/beta); alleen de running means, running variances en batchcounters van
haar actieve banken worden opnieuw bepaald. Alle parameters zijn bevroren.

De kalibratieselectie is dezelfde als in de goedgekeurde FP32-diagnose:
50 trainingsbeelden per klasse, dus 10.000 in totaal, geselecteerd met seed
20261009 en daarna één keer globaal gehusseld. Elke epoch gebruikt dezelfde
selectie en volgorde, zonder augmentatie, batch 32, inclusief de laatste 16
beelden. Er worden geen validatiebeelden gebruikt voor kalibratie.

BN-momenten worden na reset gewogen naar het aantal beelden per batch. Dit is
het behouden gemiddelde van minibatchmomenten; het is geen claim van exacte
gepoolde datasetvariantie. Het geïsoleerde evaluatiemodel blijft verder in eval;
alleen zijn actieve BN-banken gebruiken tijdelijk trainingsbatchstatistieken.

De drie MX-uitvoeringen worden geëvalueerd met hun eigen **opgeslagen** banken.
Er worden geen gekalibreerde FP32-statistieken teruggeschreven naar het
trainingsmodel. Modelstaat, gradients, mode, Python/NumPy/Torch/CUDA-RNG en
loadergenerators worden gecontroleerd/behouden, ook bij een evaluatiefout.
De gekalibreerde FP32-bankstaat wordt afzonderlijk in het epochcheckpoint bewaard.

FP32 is dus de G(W)-uitvoering van de via MX getrainde masters, met post-hoc
BN-kalibratie. Het is geen afzonderlijk FP32-getrainde baseline. Een verschil
in accuracy tussen FP32 en MX omvat ook het verschil in BN-procedure; het is
geen zuivere isolatie van alleen het aantal bits.

## 5. Blokken, checkpoints en herstel

Het eerste commando traint epochs 1–5. Iedere hervatting doet vijf extra epochs,
begrensd op 100. Na een onderbreking op bijvoorbeeld epoch 7 loopt het volgende
standaardblok 8–12. Dit is bewust vijf extra epochs, geen reset naar veelvouden
van vijf. De datasetshuffling en worker-RNG worden per globale epoch opgebouwd
zoals in de pilot.

Iedere complete epoch levert een immutable checkpoint met masters, alle drie
MX-BN-banken, optimizer, RNG, configuratie, codehashes, runtime, datasetindex,
kalibratieselectiehash, FP32-bankstaat en cumulatieve meetgeschiedenis. Laden
gebruikt checksumcontrole en `torch.load(weights_only=True)`. Een schema voor
deze 100-epochproef voorkomt onbedoeld hervatten vanaf een pilotcheckpoint.

`progress.json` wordt pas gepubliceerd nadat het verwezen immutable checkpoint
compleet is. `--latest` controleert de voortgang van één trainingsreeks en kiest
de hoogste volledige epoch. Een nieuw hervatsegment importeert geschiedenis en
recoverycheckpoint in een eigen map. Eerdere segmentmappen blijven onaangeroerd.
De `last`- en `best_E4M3`-aliassen mogen alleen binnen de nieuwe actieve map worden
vernieuwd; de genummerde epochbestanden niet.

Runtimecontrole bewaakt onder meer workers, CPU-threads, PyTorch/torchvision,
CUDA-runtime en GPU-naam. NumPy/Python/platformgegevens worden ook gelogd.
Volledig herstel van trainingstoestand is voorzien; bitidentieke voortzetting
op CUDA wordt door cuDNN benchmarking/niet-deterministische kernels niet beloofd.
CPU-fixtures testen exacte continuïteit van de implementatie.

## 6. Uitkomsten, selectie en interpretatie

`metrics.csv` bevat zeven regels per epoch: drie train- en vier validatiemodi.
Alle vier validatiemodi zien dezelfde 10.000 beelden bij hetzelfde checkpoint.
`epochs.csv` rapporteert train-, validatie-, aparte FP32-kalibratietijd en
CUDA-piekgeheugen. `val_seconds` sluit kalibratie uit; `epoch_seconds` omvat
trainen, kalibratie, evaluatie en controles, maar wordt vóór het schrijven van
het checkpoint gemeten. Het is dus geen volledige verstreken tijd tussen
processtart en -einde. `prediction_counts.csv` bewaart de klasseverdeling.

Primaire vergelijking: de vier accuracies op **epoch 100**. De eerste strikte
E4M3-validatiemaximumscore bepaalt het aanvullende beste checkpoint; alle
precisies worden ook daarbij op dezelfde epoch vergeleken. Er wordt niet per
precisie een gunstiger epoch uitgekozen. Validatie dient voor monitoring en
selectie en is geen onafhankelijke finale testset.

Fouten en ontbrekende/afgebroken epochs worden expliciet geregistreerd. Geen
accuracydrempel bepaalt een technische PASS. Instellingen worden niet automatisch
veranderd om een gunstiger resultaat te verkrijgen. De notebook laat originele
CSV's intact en maakt afgeleiden in een aparte map.

Deze proef kan aantonen of precisies verschillende accuracies opleveren onder
het gekozen protocol. Python/FP32-emulatietijd en GPU-geheugen bewijzen geen
native MX-energievoordeel. Daarvoor is een latere hardwaremeting of onderbouwd
hardwarekostenmodel nodig. Eén seed blijft een eerste basisresultaat.
