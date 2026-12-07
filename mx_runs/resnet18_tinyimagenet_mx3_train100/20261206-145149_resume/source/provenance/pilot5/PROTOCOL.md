# Protocol — offline ResNet-18/Tiny ImageNet, MX3 ×64

## 1. Onderzoeksvraag en vooraf vastgelegde keuzes

De proef onderzoekt of de bestaande truncation-ready training met drie MX-
precisies technisch stabiel werkt op een groter classificatieprobleem. We
meten na elke epoch de accuracies van E4M3, E2M3, E2M1 en een aanvullende
raw-FP32-evaluatieroute. Dit is een vijf-epochpilot, geen meting van catastrophic
forgetting en geen hyperparameterzoektocht. Alle 200 klassen zijn vanaf het begin
beschikbaar. Een dergelijk model is later geen geldige initialisatie voor een
strikt class-incremental experiment waarin toekomstige klassen onbekend moeten zijn.

Bronnen worden hieronder gescheiden van projectkeuzes. Er worden geen eerder
gemeten SVHN-accuracies als Tiny ImageNet-resultaten opgenomen.

## 2. Literatuurinstellingen

Bron: Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati en Simone
Calderara, *Dark Experience for General Continual Learning: a Strong, Simple
Baseline*, NeurIPS 2020, §4.1 en tabel 2.

- [Paper](https://papers.nips.cc/paper_files/paper/2020/file/b704ea2c39778f07c617f6b7ce480e9e-Paper.pdf)
- [Officieel supplement met oorspronkelijke code](https://proceedings.neurips.cc/paper_files/paper/2020/file/b704ea2c39778f07c617f6b7ce480e9e-Supplemental.zip)
- [Historische Mammoth-versie](https://github.com/aimagelab/mammoth/tree/neurips2020)

De relevante bronbestanden zijn ongewijzigd vastgelegd onder
`provenance/DER_neurips2020/`, met hashes in `provenance/SOURCE_MANIFEST.json`.

| Keuze | Primaire codebron |
|---|---|
| JOINT gebruikt de SGD-baseline-instellingen | `utils/main.py`: selectie van `best_args[dataset]['sgd'][-1]` voor `joint` |
| Tiny ImageNet: lr 0,03; batch 32; 100 epochs | `utils/best_args.py`: `seq-tinyimg` → `sgd` → `-1` |
| Alle klassen samen, opnieuw initialiseren en één trainingslus | `models/joint.py`, `end_task()` |
| SGD zonder extra opties; geen scheduler | `models/joint.py`: `SGD(self.net.parameters(), lr=self.args.lr)` |
| Crop 64 met padding 4, horizontal flip, normalisatie | `datasets/seq_tinyimagenet.py`: `TRANSFORM` |
| ResNet-18 met 200 outputs en kleine stem | `datasets/seq_tinyimagenet.py`, `backbone/ResNet18.py` |

De oorspronkelijke SGD-aanroep geeft momentum en weight decay niet op; hun
defaults zijn nul. Dit pakket maakt die waarden expliciet, evenals
`nesterov=False`. De learning rate blijft 0,03 gedurende alle vijf epochs.
Een reductie van 100 naar 5 epochs is onze afgesproken pilotkeuze.

De normalisatie gebruikt mean `(0.4802, 0.4480, 0.3975)` en standaardafwijking
`(0.2770, 0.2691, 0.2821)`. Validatie gebruikt geen crop of flip. Er wordt niet
naar 224×224 opgeschaald. Het model gebruikt 3×3/stride-1 als stem, geen initiële
maxpool, vier stages met `[2,2,2,2]` BasicBlocks, breedtes 64/128/256/512 en globale
gemiddelde pooling. Er zijn geen pretrained gewichten.

## 3. Dataset

Officiële download: [Stanford Tiny ImageNet](https://cs231n.stanford.edu/tiny-imagenet-200.zip).
De originele JPEG-indeling wordt rechtstreeks gelezen:

- `train/<wnid>/images/`: 500 beelden per klasse, 100.000 totaal;
- `val/images/` met `val/val_annotations.txt`: 50 beelden per klasse, 10.000 totaal;
- de onbenoemde challenge-testset wordt niet gebruikt.

De `wnids.txt`-volgorde bepaalt de mapping naar klasse-indexen en wordt voor
beide splits vastgelegd. `dataset_manifest.json` rapporteert aantallen,
klassemapping en een indexhash. Die hash controleert de lijst van relatieve
bestandsnamen en labels; hij is geen inhoudshash van alle individuele beelden.
De downloader berekent een SHA-256 van de opgehaalde ZIP en controleert de ZIP-
CRC's en de verwachte structuur. Er wordt geen ongeverifieerde 'officiële'
checksum ingevuld. Bestaande datasets worden niet overschreven of herschikt.

De paperloader gebruikte een geconverteerde `.npy`-verdeling. Dit pakket leest
de officiële gelabelde train/val-splits en gebruikt dezelfde preprocessing.
Byte-identiteit met de historische `.npy`-beelden en hun volgorde is niet
vastgesteld. Dit is, naast MX en de korte duur, een beperking van een exacte
reproductieclaim. De gelabelde validatiesplit wordt voor monitoring en de
E4M3-checkpointselectie gebruikt, niet als onafhankelijke finale test.

## 4. Bestaande projectmethode: ongewijzigde numerieke regels

De bron is de eerdere eigen proefbundel `mx_triple_scale64_pilot5_v1.zip`.
De drie codecs worden byte-identiek hergebruikt. Gewichten worden per
outputkanaal in groepen van 32 gegroepeerd, met dezelfde nulpadding.

De voorbewerking van een te kwantiseren laag is:

`G(W) = tanh(W) / max(abs(tanh(W))) * mean(abs(W)).detach()`.

Bij een volledig nultensor wordt de deler één; aan niet-nulle lagen wordt geen
epsilon toegevoegd. De afgeleide door `tanh` en de maximum-normalisatie blijft
behouden; de gemiddelde absolute masterwaarde is detached, zoals eerder.

E4M3 wordt eenmaal per laag en minibatch met nearest-even gecodeerd. Vanuit
broncode `[s e3 e2 e1 e0 m2 m1 m0]` worden de twee laagste exponentbits verwijderd:

```python
sign = code >> 7
exponent = (code >> 3) & 15
mantissa = code & 7
code_e2m3 = (sign << 5) | ((exponent >> 2) << 3) | mantissa
code_e2m1 = code_e2m3 >> 2
```

Voor E8M0-broncode `k` is de gedeelde schaal `S=2**(k-127)`. E4M3 behoudt
`k`; beide lagere precisies gebruiken `k+6`, dus `64*S`. Ook nulblokken volgen
deze regel. Een uitkomst boven 254 is een fout; er is geen clipping of wraparound.
E2M1 neemt dezelfde schaal over en vermenigvuldigt deze niet nogmaals met 64.

De complete route gebruikt de bestaande identity-STE naar `G(W)`, zonder een
factor 64 op de gradient. Elke precisie krijgt een eigen autogradgraph voor
`G(W)`; de gedeelde cache bevat uitsluitend detached codes en schaalbytes.
De FP32-masters veranderen pas na de drie backwardpasses.

De nieuwe architectuur kwantiseert alle convoluties binnen de residualblokken,
inclusief de drie 1×1-shortcuts. De eerste stemconvolutie en laatste classifier
blijven FP32, overeenkomstig het eerdere first/last-layerbeleid. Alle
BatchNormposities krijgen precies drie afzonderlijke banken, ook de shortcut-
en stemnormalisatie. Hun affine parameters en running statistics zijn per modus.
De ongebruikte 1/2-bitbanken uit de oude CNN-8-wrapper worden niet meegenomen.

## 5. Distillatie, update en FP32-evaluatie

Het eerder gebruikte Any-Precision-trainingspatroon wordt behouden, met
dezelfde soft-cross-entropy via `-bmm(teacher, log_softmax(student)).mean()`:

1. E4M3: harde cross-entropy met de echte labels; backward.
2. E2M3: soft-cross-entropy met detached E4M3-softmax, temperatuur 1; backward.
3. E2M1: soft-cross-entropy met detached E2M3-softmax, temperatuur 1; backward.
4. Eén SGD-update met de opgetelde gradients; geen deling door drie.

Er is geen extra FP32-teacher, FP32-loss, replaybuffer of CF-mechanisme.
De FP32-masters ontvangen wel gradients via de drie MX-routes. Harde labels
worden voor de lagere precisies gebruikt om trainaccuracy te meten, maar niet
als extra trainingsloss.

Na iedere epoch volgen vier evaluaties op dezelfde minibatches en hetzelfde
checkpoint. E4M3/E2M3/E2M1 gebruiken hun eigen opgeslagen BN-bank. FP32 gebruikt
de ruwe mastergewichten, slaat zowel `G(W)` als de MX-codec over en gebruikt de
E4M3-bank. Er vindt geen enkele BatchNormherkalibratie of gewichtsupdatering plaats.
FP32-training wordt door het model geweigerd.

Deze raw-FP32-route kan afwijken door zowel de ontbrekende voorbewerking als de
BN-mismatch. Er is daarom geen garantie dat zij de hoogste accuracy heeft.
Zij wordt expliciet als diagnostische, niet afzonderlijk getrainde uitvoering
gerapporteerd. Dit is de beperkte evaluatie die in de bespreking is afgesproken.

## 6. Vastlegging en selectie

De seed blijft `20261009`, zoals in de vorige drieprecisiepilot. Shuffling en
augmentatie worden per epoch met een vastgelegde seed gestart; Windowsworkers
krijgen afzonderlijke afgeleide seeds. FP32-convoluties draaien zonder AMP of
TF32. `cudnn.benchmark=True` blijft behouden. Software- en GPU-versies worden
opgeslagen; er wordt geen absolute bitreproduceerbaarheid over CUDA-apparaten beloofd.

Elke epoch bevat 3.125 optimizerupdates bij 100.000 beelden en batchgrootte 32.
Een volledige pilot bevat dus 15.625 updates en 46.875 trainingsforwards. Alle
10.000 validatiebeelden worden voor elk van de vier modi gebruikt. Trainloss
is niet voor elke precisie hetzelfde type loss; de notebook vermeldt dat.

Elke complete epoch levert een checkpoint met model, optimizer, RNG, contract
en volledige meetgeschiedenis tot die epoch. Hashcontrole en `weights_only=True`
worden gebruikt bij het herladen. Resume schrijft in een nieuwe runmap.
De eerste strikte E4M3-validatiemaximumscore bepaalt het beste checkpoint.
Alle precisies worden bij vergelijking uit één gezamenlijk checkpoint genomen.

`metrics.csv` bevat losses en accuracies; `epochs.csv` bevat tijden en piek-
CUDA-geheugen; `prediction_counts.csv` bevat de voorspelde klasseverdeling.
Fouten worden expliciet opgeslagen; er is geen minimumaccuracy voor een
technische PASS. Lage accuracy of eindige nulgradients worden niet stilzwijgend
met andere instellingen gecorrigeerd. NaN/Inf of geschonden code-/BN-regels stoppen de run.

## 7. Interpretatiegrenzen

Vijf epochs geven een eerste technische en verkennende learning-curvecontrole.
Ze bepalen nog niet welke precisie bij convergentie nodig is. Er wordt geen
statistische conclusie getrokken uit één seed. De 100-epoch-JOINT-accuracy uit
de paper is geen streefwaarde die deze vijf-epochpilot al moet halen.

De codec gebruikt FP64-tussenberekeningen voor exact gedefinieerde conversie;
de netwerkuitvoering en masters blijven FP32. Deze software-emulatie meet geen
native MX-latency, energie of trainingsgeheugenbesparing. Verschillende accuracies
kunnen de latere hardwareafweging motiveren, maar bewijzen op zichzelf geen energievoordeel.
