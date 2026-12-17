# Vastgelegd onderzoeksprotocol — Class-IL vanaf nul, blokken van 25

## Onderzoeksvraag en fasering

Hoe verandert de classificatieprestatie van onze gezamenlijk getrainde precisies wanneer opeenvolgende groepen van twintig Tiny ImageNet-klassen worden aangeleerd zonder maatregel tegen catastrophic forgetting?

Deze versie begint een afzonderlijke training vanaf epoch 0, met een nieuw model, nieuwe optimizer en nieuwe BN-banken. Er worden geen eerdere gewichten of meetrecords geladen. De eerste opdracht voert uitsluitend epochs 1–25 van taak 1 uit. Daarna wordt telkens tot de volgende grens van 25 hervat: 26–50, 51–75, 76–100, en zo verder over tien taken van twintig klassen met honderd epochs per taak. Tijdens taak 1 kan nog geen vergeten van een voorgaande taak worden gemeten. Dezelfde seed 20261009 blijft behouden; er worden geen learning-rate- of andere hyperparameterzoektochten gestart.

## Wetenschappelijke broninstellingen

Bron: Buzzega, Boschini, Porrello, Abati en Calderara, **Dark Experience for General Continual Learning: a Strong, Simple Baseline**, NeurIPS 2020. [Paper](https://proceedings.neurips.cc/paper/2020/file/b704ea2c39778f07c617f6b7ce480e9e-Paper.pdf), §4 p. 4 (taakverdeling) en §4.1 p. 5 (model en trainingsopzet).

De oorspronkelijke code staat vast op Mammoth-commit `cb9a36d788d6ad051c9eee0da358b25421d909f5`, behorend bij `neurips2020`. De relevante ongewijzigde bestanden en een URL/SHA-256-audit zijn opgenomen in `provenance/DER_neurips2020/`.

| Keuze | Bewijs in oorspronkelijke code |
|---|---|
| ResNet-18, 200 uitgangen, geen pretraining | `seq_tinyimagenet.py`, `get_backbone()` |
| 10 taken × 20 klassen | `seq_tinyimagenet.py`; `continual_dataset.py`, opeenvolgende labelintervallen |
| SGD lr 0,03, batch 32, 100 epochs | `best_args.py`, sectie `seq-tinyimg` → `sgd` |
| 100 epochs **per taak** | `training.py`, de epochlus staat binnen de taaklus |
| Momentum 0, weight decay 0, geen Nesterov | `continual_model.py`, `SGD(parameters, lr=args.lr)` en bijbehorende standaardinstellingen |
| Geen scheduler in deze route | `sgd.py`, `training.py` |
| Model en optimizer blijven bestaan bij taakovergang | `training.py` |
| Class-IL-argmax over alle 200 uitgangen | `training.py::evaluate`; taakmaskering alleen voor de afzonderlijke Task-IL-score |

Hieruit wordt het referentieprotocol overgenomen. Onze precisietraining wijkt bewust af van de FP32-SGD-route uit de paper. Ook de hieronder beschreven gegevensroute en kalibratie maken dit **geen exacte reproductie van de tabelaccuracies**.

## Onze vastgehouden trainingsmethode

De model-, kwantisatie-, codec-, trainingsstap- en FP32-evaluatiecode is overgenomen uit de eerder gebruikte offline proef. `provenance/UNCHANGED_CORE.json` legt de bytevergelijking vast. De numerieke kern blijft ongewijzigd. De nieuwe orchestratielaag regelt een verse start, eigen run- en checkpointidentiteit en grenzen van 25 epochs. `provenance/FROMZERO25_CHANGES.json` legt die wijzigingen vast.

- Drie trainingspasses per minibatch: E4M3, E2M3, E2M1, met dezelfde FP32-mastergewichten en FP32-activaties.
- E4M3 gebruikt de ware labels. E2M3 leert van de losgekoppelde E4M3-uitvoer; E2M1 van de losgekoppelde E2M3-uitvoer. Temperatuur 1, som van drie batchgemiddelde losses, één optimizerstap per minibatch.
- MX-blokken van 32; exponenttruncatie met schaalfactor 64; E2M1 behoudt de schaal van E2M3 bij mantissatruncatie.
- Gewichtsvoorbewerking G(W) behouden. Binnenste en shortcutconvoluties gebruiken de MX-route; stemconvolutie en eindclassifier blijven raw FP32 zoals voorheen.
- Drie eigen trainbare MX BN-banken. Deze worden bij taakovergangen behouden en tijdens de normale training bijgewerkt. Geen evaluatiekalibratie voor de MX-banken.
- Geen replaybuffer, geen oude trainingsbeelden, geen opgeslagen oude logits, geen EWC en geen bevroren ouder model als leerkracht.
- Nieuw model, seed 20261009; geen gewichten uit de eerdere offline all-class-training.

De exacte configuratie staat in `config_classil.json`. AMP/TF32 blijven uit; cuDNN benchmark en niet-deterministische algoritmen blijven zoals in de vorige proef. Seeds, model-, optimizer- en RNG-toestanden worden vastgelegd; dat garandeert geen bitidentieke voortzetting op alle GPU/runtimecombinaties.

## Klassevolgorde en datasetscheiding

`class_order/tinyimagenet_class_order.json` is de eerder gecontroleerde export met SHA-256:

`1e409a5f1b31a6ed24cdad9dcb88d6b5d692b3b88ad30527689cbe5c9bb305e7`

De native WNID-volgorde van de officiële JPEG-dataset wordt expliciet omgezet naar de geverifieerde Mammoth-labels 0–199. Taak 1 bevat labels 0–19; taak 2 labels 20–39, enzovoort. De classifier heeft vanaf het begin 200 uitgangen. Het selecteren van beelden voor de huidige taak verandert de outputruimte niet.

De mapping is geverifieerd tegen de officiële huidige mirror `aimagelab-ta/tinyimg`, revision `34b7b3d692bc86055741d05dc09205379ee6fcfc`, met een onafhankelijke trainingscrosscheck. De historische 2020-archieven zijn niet byte voor byte vergeleken. De verwerkte mirrorbeelden en onze JPEG-route verschillen bovendien op pixelniveau. Dezelfde gecontroleerde klassevolgorde is dus onderbouwd; volledige identiteit van historische data/preprocessing is niet vastgesteld.

Per taak: 10.000 trainingbeelden, batch 32 en `drop_last=False`: 313 optimizerstappen, laatste batch 16. Training gebruikt uitsluitend de twintig huidige klassen. Random crop 64 met padding 4 en horizontale flip blijven behouden. Validatie gebruikt geen augmentatie en uitsluitend reeds geleerde taken: 1.000 beelden na taak 1, uiteindelijk 10.000 na taak 10. Het volledige datasetindexbestand mag voor controles worden gelezen; toekomstige beelden worden niet door modeltraining of kalibratie gevoerd.

Dataset- en selectiehashes dekken bestandsnamen, labels, volgorde en aantallen. De aanwezige JPEG-bestanden worden bij iedere hervatting niet volledig inhoudelijk gehasht; een ongewijzigde index bewijst dus niet dat alle beeldbytes onveranderd zijn gebleven. Er wordt niets aan de dataset gewijzigd.

## FP32-evaluatie en kalibratie

Na iedere epoch wordt een afzonderlijke bevroren kopie voor FP32 gemaakt: G(W) zonder MX-kwantisatie, met de E4M3-affine BN-parameters als vertrekpunt. De running means en variances worden opnieuw bepaald met exact vijftig trainingbeelden per huidige klasse: duizend beelden in totaal, zonder augmentatie. Selectie en volgorde liggen per taak vast; seed 20261009. Oude en toekomstige trainingsklassen en alle validatiebeelden zijn uitgesloten van de kalibratie.

Er zijn geen FP32-optimizerupdates of extra FP32-trainingsloss. De oorspronkelijke gewichten, MX BN-banken, gradients, modus en RNG worden door de isolatiecode gecontroleerd en behouden. De aparte FP32 BN-toestand wordt bij het checkpoint opgeslagen, maar niet naar het trainingsmodel teruggeschreven.

Interpretatiebeperking: achteruitgang van FP32 op oude taken kan zowel gewichtsveranderingen als de aanpassing van de aparte BN-statistieken aan uitsluitend de nieuwe taak weerspiegelen. FP32 en MX verschillen hierdoor ook in evaluatienormalisatie. Onze FP32-score is geen score van een afzonderlijk volledig in FP32 getraind referentienetwerk.

## Metingen

Na iedere epoch worden alle vier evaluatieroutes op dezelfde geleerde validatiebeelden gemeten. CE en argmax gebruiken steeds alle 200 uitgangen; ook een voorspelling van een nog niet getrainde klasse telt als fout. De evaluator ontvangt geen taakidentiteit om de logits te maskeren. Trainingaccuracies zijn cumulatieve statistieken tijdens wisselende updates; validatieaccuracies worden na de epoch op één vaste modeltoestand gemeten.

Per precisie bewaren we algemene accuracy, accuracy per geleerde taak, loss, voorspelde klassetellingen, correcte tellingen en support. De notebook berekent forgetting alleen uit volledig voltooide taakeinden. Met A(t,j) de accuracy op taak j na afronden van taak t:

`F(t) = gemiddelde over j < t van [max over s = j..t van A(s,j) − A(t,j)]`.

De huidige waarde telt mee in het maximum. Onze reeks bevat uitsluitend evaluaties nadat de betreffende taak is getraind. De oorspronkelijke `training.py` voegt ook een evaluatie van een nieuwe taak vóór haar training toe voor forward transfer; die waarde kan in het maximum van `metrics.py` terechtkomen. Wij voeren zulke pre-taakevaluaties niet uit en claimen dus geen volledig identieke forgetting-observatiematrix. Bij taak 1 is onze forgettingmetriek niet van toepassing. Er worden geen ontbrekende waarden als nul ingevuld en geen minima/maxima van onvoltooide tussentijdse epochs vermengd met deze taakeindmetriek. Resultaten met één seed zijn geen gemiddelde ± standaardafwijking over de tien paperherhalingen.

Iedere nieuwe epoch levert tijdmetingen voor training, FP32-kalibratie, vier-routevalidatie, evaluatie-isolatie en checkpointopslag. De al uitgevoerde oude vijf-epochpilot dient uitsluitend als indicatie van de looptijd; zijn resultaten worden niet in deze nieuwe meetreeks opgenomen. Waar mogelijk gebruikt de notebook epochs na de eerste voor de indicatieve extrapolatie. Training en kalibratie hebben een vaste omvang; validatie groeit mee met het aantal geleerde taken. Het volledige traject komt neer op 1.000 huidige-taaktrainingen en 5.500 taak-1-equivalenten van validatie. De gemeten `total_seconds` eindigt na checkpointopslag; meetbestand-/CSV-uitvoer, feedbackbundeling, datasetcontrole bij hervatten, pauzes en thermische/GPU-variaties vallen daarbuiten. De paper evalueert hoofdzakelijk na een taak; onze per-epochmonitoring kost dus extra tijd.

## Opslag, herstel en onderzoekstrouw

Een epoch wordt pas gepubliceerd wanneer zijn checkpoint en ruwe meetrecord compleet zijn. Ruwe epoch-JSON blijft onveranderlijk; CSV en status zijn afgeleide weergaven. Twee wisselende checkpoints houden een vorige complete toestand beschikbaar. Epoch 25 en alle taakeinden krijgen bovendien een onveranderlijk archiefcheckpoint. Alleen deze eigen technische rolling-statebestanden wisselen; de dataset en eerdere onderzoeksbestanden worden niet overschreven.

Resume controleert schema, configuratie, codehashes, runtime, datasetindex, volgorde en kalibratieselectie. Het nieuwe schema en de nieuwe configuratie weigeren zowel offline checkpoints als checkpoints van de eerdere pilot en de eerdere vervolgversie. Beschadiging van het actieve checkpoint leidt tot een fout, niet tot stilzwijgend teruggaan naar een oudere epoch. Een geheel opgeslagen nog niet gepubliceerde epoch kan worden hersteld; ontbreken daardoor timingwaarden, dan blijven die expliciet ontbrekend. Schrijven naar dezelfde run vanuit twee processen wordt met een OS-lock geblokkeerd.

Feedback bevat code, configuratie, geselecteerde paden/labels, resultaten en audits, maar geen datasetbeelden of modelgewichten. Werkelijke GPU-validatie en accuracies van deze nieuwe proef moeten nog op de laptop worden gemeten.
