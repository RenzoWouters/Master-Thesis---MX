# Protocol — afzonderlijke honderd-epochtrainingen met MX-truncatie

## Onderzoeksvraag en vooraf vastgelegd eindpunt

Deze proef onderzoekt het leerresultaat van vijf gezamenlijk getrainde
MX-gewichtsformaten met truncatie tijdens de forward-pass. De goedgekeurde
vijf-epochpilot wordt uitgebreid tot **honderd epochs per arm**, waarbij elke
nieuwe arm vanaf nul begint. Het primaire eindpunt is epoch 100, niet het
beste testepoch. De directe vijf-formaattraining op epoch 100 is de
historische referentie.

A en B worden afzonderlijk gestart. Er is geen automatische overgang van
A naar B. Een herstart van de pc tussen de twee trainingen verandert het
protocol niet. De later uitgevoerde vergelijking controleert de opgeslagen
beginvoorwaarden, toevalsstromen, data en configuratie.

## Routes

| Formaat | A | B | Schaalexponent-offset t.o.v. bron |
|---|---|---|---:|
| E4M3 | Direct uit actuele `G(W)` | Direct uit actuele `G(W)` | Direct bepaald |
| E5M2 | Direct uit actuele `G(W)` | Direct uit actuele `G(W)` | Direct bepaald |
| E2M3 | E4M3 → E2M3 | E4M3 → E2M3 | +6 |
| E3M2 | E4M3 → E3M2 | E5M2 → E3M2 | A: +4; B: +11 |
| E2M1 | E4M3 → E2M3 → E2M1 | E4M3 → E2M3 → E2M1 | +6 +0 |

Alleen de E3M2-route verschilt. E2M1 wordt eenmaal geëvalueerd en draagt
eenmaal aan de totale loss bij. De volledige E5M2→E3M2→E2M1-keten is geen
extra trainingsroute in deze vergelijking.

De lagere formaten worden uit de broncodes en hun E8M0-shared scale gemaakt,
zonder FP32-herquantisatie naar het doelformaat. De hoogste resterende
exponent- en mantissabits blijven behouden. De schaalcorrecties zijn vaste
offsets, geen geleerde parameters. De bronschaal wordt uit de actuele
gewichten bepaald. Het bestaande beleid blijft begrenzing tot exponenten
−127…+127, canonieke schaal 1 bij uitsluitend nulmagnitudes in het doelblok,
behoud van signed zero en positieve nul als padding.

## Model en numerieke training

- CNN-8 `svhnq`, expand=2, 132.954 trainbare parameters.
- Gedeelde FP32-mastergewichten, FP32-gradiënten en Adam-momenten.
- Oorspronkelijke voorbewerking:
  `G(W)=tanh(W)/max(abs(tanh(W)))*mean(abs(W)).detach()`, met nulguard.
- Zes MX-convoluties: `layers.3`, `.6`, `.10`, `.13`, `.16`, `.20`.
- Blokken van 32 binnen elk uitvoerkanaal over de afgevlakte invoer- en
  kernelassen; schaalformaat E8M0.
- Directe bronquantisatie behoudt nearest ties-to-even, eindige saturatie,
  lokale MX-subnormalen en het bestaande FP32-subnormalenbeleid.
- Eén identity-STE over de volledige bronquantisatie en conversieroute;
  de oorspronkelijke afgeleide van `G(W)` blijft behouden.
- Activaties A32; geen AMP, compile of native MX-kernels.
- Vijf formaatspecifieke BN-banken per BN-laag. Oorspronkelijke toewijzing:
  E4M3←8, E5M2←1, E2M3←32, E3M2←2, E2M1←4.
- Alle vijf BN-banken zijn per trainingsminibatch eenmaal actief.

## Gezamenlijke loss

| Formaat | Trainingsdoel | Lossgewicht |
|---|---|---:|
| E4M3 | Harde cross-entropy met echte labels | 1 |
| E5M2 | Harde cross-entropy met echte labels | 1 |
| E2M3 | Zachte cross-entropy met losgekoppelde E4M3-kansen | 1 |
| E3M2 | Zachte cross-entropy met losgekoppelde E5M2-kansen, in beide armen | 1 |
| E2M1 | Zachte cross-entropy met ½ E2M3-kansen + ½ E3M2-kansen | 1 |

Temperatuur is 1. De E2M1-mix wordt na softmax gevormd en van de
teachergraphs losgekoppeld. Teachers zijn andere modi van hetzelfde
meelerende model. Er is geen extra FP32-teacher of extra harde studentloss.

Elke minibatch heeft één `zero_grad`, vijf opeenvolgende forward/backward-
passes in volgorde E4M3, E5M2, E2M3, E3M2, E2M1 en één Adam-update met de
som van de gradiënten. Er wordt niet door vijf gedeeld. Testvolgorde:
E2M1, E2M3, E3M2, E4M3, E5M2. Gelijke lossgewichten impliceren geen gelijke
gradiëntnormen.

## Data en learningrate

SVHN train bevat 73.257 beelden; de officiële testset bevat 26.032 beelden.
Geen extra-split of afzonderlijke validatiesplit. De transformaties blijven
Resize40, ToTensor en Normalize met 0,5/0,5. Training wordt geschud, de
testset staat in vaste volgorde. Batchgrootte 128, workers 0,
pin_memory=True en drop_last=False. Elk train-epoch heeft 573 minibatches;
een complete arm heeft 57.300 Adam-updates.

Adam gebruikt weight decay 0. De learningrateplanning is:

| Epochs | Learningrate |
|---|---:|
| 1–50 | 0,001 |
| 51–75 | 0,0001 |
| 76–90 | 0,00001 |
| 91–100 | 0,000001 |

De scheduler stapt na elk volledig train/test-epoch. De runner controleert
de werkelijk gebruikte learningrate en de schedulerteller. Deze planning
komt overeen met mijlpalen 50/75/90 en factor 0,1.

## Initialisatie, pauze en hervatten

Een nieuwe arm gebruikt seed 20261009 en laadt geen getraind model.
Pilotcheckpoints kunnen niet als startpunt dienen. Het oorspronkelijke
backendbeleid blijft `cudnn.benchmark=True`, zonder TF32-override.
De vaste seed garandeert geen bitidentieke CUDA-berekeningen.

Een arm kan na een volledig epoch worden gepauzeerd via een expliciete
stopgrens of een eerste Ctrl+C. Een tweede Ctrl+C breekt onmiddellijk af.
Een gepauzeerde arm is nog geen complete honderd-epochproef; zij krijgt
`STOPPED_AT_EPOCH_BOUNDARY` en globale FAIL met een expliciet hervatcommando.

Hervatten accepteert uitsluitend checkpoints van deze pakketversie en
dezelfde arm op epochs 1–99, met overeenkomende configuratie, omgeving,
data en broncode. Model, optimizer, scheduler en RNG-toestanden worden
teruggezet. Eerder bewijs wordt gecontroleerd en naar een nieuwe runmap
gekopieerd. De oorspronkelijke bestanden blijven behouden. De initiële
staatidentiteit van de oorspronkelijke verse run blijft in de geschiedenis
staan; hervatten creëert geen nieuwe experimentele initialisatie.

## Controles en vastlegging

`check` voert de bestaande onafhankelijke numerieke conversietests en de
synthetische QAT-tests van beide armen uit. Hierbij wordt geen SVHN-accuracy
gemeten. De laatste terminalregel is `GLOBAAL RESULTAAT: PASS` of `FAIL`.

Iedere arm bewaart per epoch metrics, minibatchlogs, volledige samplevolgorde,
top1-testvoorspellingen, BN- en Adamcontroles, gewichtswijzigingen en een
checkpoint. Een epoch komt pas in de bevestigde geschiedenis nadat zijn
checkpoint atomair is opgeslagen. De compacte eindexports bevatten de
werkelijke route-afgeleide MX-gewichten en auxiliaire toestand, zonder
verborgen MX-mastergewichten. Gewichten en synthetische logits van de
reconstructie worden gecontroleerd.

## Latere vergelijking van A en B

`compare` start geen training. Automatische selectie vereist precies één
geldige voltooide A-run en één geldige voltooide B-run. Bij meerdere
kandidaten zijn expliciete paden nodig; er is geen selectie op datum of
accuracy. De vergelijking controleert onder meer armidentiteit, eindepoch,
initialisatie, initiële en per-epoch-RNG, routes, loss/teacherprotocol,
omgeving, uitvoeringsinstellingen, data, broncode, volledige volgorden,
metrics en learningrateplanning.

De historische directe honderd-epochgegevens staan ongewijzigd in
`reference_direct100/`. Herkomst en bestandshashes staan in het bijbehorende
`REFERENCE_MANIFEST.json`. Verschillen met die historische context worden
afzonderlijk gerapporteerd; zij vervangen de strikte A/B-controles niet.

De nieuwe vergelijkingsmap bevat een compacte kopie van de nodige analyse-
en eindcheckpointbestanden. Volledige oudere checkpoints en minibatchlogs
blijven in de oorspronkelijke armrunmappen. De bron- en omissielijsten met
hashes maken de scope expliciet. De compacte vergelijkingsbundel vervangt
het volledige ruwe archief niet.

## Analyse en beperkingen

De notebook herberekent accuracy uit tellingen. Een afzonderlijke complete
arm kan op epoch 100 met direct worden vergeleken; een A/B-vergelijking
vereist beide complete armen en alle controles. Gedeeltelijke of mislukte
runs behouden hun beschikbare curves, zonder gefabriceerd eindpunt.
Afgeleide tabellen en figuren worden optioneel in een nieuwe map opgeslagen.

A tegenover B onderzoekt de E3M2-route. Omdat alle modi mastergewichten
delen en E3M2 ook aan het E2M1-teacherdoel bijdraagt, kan de routekeuze elk
formaat beïnvloeden. De vergelijking met direct verandert meerdere
conversies tegelijk. Eén seed geeft geen onzekerheidsschatting over
herhaalde trainingen. Herhaald bekijken van testcurves en keuzes voor
later onderzoek blijven verkennend. De gemeten software-emulatietijd is
geen hardware-, energie- of native-MX-doorvoermeting.
