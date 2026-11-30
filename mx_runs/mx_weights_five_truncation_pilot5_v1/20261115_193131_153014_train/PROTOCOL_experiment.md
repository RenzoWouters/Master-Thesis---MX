# Protocol — gepaarde truncatiepilot met vijf MX-formaten

## Onderzoeksvraag en status

Dit is een vooraf vastgelegde **verkennende vijf-epochvergelijking**, geen
volledige honderd-epochstudie. Zij test of gezamenlijke training vanaf nul
zich kan aanpassen aan de al numeriek gecontroleerde truncatieroutes, en
vergelijkt twee bronroutes voor E3M2.

De eigen post-hocmetingen uit de vorige proef motiveren deze training.
Zij worden niet als trainingresultaten of als passende vijf-epochreferentie
gebruikt. De huidige primaire referentie is de eerder uitgevoerde directe
vijfformaatpilot met vijf epochs. De oorspronkelijke brongegevens, run-id
en hashes staan in `reference_direct5/REFERENCE_MANIFEST.json`.

## Twee afzonderlijke armen

| Doelformaat | Arm A | Arm B | Schaalexponent-offset |
|---|---|---|---:|
| E4M3 | Rechtstreeks uit `G(W)` | Rechtstreeks uit `G(W)` | Directe schaalbepaling |
| E5M2 | Rechtstreeks uit `G(W)` | Rechtstreeks uit `G(W)` | Directe schaalbepaling |
| E2M3 | E4M3 → E2M3 | E4M3 → E2M3 | +6 |
| E3M2 | E4M3 → E3M2 | E5M2 → E3M2 | A: +4; B: +11 |
| E2M1 | E4M3 → E2M3 → E2M1 | E4M3 → E2M3 → E2M1 | +6 +0 |

Alleen de E3M2-route verschilt. Het E2M1-doel wordt eenmaal geëvalueerd en
draagt eenmaal aan de totale loss bij. De andere E4M3-keten naar E2M1
behoudt dezelfde bronbits in de bewezen numerieke conversie, maar vormt
hier geen afzonderlijke loss of extra trainingsarm. De volledige
E5M2-keten naar E2M1 maakt geen deel uit van deze trainingsvergelijking.

De vaste schaaloffsets gebruiken het bestaande finite E8M0-beleid:
begrenzing tot de exponenten −127 tot en met +127 en canonieke schaal 1
voor een doelblok met uitsluitend nulmagnitudes. Tekens en signed zero
blijven volgens de bestaande codeconversie behouden. Positieve nul vult
onvolledige blokken aan. Er wordt geen nieuwe schaalparameter geleerd.

## Model en quantisatie

- `svhnq`, expand=2, CNN-8, 132.954 trainbare parameters.
- Gedeelde FP32-mastergewichten; FP32-gradiënten en Adam-momenten.
- Ongewijzigde voorbewerking:
  `G(W) = tanh(W) / max(abs(tanh(W))) * mean(abs(W)).detach()`, met nulguard.
- Zes MX-convoluties: `layers.3`, `.6`, `.10`, `.13`, `.16`, `.20`.
- MX-blokken van 32 binnen ieder uitvoerkanaal over de afgevlakte
  invoerkanaal- en kernassen; shared scale in E8M0.
- Directe bronquantisatie met de bestaande codec: nearest, ties-to-even,
  eindige saturatie, lokale MX-subnormalen en hetzelfde beleid voor
  scalaire FP32-subnormalen.
- Truncatie gebruikt uitsluitend broncodes en hun opgeslagen shared scale.
  De hoogste resterende exponent- en mantissabits blijven behouden.
  Er wordt niet opnieuw rechtstreeks naar het doelformaat gekwantiseerd.
- Eén identity-STE over de gehele quantisatie- en conversieroute; de
  oorspronkelijke afgeleide van `G(W)` blijft behouden.
- Activaties A32, geen AMP, geen native MX-kernels of hardwareclaim.
- Vijf formaatspecifieke BN-banken in lagen `.4`, `.7`, `.11`, `.14`, `.17`.
  De originele banktoewijzing blijft E4M3←8, E5M2←1, E2M3←32, E3M2←2,
  E2M1←4. Alle vijf banken zijn per trainingsminibatch eenmaal actief.

## Loss en optimalisatie

| Formaat | Trainingsdoel | Lossgewicht |
|---|---|---:|
| E4M3 | Harde cross-entropy met echte labels | 1 |
| E5M2 | Harde cross-entropy met echte labels | 1 |
| E2M3 | Zachte cross-entropy met losgekoppelde E4M3-kansen | 1 |
| E3M2 | Zachte cross-entropy met losgekoppelde E5M2-kansen, in beide armen | 1 |
| E2M1 | Zachte cross-entropy met ½ E2M3-kansen + ½ E3M2-kansen | 1 |

Temperatuur is 1. Het gemiddelde voor E2M1 wordt na softmax genomen en
losgekoppeld van beide teachergraphs. De teacher is een andere modus van
hetzelfde meelerende model. Er is geen extra FP32-teacher en er zijn geen
extra harde studentlosses. Gelijke losscoëfficiënten betekenen niet dat
de gradiëntnormen van alle modi gelijk zijn.

Elke minibatch heeft één `zero_grad`, vervolgens vijf opeenvolgende
forward/backward-passes in de volgorde E4M3, E5M2, E2M3, E3M2, E2M1, en
één Adam-update met de som van de gradiënten. Er wordt niet door vijf
gedeeld. De testvolgorde is E2M1, E2M3, E3M2, E4M3, E5M2.

Adam: learningrate 0,001, weight decay 0. De referentiemijlpalen zijn
50/75/90 met factor 0,1; de pilot gebruikt in alle vijf epochs lr 0,001.
Batchgrootte 128, workers 0, pin_memory=True, drop_last=False. Dit geeft
573 minibatches per train-epoch en 2.865 optimizerupdates per arm.

## Data, initialisatie en koppeling

SVHN train: 73.257 beelden; officiële testset: 26.032 beelden. Geen extra-
split en geen afzonderlijke validatiesplit. De brontransformaties blijven
Resize40, ToTensor en Normalize met 0,5/0,5. Training wordt geschud;
de testset wordt in vaste volgorde geëvalueerd.

A en B draaien achtereenvolgens in afzonderlijke processen. Beide
beginnen vanaf nul met seed 20261009. Er wordt geen eerder checkpoint
geladen. De runner controleert dat de initiële modelstaat, RNG-toestand,
software- en hardwareomgeving, uitvoeringsinstellingen, data, transformaties,
upstreambron en train-/testvolgorde overeenkomen. RNG-toestanden op
epochgrenzen worden eveneens vergeleken. Het protocol mag tussen A en B
uitsluitend verschillen in armidentiteit en E3M2-bronroute.

Het bestaande backendbeleid blijft `cudnn.benchmark=True`, zonder
AMP/compile of TF32-override. De vaste seed garandeert daarom geen
bitidentieke CUDA-uitvoering. Koppelingscontroles van A en B maken de
historische directe pilot niet alsnog een gelijktijdige derde arm.

## Eindpunten, controles en fouten

Het primaire eindpunt is **epoch 5**, voor elk van de vijf formaten.
Er is geen selectie van een beste testepoch. De primaire vergelijking
vereist beide voltooide, opgeslagen en technisch geslaagde armen en alle
koppelingscontroles. Een export- of rapportagefout kan dus een globale
FAIL geven hoewel er reeds accuracywaarden beschikbaar zijn. Gedeeltelijke
metingen worden bewaard en in de notebook herkenbaar getoond.

`check` gebruikt synthetische invoer en de onafhankelijke numerieke
controle van de bestaande conversies. Hij verifieert onder meer beide
routes, straight-through-gradiënten, joint-lossdoelen, updates, BN en de
reconstructie van compacte exports. Deze check meet geen SVHN-accuracy.
De laatste terminalregel is altijd `GLOBAAL RESULTAAT: PASS` of `FAIL`.

Elke arm bewaart per epoch meetrijen, minibatchlogs, samplevolgorden,
testvoorspellingen, BN-/Adamcontroles en gewichtswijzigingen. Een epoch
wordt pas in de bevestigde geschiedenis opgenomen na geslaagde atomaire
checkpointopslag. Iedere opdracht schrijft in een nieuwe map. Dit pakket
biedt geen hervat-CLI; checkpoints blijven beschikbaar als controlebewijs.

De compacte exports bevatten werkelijk via de afgesproken route gemaakte
MX-gewichten en de auxiliaire toestand. Zij bevatten geen verborgen
FP32-mastergewichten voor de MX-lagen. Exportvalidatie controleert de
gereconstrueerde gewichten en synthetische logits; een volledige testset-
evaluatie vanaf elk compact exportbestand is niet het trainings-eindpunt.

## Analyse en beperkingen

De notebook herberekent accuracy uit de aantallen en vergelijkt A en B
met de historische **directe vijf-epochpilot**, niet met een honderd-
epochmodel. Zij rapporteert ook A−direct, B−direct en B−A in procentpunten.
De vergelijking met direct verandert meerdere gewichtsconversies tegelijk;
alleen A versus B isoleert de keuze van de E3M2-route.

Omdat alle modi mastergewichten delen en E3M2 ook aan de E2M1-teacher
bijdraagt, kan de routekeuze gevolgen hebben voor elk doelformaat.
Een gelijk routevoorschrift voor een ander formaat garandeert geen
gelijk getrainde waarden tussen beide armen.

Dit is één verkennend paar met één seed. Het levert geen onzekerheids-
schatting over trainingsherhalingen en nog geen conclusie over accuracy
na honderd epochs. Veelvuldige testmeting dient hier het vooraf afgesproken
leerverloop; keuzes voor vervolgonderzoek zijn verkennend. De proef meet
software-emulatietijd, geen native hardwarekosten, throughput of energie.

De ongewijzigd hergebruikte code en bronbestanden staan in
`REUSE_MANIFEST.json`, `SOURCE_MANIFEST.json` en `provenance/`. De
nieuwe pakketintegriteit staat in `PACKAGE_SHA256.json`. De feedbackbundel
bevat haar eigen bestandshashes. Ruwe historische gegevens worden niet
gewijzigd; afgeleide figuren en tabellen krijgen een nieuwe analysemap.
