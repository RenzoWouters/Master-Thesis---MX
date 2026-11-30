# Protocol — vijf MX-formaten, numerieke en post-hoctruncatieproef

## Doel en onderzoeksstatus

Deze verkennende proef onderzoekt vaste bitselectie met vaste
shared-scalecorrecties op het bestaande vijf-formaatmodel. Het primaire
checkpoint is vooraf vastgelegd: epoch 100 van de gezamenlijke directe
E4M3/E5M2/E2M3/E3M2/E2M1-training. Er wordt geen beste epoch geselecteerd,
geen training gestart en geen BatchNorm-herkalibratie uitgevoerd.

De proef heeft twee onderdelen: een numerieke controle van alle voorgestelde
omzettingen en een volledige post-hocevaluatie op SVHN. Een technische PASS
betekent correcte uitvoering van dit protocol; zij vereist geen minimale
accuracy en bewijst geen superioriteit van een truncatieroute.

## Bronnen en identiteit

De oorspronkelijke gebruikersbundel is `feedback_bundle(20261115-171901).zip`,
SHA-256 `d63128653faee068782843de6c49e1e8f3f43bb6ad39830a139def5b23be2e6a`.
De bronrun is `20261115_145222_257259_train` uit
`mx_weights_five_direct_reference100_v1`. De geselecteerde originele bestanden
staan byte-identiek onder `source_inputs/`. `SOURCE_INPUTS.json` identificeert
de bronbundel, run, epoch en hashes van alle opgenomen bronbestanden.

De oorspronkelijke codebasis is `mx_weights_five_direct_reference100_v1.zip`,
SHA-256 `54d453070e889a1f25ff0aceaed10f858b8f79df8a06a85727547d5a9dc54827`.
De bestaande MX-codecs, formaatselectie en auteurscode worden hergebruikt.
`REUSE_MANIFEST.json` legt byte-identiek hergebruik vast. De eerdere protocol-
en runnerbestanden staan onder `provenance/`. De ingesloten auteurscode uit
Any-Precision-DNNs blijft de bron voor CNN-8 en de SVHN-transforms.

De externe formaatdefinities komen uit OCP, *Microscaling Formats (MX)
Specification*, versie 1.0, september 2023: FP8 op p. 11, FP6 op p. 12, FP4
op pp. 12–13 en E8M0 op p. 14. Gedetailleerde algoritmen voor de blokschaal
vallen volgens de scope op p. 7 buiten die specificatie:

https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf

De hieronder gekozen routes, schaalcorrecties en evaluatieopzet zijn
projectkeuzes. Zij worden niet als voorgeschreven standaardconversies
gepresenteerd.

## Vast model en directe controles

De bron is de Any-Precision CNN-8 (`svhnq`, expand=2), met 132.954 parameters,
A32-activaties en blokgrootte 32. MX betreft dezelfde zes convolutielagen als
in de directe training. Eerste convolutie, laatste lineaire laag en overige
FP32-toestand behouden hun oorspronkelijke beleid.

De oorspronkelijke gewichtsvoorbewerking blijft:

`G(W) = tanh(W) / max(abs(tanh(W))) * mean(abs(W)).detach()`

met de bestaande nulguard. De vijf originele directe exports worden
gecontroleerd tegen rechtstreekse kwantisatie van dit vaste checkpoint.
De FP32-mastergewichten worden gebruikt voor deze broncontrole en voor
numerieke foutmetingen. Iedere truncatiestap gebruikt uitsluitend de codes
en schaal van haar onmiddellijke MX-bron; zij herkwantiseert niet uit W of G(W).

Alle inferentiemodellen staan in evaluatiemodus. Gradiënten zijn uitgeschakeld,
Dropout is inactief en BatchNorm-statistieken blijven vast. Het **doelformaat**
bepaalt de BatchNorm-bank. Bijvoorbeeld: E4M3 → E3M2 gebruikt de bestaande
E3M2-bank, net als de directe E3M2-referentie. De routes voeren alleen
opeenvolgende gewichtsconversies uit; zij zijn geen keten van netwerkforwards.

## Exacte bitselectie

Bij het verwijderen van exponentbits blijven steeds de hoogste exponentbits
behouden. Bij het verwijderen van mantissabits blijven steeds de hoogste
mantissabits behouden. Het tekenbit blijft behouden.

| Bron → doel | Exponentveld | Mantissaveld | Offset van schaalexponent |
|---|---|---|---:|
| E4M3 → E2M3 | Hoogste 2 van 4 bits | Alle 3 bits | +6 |
| E2M3 → E2M1 | Alle 2 bits | Hoogste 1 van 3 bits | +0 |
| E5M2 → E3M2 | Hoogste 3 van 5 bits | Alle 2 bits | +11 |
| E4M3 → E3M2 | Hoogste 3 van 4 bits | Hoogste 2 van 3 bits | +4 |
| E3M2 → E2M1 | Hoogste 2 van 3 bits | Hoogste 1 van 2 bits | +2 |

De gedecodeerde doelwaarde volgt volledig uit de doelcode en doelschaal.
Er is geen extra waardeafhankelijke exponentcorrectie, afronding, mantissacarry
of correctie op basis van het oorspronkelijke FP32-getal. Wanneer een normale
bron door bitselectie een doel-subnormal wordt, geldt de subnormaldefinitie
van het doelformaat. Een eventueel verdwenen impliciete leidende 1 wordt niet
hersteld. De numerieke proef controleert deze gevallen expliciet.

De eindige-bronrestricties van de bestaande codecs blijven gelden. E4M3-
NaN-codes en E5M2-Inf/NaN-codes worden geweigerd. De E3M2-, E2M3- en
E2M1-elementcodes zijn eindig. Getekende nul blijft in het element bewaard.

## Shared scale en randgevallen

Het huidige projectschaalbeleid voor een niet-nulblok is:

`s_f = floor(log2(amax)) - emax_f`, begrensd tot `[-127,127]`.

Hierin is de schaal `2**s_f` en zijn de maximale lokale exponenten:
E4M3 8, E5M2 15, E2M3 2, E3M2 4 en E2M1 2. Voor niet-nulblokken zonder
begrenzing volgt daarom `s_doel = s_bron + emax_bron - emax_doel`.
Dit geeft factoren ×64, ×1, ×2048, ×16 en ×4 voor de vijf routes.

De implementatie past de vaste offset toe op de bestaande bronschaalcode.
Zij berekent geen nieuwe blokmaximumwaarde uit FP32-gewichten of uit
gedecodeerde brongewichten. De gecorrigeerde exponent wordt begrensd tot het
eindige E8M0-bereik `[-127,127]`; schaalbegrenzing wordt geteld. Een doelblok
waarvan alle elementmagnitudes nul zijn, krijgt de canonieke schaal 1
(exponent 0). Nulcanonicalisatie wordt afzonderlijk geteld.

Deze regels gelden op iedere stap van een keten. De totale vaste offset is
een routekenmerk, terwijl de daadwerkelijk opgeslagen schaal bij grens- en
nulgevallen door het expliciete beleid wordt bepaald. De schaalcorrectie
herstelt de schaalorde, niet de informatie uit de verwijderde exponentbits.

Alle E8M0-exponenten worden numeriek onderzocht. Bij zeer grote schaalwaarden
kan een mathematisch eindige MX-waarde buiten het eindige FP32-bereik vallen.
De volledige codecontrole gebruikt daarom ook een onafhankelijke exacte
waardevoorstelling. Zulke kunstmatige grensgevallen worden onderscheiden
van de werkelijke modelgewichten; de modeluitvoering vereist eindige
gedecodeerde gewichten en logits.

## Dertien inferentievarianten

De vijf directe controles zijn `direct_E4M3`, `direct_E5M2`, `direct_E2M3`,
`direct_E3M2` en `direct_E2M1`. Iedere controle reconstrueert de originele
directe export met de bijbehorende doel-BatchNorm-bank.

De vijf afzonderlijke omzettingen zijn:

1. `single_E4M3_E2M3`;
2. `single_E2M3_E2M1`;
3. `single_E5M2_E3M2`;
4. `single_E4M3_E3M2`;
5. `single_E3M2_E2M1`.

Iedere afzonderlijke omzetting begint bij de oorspronkelijke directe export
van het genoemde bronformaat. De volgende drie varianten gebruiken de
werkelijke opeenvolging van twee conversies:

| Variant | Keten | Totale offset | Totale factor |
|---|---|---:|---:|
| `chain_E4M3_E2M3_E2M1` | E4M3 → E2M3 → E2M1 | +6 | ×64 |
| `chain_E4M3_E3M2_E2M1` | E4M3 → E3M2 → E2M1 | +6 | ×64 |
| `chain_E5M2_E3M2_E2M1` | E5M2 → E3M2 → E2M1 | +13 | ×8192 |

De twee E4M3-ketens behouden uiteindelijk exact dezelfde bronbits. Met het
vastgelegde begrenzings- en nulbeleid horen de eindcodes, schalen en gewichten
gelijk te zijn. Beide routes worden toch afzonderlijk opgebouwd en op de
volledige testset uitgevoerd. De controle vergelijkt hun outputs; de
resultaten blijven als twee herkenbare rijen zichtbaar. Het zijn geen
onafhankelijke herhalingen.

## Numerieke controles en gewichtsdiagnostiek

De technische check doorloopt de geldige broncodes en schaalexponenten met
een onafhankelijke referentie voor de bitselectie en getalswaarde. Zij
controleert randgevallen, broninvariantie, opslag/reconstructie en de gelijkheid
van de twee E4M3-ketens. Een mislukte numerieke controle stopt de proef.

Op de werkelijke modelgewichten worden per variant en laag de afwijkingen
tegenover drie duidelijk benoemde referenties gemeten: de gedecodeerde
oorspronkelijke bron, de directe doelgewichten en G(W). De tabel onderscheidt
MAE, RMSE, genormaliseerde kwadratische fout en maximale absolute afwijking,
naast nulpercentages en code-/schaalverschillen. Een afwijking is geen
accuracyvoorspeller op zichzelf. Schaalbegrenzing en nulcanonicalisatie worden
per conversiestap gerapporteerd.

## Data en post-hocevaluatie

De proef leest uitsluitend de officiële SVHN-testsplit, 26.032 beelden.
De trainingssplit en extra-split worden niet geëvalueerd. Het bestaande
testbestand wordt op identiteit gecontroleerd en niet overschreven.
Er is geen automatische download. De datasetlocatie kan met `--data-root`
worden opgegeven.

De transforms blijven Resize(40), ToTensor en Normalize(mean=std=0,5), zoals
in de originele training. Batch 128, workers 0, geen shuffle en geen
drop-last. Alle varianten zien dezelfde beelden en labels. Sample-indices
maken de dekking controleerbaar. Het backendbeleid blijft bij de bestaande
PyTorch/CUDA-omgeving; de uitvoering is een numerieke emulator met
FP32-convoluties, geen native MX-kernel.

Iedere variant heeft afzonderlijke metingen en opgeslagen voorspellingen.
De vijf directe controles worden gecontroleerd tegen de originele
epoch-100-top-1-uitvoer. Bij een afwijking blijft de diagnostiek bewaard en
wordt geen gevalideerd volledig resultaat gepubliceerd. Het verslag maakt
de afwijking zichtbaar; er wordt geen tolerantie op het aantal correcte
beelden gebruikt om haar te verbergen.

Modelparameters en buffers worden op invariantie gecontroleerd. De twee
E4M3-ketens moeten overeenstemmende logits en voorspellingen hebben.
Niet-eindige outputs of onvolledige datadekking zijn technische fouten.
Iedere top-1-score is `100 * correct1 / n`. Het verschil in procentpunten
wordt uitsluitend met `direct_<doelformaat>` berekend.

## Rapportage, notebook en bronbehoud

Iedere opdracht schrijft naar een nieuwe resultaatmap en eindigt in de
terminal met `GLOBAAL RESULTAAT: PASS` of `GLOBAAL RESULTAAT: FAIL`.
`check` heeft uitsluitend technische resultaten. `evaluate` krijgt alleen
een volledige uitkomst na alle 26.032 beelden en alle dertien varianten,
met geslaagde bron-, route- en invariantiecontroles.

De notebook gebruikt alleen de nieuwe meetbestanden voor post-hocscores.
Zij controleert varianten, routes, tellingen, percentages en verschillen
ten opzichte van de directe doelreferentie. De oorspronkelijke bronmetingen
staan afzonderlijk in `reference_data/` en worden op hash gecontroleerd.
Onvolledige of mislukte evaluaties worden als diagnostiek getoond, zonder
primaire accuracyfiguur. De geleverde template bevat lege uitvoercellen.

De figuur bevat afzonderlijke panelen voor E2M3, E3M2 en E2M1, met methoden
op de categorische as, ronde markers en percentages. Beide E4M3-ketens
blijven afzonderlijke rijen. Optionele figuurexport maakt een nieuwe map.
Waarschuwingen, fouten en ontbrekende resultaten blijven zichtbaar.

Opslagcijfers beschrijven elementbits inclusief padding, E8M0-schalen en
auxiliaire tensors. Ze sluiten `.pt`-containeroverhead uit en betekenen niet
dat dertien modelkopieën in hardware moeten worden opgeslagen. Als beide
8-bitbronrepresentaties worden bewaard, moeten beide in de opslagkosten
worden meegeteld. Er wordt geen hardware-oppervlakte, energie of versnelling
afgeleid uit deze softwarelooptijden.

## Grenzen van de conclusie

De proef is verkennend en gebruikt één bestaand direct getraind model.
Een post-hocverschil combineert de gewijzigde gewichtsrepresentatie met de
gevoeligheid van de bestaande gewichten en vaste doel-BatchNorm. Het is geen
bewijs voor de beste route na truncatiebewuste training en omvat geen
variatie over meerdere seeds.

De bestaande E4M3-afleiding blijft voorlopig de primaire E2M1-route. De
E5M2-afleiding is een verkennend alternatief. De toekomstige vijf-epochproef
met truncatie tijdens training moet afzonderlijk worden opgezet met
vooraf vastgelegde routes en verder dezelfde trainingsinstellingen.
