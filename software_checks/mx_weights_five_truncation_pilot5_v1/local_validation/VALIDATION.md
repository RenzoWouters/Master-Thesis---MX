# Lokale validatie van de gepaarde vijf-epochproef

## Reikwijdte

De lokale validaties zijn uitgevoerd op CPU met Python 3.12 en PyTorch
2.10.0+cpu. Zij openen geen SVHN-beelden en leveren geen nieuwe
onderzoeksaccuracy op. De echte gebruikersproef blijft de bestaande
Python 3.13/CUDA-omgeving gebruiken. Windows/CUDA-uitvoering en volledige
SVHN-training zijn hier niet uitgevoerd.

De onderstaande rapporten behoren bij deze pakketversie. De synthetische
fixtures staan buiten het pakket; hun scores worden niet als SVHN-resultaat
meegeleverd. De publieke `check` voert de numerieke en synthetische
QAT-controles opnieuw uit op het door de gebruiker geselecteerde apparaat.

## Uitkomsten

| Controle | Uitkomst | Bewijsbestand |
|---|---|---|
| Uitputtende code-/schaalconversie tegen onafhankelijke bitstring- en rationale referentie | PASS | `numeric_cpu_report.json` |
| Beide QAT-routes, identity-STE en oorspronkelijke afgeleide van `G(W)` | PASS | `adapter_cpu_report.json` |
| Onafhankelijke handmatige distillatie-/Adamstap versus productiestap | PASS | `adapter_cpu_report.json` |
| Twee verse interpreters, ieder vijf volledige synthetische epochs | PASS | `runner_cpu_report.json` |
| Initialisatie, RNG, data-order, protocol en exports van A/B | PASS | `runner_cpu_report.json` |
| Gesimuleerde fout bij checkpointopslag van epoch 5 | Verwachte fout correct afgehandeld | `runner_cpu_report.json` |
| Onafhankelijke nacontrole van opgeslagen synthetische voorspellingen en artifacthashes | PASS | `independent_evidence_audit.json` |
| Notebook: volledige, onvolledige, mislukte en inconsistente resultaten | PASS | `notebook_validation_report.json` |
| Publieke CLI-check, feedbackbundel en laatste globale PASS-regel | PASS | `cli_integration_report.json` |
| Ontbrekende afhankelijkheden en afgewezen CPU-training | Verwachte FAIL correct gerapporteerd | `cli_integration_report.json` |

### Numeriek en QAT

De ongewijzigde numerieke tests controleren 225.420 combinaties van eindige
broncodes en geldige E8M0-schalen over de vijf conversiestappen. Zij
controleren daarnaast alle drie de eerder onderzochte ketens, begrenzing,
nulblokken, signed zero, padding, packing en expliciete afwijzing van
ongeldige invoer of niet eindig decodeerbare FP32-waarden.

De nieuwe adaptertests bevestigen dat alleen de E3M2-route tussen A en B
verschilt bij dezelfde mastergewichten. Lagere formaten worden niet opnieuw
uit FP32 geëncodeerd. De volledige route heeft één identity-STE; de
oorspronkelijke `G(W)`-afgeleide blijft actief. Twee optimizerstappen per arm
zijn vergeleken met een onafhankelijk uitgeschreven trainingsdoel. De
CPU-gradiënten, bijgewerkte modeltoestand en Adam-momenten waren exact
gelijk. De tests controleren vijf passes, één update, losgekoppelde teachers,
de E2M1-kansenmix, BN-tellers en alle tien exportreconstructies.

Negen centrale functies voor loss, training, evaluatie en registratie zijn
AST-identiek aan de directe vijf-epochpilot. Vijftien bronbestanden zijn
byte-identiek hergebruikt; hun hashes staan in `REUSE_MANIFEST.json`.

### Volledige synthetische runner

De runnerfixture gebruikt het echte CNN-8 met vier synthetische trainbeelden,
drie synthetische testbeelden en batchgrootte twee. Elke arm doorloopt vijf
epochs en tien Adam-updates in een eigen interpreter. De twee armen hebben
dezelfde initiële modelstaat en RNG-staat, gelijke RNG-toestanden op alle
epochgrenzen en dezelfde volledige train-/testvolgorden. De uiteindelijke
gewichten verschillen werkelijk tussen A en B.

Alle tien exports zijn gecontroleerd. De onafhankelijke nacontrole herrekent
75 opgeslagen synthetische testvoorspellingen per arm en verifieert veertig
epochbestanden per arm tegen hun hashes. Een eerste nacontrole nam per
vergissing de grootte van een oudere fixture over en stopte op die
controle. De definitieve nacontrole leest de werkelijke opgeslagen
fixtureconfiguratie; geen experimentele data is aangepast.

Een gesimuleerde opslagfout bij het vijfde checkpoint bevestigt dat slechts
vier epochs als voltooid worden gerapporteerd, terwijl de ruwe uitvoer van
epoch vijf behouden blijft. Een onderbroken echte gepaarde run wordt niet
als geslaagd voorgesteld; deze pilot biedt geen hervat-CLI.

### Rapportage en pakket

De notebook rekent percentageverschillen onafhankelijk na en blokkeert het
primaire eindpunt bij mislukte of ontbrekende armen, ontbrekende epochs,
foutieve koppelingscontroles of inconsistente metingen. De historische
directe vijf-epochreferentie blijft ongewijzigd. De endpointfiguur is visueel
gecontroleerd: afzonderlijke formaatpanelen, een categorieas, ronde markers
en percentages.

De integrale publieke CLI-check is daadwerkelijk uitgevoerd op CPU. Het
feedbackarchief is gecontroleerd op CRC, volledig bestandsoverzicht en alle
SHA-256-hashes. Een check zonder geïnstalleerde afhankelijkheden produceert
een leesbaar hoofdrapport en feedbackbundel met de laatste terminalregel
`GLOBAAL RESULTAAT: FAIL`. Een poging om via de interne CPU-checkoptie te
trainen wordt afgewezen voordat een trainingsmap wordt gemaakt.

De definitieve verpakking voegt deze validatiedocumentatie en de volledige
pakketmanifesten toe. Er zijn na de geslaagde integrale CLI-check geen
wijzigingen aan de uitvoerbare proefcode gemaakt. Een technische PASS doet
geen uitspraak over de nog te meten SVHN-accuracy of hardwarekosten.
