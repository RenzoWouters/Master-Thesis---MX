# Uitgevoerde controles vóór levering

Datum: 1 december 2026. Runtime: Python 3.12.14, PyTorch 2.10.0+cpu en
torchvision 0.25.0+cpu op Linux. Dit zijn technische controles, geen uitkomsten
van de diagnose op het getrainde onderzoekscheckpoint.

## Twaalf gerichte tests

Alle twaalf tests slagen met:

```text
python -m unittest discover -s tests -v
```

Ze controleren de exacte W- en G(W)-routes zonder MX-encoding, behoud van de
E4M3-numeriek, ongewijzigde modeltoestand tijdens evaluatie, uitsluitend toegestane
BN-bufferwijzigingen tijdens kalibratie, bevroren parameters, verse onafhankelijke
modelkopieën, selectie uit de trainingssplit zonder augmentatie en veilig
checkpointladen met checksumcontrole. Een onafhankelijke test met batches 2/2/1
bevestigt de correcte sampleweging van de kleinere laatste batch.

## Volledige ResNet-18

De vijf routes zijn op de volledige modelarchitectuur uitgevoerd met drie
synthetische 64×64-beelden op CPU. E4M3 en raw FP32 kwamen overeen met de
oorspronkelijke pilot-evaluator. Voor iedere route zijn twintig BN-laagprobes
en correcte voorbeeldtellingen verkregen. Bij beide gekalibreerde varianten
bleven veranderingen beperkt tot de zestig toegestane BN-buffers. De geladen
bronstate en het synthetische checkpointbestand bleven ongewijzigd. Een verkeerd
checkpoint-epoch werd geweigerd.

## Data en uitvoerketen

De beschikbare officiële Tiny ImageNet-kopie is opnieuw geïndexeerd: 100.000
trainbeelden en 10.000 validatiebeelden. De indexdigest komt overeen met die
van de pilot. De selectie bevat deterministisch 50 unieke beelden per klasse,
10.000 in totaal, zonder overlap met validatie. De eerste echte kalibratiebatch
is correct gedecodeerd als FP32 van vorm 32×3×64×64 met workers=0. Deze beelden
zijn niet gebruikt voor training of voor nieuwe onderzoeksresultaten.

De complete runner-main is daarnaast uitgevoerd met duidelijk synthetische
dataset- en kleine modelfixtures, workers=0. Alle vijf varianten, ankercontroles,
tabellen, de nieuwe resultaatmap, notebookpad-invulling en eindfeedback-ZIP
zijn gecontroleerd. De bronbestanden bleven byte-identiek. De feedback-ZIP
bevat geen checkpointbestanden en slaagt voor de ZIP-CRC-controle.

## Notebook

Het notebook is geldig volgens nbformat. Alle vijf codecellen zijn in proces
uitgevoerd op volledige en gedeeltelijke synthetische fixtures. Dubbele varianten,
inconsistente accuracies/tellingen en een onterecht als voltooid gemarkeerde
onvolledige run werden geweigerd. Een vastgelegd runpad met spaties werkte.
Afgeleide PNG/PDF/CSV-bestanden werden gemaakt; ruwe invoer bleef byte-identiek.
De dotplot is visueel gecontroleerd. De geleverde notebook is leeg uitgevoerd.

## Beperkingen

Het getrainde epoch-5-checkpoint en de CUDA-GPU van de gebruiker zijn hier niet
beschikbaar. Daarom zijn de echte vijf accuracies, daadwerkelijke BN-statistieken,
looptijd op de RTX 5070 en uitvoering met Windows-workers nog niet gemeten.
De lokale scriptuitvoering controleert eerst de oorspronkelijke E4M3- en raw-
FP32-accuracies voordat de overige varianten worden geïnterpreteerd.
