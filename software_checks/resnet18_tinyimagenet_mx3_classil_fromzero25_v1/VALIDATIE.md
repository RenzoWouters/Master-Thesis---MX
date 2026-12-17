# Validatie — nieuwe proef vanaf epoch 0

## Wat is aangepast?

Deze versie maakt een afzonderlijke trainingslijn vanaf nul. `start` initialiseert opnieuw een model, optimizer en alle BN-banken, gebruikt seed 20261009 en voert epochs 1–25 uit. `next` hervat uitsluitend checkpoints van deze nieuwe proef tot de eerstvolgende grens van 25.

De kwantisatie, modelarchitectuur, trainingsstap, distillatie, data-/kalibratieselectie en FP32-evaluatie zijn ongewijzigd. De nieuwe configuratie, start-/hervatlogica, checkpointidentiteit, resultaatmap en archiefmomenten houden de nieuwe meetreeks afzonderlijk. Zie `provenance/FROMZERO25_CHANGES.json` voor de controleerbare verschillen.

## Uitgevoerde controles

**23 regressietests slagen** in een lokale Python 3.12-/PyTorch 2.10.0+cpu-omgeving:

- 9 datatests: remapping, volledige taaksplits, uitsluitend huidige trainings-/kalibratieklassen, geen toekomstige validatiebeelden, vaste selectie en reproduceerbare loaders.
- 10 checkpointtests: opslag en integriteit, geen overschrijving van ruwe metingen, onderbrekingsherstel, voortzetting van RNG/optimizer, afwijzing van oude schemas en gewijzigde configuratie/code/runtime/data, en archivering bij epoch 25 en de taakeinden.
- 4 runnertests: CLI/defaultresultaatmap, Class-IL met 200 uitgangen, compacte feedback, en een echte runnerroute vanaf nul tot 25 en daarna tot 50 met kleine synthetische vervangers voor de zware ML-berekeningen.

De starttest verbiedt expliciet iedere checkpoint-load tijdens epochs 1–25. De nieuwe modeltoestand begint bij zijn initialisatiewaarde; de daaropvolgende `next` bouwt daarop verder. Een aanwezige oudere pilotmap blijft byte voor byte behouden. De tellingen en gewichten uit deze fixture zijn uitsluitend technische testgegevens en worden niet als onderzoeksresultaat geleverd.

De planner controleert onder meer 0→25, 17→25, 25→50, 99→100, 100→125 en het einde bij 1.000 epochs. De laatste incomplete epoch na een onmiddellijke onderbreking wordt opnieuw uitgevoerd; een complete epoch blijft hervatbaar.

De notebook compileert en heeft geen opgeslagen uitvoer. De berekeningen zijn gelijk aan de eerder geteste analyse; alleen de uitleg en een neutrale weergavetekst zijn aangepast voor de nieuwe meetreeks.

## Wat is hier niet uitgevoerd?

Er is hier geen nieuwe volledige ResNet-/Tiny ImageNet-training of Windows-/CUDA-training uitgevoerd. De vorige pilot bevestigde de bestaande numerieke pipeline op de laptop; de nieuwe training vanaf nul en haar accuracies moeten nog lokaal worden gemeten. De raming van ongeveer 48 minuten voor het eerste blok komt uit de eerdere pilot, niet uit een al uitgevoerde nieuwe run.

## Zelf testen

Vanuit de pakketmap, in een omgeving met de bestaande PyTorch-afhankelijkheden:

```powershell
python -m unittest discover -s tests -v
```

Deze tests gebruiken tijdelijke synthetische fixtures. Ze trainen niet op de onderzoeksdataset en wijzigen geen bestaande onderzoeksresultaten.
