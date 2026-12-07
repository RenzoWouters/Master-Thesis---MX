# Softwarevalidatie

De softwarecontroles gebruiken synthetische fixtures; hun getallen zijn geen onderzoeksresultaten op Tiny ImageNet. De eigen checkpoints en dataset van de onderzoeker zijn hier niet beschikbaar. De werkelijke accuracies worden pas op de laptop gemeten.

**Uitkomst: 51/51 tests geslaagd, zonder fouten of overgeslagen tests.** Getest op CPU met Python 3.12.16, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu en NumPy 2.5.4. De laptop gebruikt de bestaande CUDA-omgeving; die is hier niet uitgevoerd.

Daarnaast is de volledige ResNet-18 met synthetische 64×64-beelden gecontroleerd voor alle drie de precisies: oorspronkelijke evaluatie, kalibratie en nieuwe evaluatie werken; telkens zijn alleen de 60 toegestane statistiekbuffers van 20 BN-lagen gewijzigd en bleef de bronstate intact.

## Gecontroleerde onderdelen

- Onafhankelijke modelkopieën en behoud van de oorspronkelijke gewichten, affine BN-parameters en andere precisiebanken.
- Alleen de actieve BN-buffers kunnen door de kalibratie veranderen.
- De sampleweging van een kleinere laatste minibatch en het gebruik van onbevooroordeelde minibatchvarianties.
- Terugdraaien en opruimen bij leesfouten, niet-eindige uitvoer, onvolledige kalibratie of onverwachte modelwijzigingen.
- Gelijkheid van de directe single-MX-logits met de oorspronkelijke shared-source-tripletberekening voor de drie precisies.
- Read-only selectie en laden van de juiste checkpoints, inclusief SHA256, herkomst, dataset- en kalibratie-identiteit.
- Oorspronkelijke codebytes blijven gelijk aan de vijftien historische bronhashes.

De definitieve aantallen en uitkomsten van de lokale testuitvoering staan in `VALIDATIE_RESULTATEN.json`.

Verdeling: 10 tests voor de model- en BN-kern, 22 voor checkpointselectie en laden, 13 voor de notebook en 6 voor de uitvoeringsvolgorde en foutafhandeling. Het volledige log staat in `VALIDATIE_TESTLOG.txt`.

## Zelf opnieuw testen

Voer vanuit deze pakketmap uit met de bestaande trainingsomgeving:

```powershell
& "..\..\.venv-train\Scripts\python.exe" -m unittest discover -s tests -v
```

De notebooktests vereisen daarnaast pandas en matplotlib. Dit testcommando traint geen model en gebruikt geen bestaande onderzoekscheckpoints.
