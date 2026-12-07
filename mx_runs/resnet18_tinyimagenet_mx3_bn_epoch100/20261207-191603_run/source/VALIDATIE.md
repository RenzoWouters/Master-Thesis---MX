# Softwarevalidatie

**Uitkomst: 55/55 tests geslaagd**, zonder fouten of overgeslagen tests, op CPU met Python 3.12.16, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu en NumPy 2.5.4. Verdeling: 10 kerncontroles, 22 checkpointcontroles, 7 runnercontroles en 16 notebookcontroles.

De einduitkomst en aantallen van de uitgevoerde softwaretests staan in `VALIDATIE_RESULTATEN.json`; het volledige log staat in `VALIDATIE_TESTLOG.txt`. Fixtures zijn synthetisch en geen nieuwe onderzoeksresultaten.

Getoetst worden onder meer de selectie en het laden van het eindcheckpoint, de drie oorspronkelijke evaluaties vóór de drie kalibraties, het stoppen bij een afwijkend oorspronkelijk resultaat, behoud van bronbestanden en de notebookcontrole van zes metingen en drie audits.

De model-, quantisatie-, data- en BN-kern zijn byte-identiek aan de vorige diagnose. Die kern is eerder ook met de volledige ResNet-18 en synthetische 64×64-beelden gecontroleerd. De huidige wijziging vereist geen nieuwe training.

De eigen checkpointbestanden en Tiny ImageNet-data van de onderzoeker zijn hier niet beschikbaar. De daadwerkelijke accuracies en CUDA-uitvoering worden op de laptop gecontroleerd met `check` en `run`.

Voor het opnieuw uitvoeren van de softwaretests, vanuit de pakketmap:

```powershell
& "..\..\.venv-train\Scripts\python.exe" -m unittest discover -s tests -v
```

Notebooktests vereisen daarnaast pandas en matplotlib. Dit testcommando gebruikt geen bestaande onderzoekscheckpoints en traint geen model.
