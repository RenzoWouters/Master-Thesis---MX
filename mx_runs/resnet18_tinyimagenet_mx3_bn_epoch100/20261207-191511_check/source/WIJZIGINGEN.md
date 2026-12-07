# Wijzigingen ten opzichte van de BN-dips-proef

- Selectie van uitsluitend epoch 100, inclusief controle van de checkpoint-SHA256 uit de oorspronkelijke feedback.
- Drie oorspronkelijke evaluaties en drie gekalibreerde evaluaties: zes nieuwe MX-metingen.
- Aparte experimentnaam en uitvoermap; eerdere resultaten blijven bestaan.
- Nieuwe notebook voor één checkpoint met accuracyverschillen per precisie. De dipdiepte over drie epochs vervalt.
- De historische FP32-score van epoch 100 wordt apart als context toegevoegd, zonder FP32 opnieuw te meten.
- Tests voor checkpointselectie, programmavolgorde en notebook zijn afgestemd op het eindcheckpoint en het kleinere aantal varianten.

**Ongewijzigd:** `bn_dip_core.py`, `diagnostic_core.py` en alle Python-bestanden onder `mxpilot/`. Er is geen wijziging in modelarchitectuur, G(W), quantisatie, schalen, precisiebanken, kalibratieformule, gegevensvoorbewerking of trainingscode.
