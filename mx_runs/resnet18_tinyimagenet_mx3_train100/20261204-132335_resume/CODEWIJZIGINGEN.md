# Wijzigingen tegenover de gevalideerde pilot

## Behouden

`mxpilot/model.py`, `quantization.py`, `data.py` en alle codecmodules zijn
byte-identiek aan de geleverde ResNet-18/Tiny ImageNet-pilot.
`soft_cross_entropy`, `gradient_report`, `train_step` en `train_epoch` zijn
ongewijzigd. De eerdere CUDA-device-indexfix is behouden. Architectuur,
augmentatie, distillatie, drie BN-banken en alle MX-regels veranderen niet.

`diagnostic_core.py` is byte-identiek overgenomen uit de gevalideerde
FP32-diagnose. De bestaande basis-modelklasse bevat nog de raw-FP32-diagnoseroute;
deze volledige proef gebruikt voor FP32 uitdrukkelijk de G(W)-kopie uit
`full_eval.py`.

## Nieuw of aangepast

- `config_train100.json`: 100 epochs en de goedgekeurde geïsoleerde FP32-
  evaluatie/kalibratie. Alle overige numerieke trainingsinstellingen behouden.
- `run_train.py`: start vanaf nul; blokken van vijf; `resume --latest` of
  expliciet checkpoint; volledige cumulatieve historie; eigen resultaatroot;
  globaal doorgaande epochs; afzonderlijke kalibratietijd en audits.
- `mxpilot/full_eval.py`: vaste trainingsselectie voor kalibratie, aparte
  G(W)-modelkopie, bevroren parameters, bescherming/herstel van trainingsstaat
  en RNG. De nieuwe FP32-BN-staat blijft buiten het trainingsmodel.
- `engine.evaluate`: één optioneel FP32-modelargument. De gedeelde drie MX-
  forwards en hun numerieke pad blijven gelijk; alleen de vierde forward kan
  naar de gekalibreerde kopie gaan.
- `mxpilot/continuation.py`: voortgangspublicatie, hashcontrole, expliciete
  afhandeling van ambiguïteit en controles op volledige historie/runtime.
- `mxpilot/artifacts.py`: apart checkpointschema, nieuwe bronbestanden/hashlijst,
  extra kalibratietijdkolom en geflushte checkpointpublicatie.
- Notebook: doorlopende historie tot 100; gewone blokstop ondersteund; FP32
  correct gelabeld; primaire vergelijking op epoch 100.

Nieuwe tests richten zich op hervatten, FP32-isolatie en de notebookhistorie.
Synthetische testgegevens zijn geen onderzoeksresultaten en zitten niet in het
geleverde pakket. De eerdere pilot- en diagnosebronnen blijven in `provenance/`;
het nieuwe pakket overschrijft geen bestaande proefmap of ruwe onderzoeksdata.
