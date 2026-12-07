# Hergebruik en wijzigingen

## Rechtstreeks uit de eerdere eigen ×64-proef

Bron: `mx_triple_scale64_pilot5_v1.zip`. De originele bronbestanden en hun hashes
staan onder `provenance/`. De codecs `mx_e4m3.py`, `mx_format.py` en
`mx_e2m1.py` zijn byte-identiek gekopieerd naar `mxpilot/codecs/`.

Behoud: groepsgrootte 32, rijgewijze groepering, `G(W)`, E4M3-RNE, hoogste
exponentbits, schaalcode +6 met overflowfout, mantissashift met gedeelde schaal,
identity-STE, detached broncache en recursieve distillatie E4M3→E2M3→E2M1.
De soft-cross-entropy houdt dezelfde `bmm`-reductie; de gradients worden gesommeerd.

## Nieuwe integratie voor deze proef

- `mxpilot/model.py`: ResNet-18 met de kleine Mammoth-stem en 200 outputs;
  drie BN-banken op alle benodigde locaties; interne convoluties en shortcuts
  krijgen de bestaande MX-gewichtsbewerking. Eerste/laatste laag blijven FP32.
- `mxpilot/quantization.py`: dezelfde numerieke keten, nu met dynamische
  ResNet-laagselectie in plaats van de zes vaste CNN-8-laagnamen.
- `mxpilot/data.py`: officiële Tiny ImageNet-JPEG-loader en veilige optionele
  download; gedeelde labelmapping voor train en validatie.
- `mxpilot/engine.py`: dezelfde distillatievolgorde op ResNet; evaluatie van vier
  precisies, zonder FP32-trainingsloss of BatchNormkalibratie.
- `mxpilot/artifacts.py` en `run_train.py`: nieuwe runmappen, epochcheckpoints,
  hervatten, meetlogbestanden en feedbackbundels; eerdere resultaten blijven intact.
- Notebook: analyse achteraf uit CSV/JSON, zonder dataset of modeluitvoering.

De oude Adam-/SVHN-instellingen worden voor deze proef vervangen door de
afgesproken JOINT-instellingen: SGD, lr 0,03, momentum/weight decay 0, batch 32,
geen scheduler, vijf epochs. De seed blijft gelijk aan de eerdere pilot.

De FP32-evaluatie gebruikt raw masters zonder `G(W)`, met de E4M3-BN-bank.
Dit aanvullende diagnostische pad is expliciet gelabeld en verandert de
drieprecisie-training niet. Het is geen FP32-baseline uit de paper.

Compacte inferentie-exports uit de vorige CNN-8-bundel worden niet automatisch
naar ResNet overgezet: de uitvoer van deze pilot bestaat uit volledige
trainingscheckpoints en accuracymetingen. De exacte source/derived codeketen
blijft tijdens de training en evaluatie behouden en wordt getest.

## CUDA-startcorrectie — 30 november 2026

`run_train.py` gebruikt nu `resolve_device()` vóór de overige runtime-instellingen.
Bij automatische CUDA-selectie of `--device cuda` wordt de huidige GPU-index
ingevuld vóór `torch.cuda.set_device()`. Een expliciete keuze zoals `cuda:0`
blijft behouden. Zo wordt de gemelde fout bij een CUDA-apparaat zonder index
verholpen. CPU-selectie blijft beschikbaar.

De vaste configuratie, codecs, modelopbouw, losses en evaluatie zijn ongewijzigd.
`tests/test_device_selection.py` bevat zeven gerichte regressietests; de CUDA-
API wordt daarbij gemockt, zonder daadwerkelijke GPU-uitvoering.
