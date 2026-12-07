# ResNet-18 / Tiny ImageNet — MX3, 100 epochs

Dit pakket voert de afgesproken volledige training uit, vanaf nul, in **blokken
van vijf epochs**. De gevalideerde MX-training blijft gelijk aan de pilot.
Na iedere epoch worden E4M3, E2M3, E2M1 en **FP32 met G(W) + eigen
BN-kalibratie** geëvalueerd. FP32 krijgt geen extra trainingsloss.

## 1. Plaatsing en bestaande omgeving

Pak deze map uit naast de eerdere proeven:

```text
C:\Users\renzo\master-thesis-mx\software_checks\resnet18_tinyimagenet_mx3_train100_v1\run_train.py
```

Gebruik de bestaande `.venv-train`; vervang de geïnstalleerde CUDA-PyTorch niet.
De vorige feedback registreerde `cuda:0`, een NVIDIA GeForce RTX 5070 Laptop
GPU en PyTorch `2.10.0+cu128`. De dataset wordt standaard hergebruikt uit
`data\tiny-imagenet-200`. Er worden geen onderzoeksdata overschreven.

De nieuwe training gebruikt een eigen resultaatroot:
`mx_runs\resnet18_tinyimagenet_mx3_train100`.
Er wordt **niet** verder getraind vanaf het oude vijf-epochpilotcheckpoint:
het betreft één nieuwe, volledige run van 100 epochs met de afgesproken evaluatie.

## 2. Eerst de korte controle

Open PowerShell in de projectmap en voer uit:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_train100_v1\run_train.py" check --device cuda:0
```

Deze controle gebruikt één synthetische batch van 32 beelden met de echte
ResNet-18, één MX3-SGD-update en alle vier evaluaties inclusief FP32-kalibratie.
Zij controleert onder meer gradients, BN-banken en het behoud van modeltoestand
en RNG. Bij `CHECK PASS` mag de training starten. De willekeurige accuracies in
de check zijn **geen onderzoeksresultaten**. Een checkcheckpoint wordt niet als
trainingstart gebruikt.

## 3. Start epoch 1–5

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_train100_v1\run_train.py" run --device cuda:0
```

Na epoch 5 stopt het programma automatisch. Wacht op `BLOK KLAAR` en de
teruggekeerde PowerShell-prompt; daarna mag de pc uit.

## 4. Hervat telkens voor vijf extra epochs

Na opnieuw opstarten: open PowerShell, ga naar de projectmap en gebruik steeds
**dezelfde** opdracht:

```powershell
Set-Location "C:\Users\renzo\master-thesis-mx"
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_train100_v1\run_train.py" resume --latest --device cuda:0
```

Dit doet achtereenvolgens epoch 6–10, 11–15, enzovoort tot 96–100. Het aantal
extra epochs is standaard vijf; `--epochs-per-run 3` zou drie extra epochs doen.
Er worden nooit meer dan 100 epochs uitgevoerd. Een extra hervataanroep na
epoch 100 wordt geweigerd.

Gebruik `run` uitsluitend bij de eerste start. Het programma weigert een
nieuwe `run` wanneer in dezelfde resultaatroot al voortgang bestaat. Voor een
latere onafhankelijke proef is een andere `--run-root` nodig.

Elke hervatting maakt een **nieuwe resultaatmap** en neemt daarin de volledige
meetgeschiedenis van epoch 1 tot de nieuwe eindepoch over. De vorige mappen
blijven intact. Gewichten, drie MX-BN-banken, optimizer en RNG worden hersteld.
De globalepochnummers lopen door; learning rate blijft 0,03.

### Herstel en onderbreken

- Een volledig checkpoint wordt na **iedere epoch** opgeslagen en van een
  SHA-256 voorzien. De automatische selectie gebruikt alleen gepubliceerde,
  gecontroleerde voortgang; een onvolledig tijdelijk bestand wordt niet geladen.
- Eerder stoppen na een volledige epoch: maak een leeg bestand
  `STOP_AFTER_EPOCH` in de actieve resultaatmap. Het programma controleert dit
  na elke opgeslagen epoch. Een eerste `Ctrl+C` vraagt eveneens om afronden;
  een tweede onderbreekt direct. Als ook een dataworker wordt onderbroken, kan
  de uitvoering eerder stoppen. Werk sinds de laatste complete epoch gaat dan
  verloren; hervatten blijft mogelijk vanaf dat checkpoint.
- Een tekstbestand `VOLGENDE_STAP.txt` in de resultaatmap bevat een expliciete
  PowerShell-hervatopdracht naar het eigen checkpoint, inclusief aangepaste paden.
- Bij meerdere onafhankelijke trainingsreeksen, uiteenlopende checkpoints op
  dezelfde hoogste epoch of een beschadigde voortgangsverwijzing kiest
  `--latest` niet stilzwijgend. De foutmelding legt uit wat ontbreekt. Gebruik
  eventueel bewust `resume --checkpoint "...\epoch_00005.pt"` met de bijbehorende
  `.pt.sha256`, dezelfde runtime-opties en de juiste resultaatroot.
- Wijzig tijdens deze 100 epochs geen pakketcode, configuratie, workers of
  PyTorch/CUDA-omgeving. Hervatten controleert het vastgelegde contract.

## 5. Notebook en feedback

Elke resultaatmap bevat
`ResNet18_TinyImageNet_MX3_train100_analyse.ipynb`.
Open de notebook uit het **laatst afgeronde trainingsblok** en voer alle cellen
uit. Hij leest de volledige historie uit die map, ook al bevat het laatste blok
maar vijf nieuwe epochs. Er is geen GPU, dataset of checkpoint nodig voor deze
analyse; wel pandas, matplotlib en NumPy. De omgeving voor de notebook kan
`.venv-train` zijn als die pakketten beschikbaar zijn.

De notebook maakt validatiecurves voor de vier precisies, trainingscurves,
tijd- en geheugengrafieken, klassehistogrammen en een vergelijking op hetzelfde
checkpoint. Na voltooiing is **epoch 100 de primaire vergelijking**. Het beste
E4M3-checkpoint is aanvullend en gebruikt voor alle precisies dezelfde epoch.
Afgeleide tabellen en PNG/PDF-figuren komen in `analysis/`; de ruwe CSV's worden
niet aangepast. Een normaal afgesloten vijf-epochblok geldt niet als fout.

Een compacte `feedback_bundle.zip` wordt automatisch gemaakt. Na uitvoering
van de notebook kan die bundel worden bijgewerkt, zodat ook de figuren erin zitten:

```powershell
& ".\.venv-train\Scripts\python.exe" ".\software_checks\resnet18_tinyimagenet_mx3_train100_v1\run_train.py" feedback --run-dir "PAD_NAAR_DE_LAATSTE_RESULTAATMAP"
```

De feedbackbundel bevat **geen `.pt`-checkpoints of dataset**. Bewaar checkpoints
lokaal voor hervatten. Neem ze niet op in Git; `GITIGNORE_AANVULLING.txt` bevat
passende regels. Voor alle epochcheckpoints en blokkopieën samen is enkele GB
vrije schijfruimte nodig; reserveer bij voorkeur 10 GB boven op de reeds aanwezige dataset.

## 6. Vast trainingscontract

| Onderdeel | Instelling |
|---|---|
| Model / data | Mammoth-stijl ResNet-18, kleine stem; 200 Tiny ImageNet-klassen samen |
| Duur / seed | 100 epochs vanaf nul; seed 20261009 |
| Optimizer | SGD, lr 0,03 constant, momentum 0, weight decay 0, geen scheduler |
| Batch / workers | 32 / 2 |
| Precisies | E4M3 → E2M3 → E2M1; MX-blok 32 |
| Schaal | ×64 bij exponenttruncatie; dezelfde schaal bij mantissatruncatie |
| Distillatie | Bestaande recursieve distillatie, temperatuur 1; drie backwards, één SGD-update |
| MX-BN | Drie eigen getrainde banken, geen herkalibratie |
| FP32-evaluatie | G(W), geen MX-kwantisatie; geïsoleerde kopie met E4M3-affine en nieuwe BN-statistieken |
| FP32-kalibratie | Dezelfde 10.000 trainingsbeelden per epoch: 50 per klasse; zonder augmentatie |
| Continual learning | Nog geen klassensplits, replay of forgetting-meting |

Zie `PROTOCOL.md` voor bronverantwoording en interpretatiegrenzen,
`CODEWIJZIGINGEN.md` voor de verschillen tegenover de pilot en
`VALIDATIE.md` voor de uitgevoerde softwarecontroles. De technische laptopcheck
blijft nodig: de voorbereiding hier gebeurt op CPU, niet op jouw CUDA-apparaat.
