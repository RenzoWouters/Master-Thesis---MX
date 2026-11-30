"""Portable, unexecuted notebook for the paired five-epoch truncation pilot.

Writing uses the standard library only, including on a dependency failure.
Historical measurements are copied byte for byte; no new results are embedded.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
PACKAGE = 'mx_weights_five_truncation_pilot5_v1'
NOTEBOOK_NAME = 'MX_five_truncation_pilot5_resultaten.ipynb'
REFERENCE_FILES = ('report.json', 'metrics.csv', 'training_history.json', 'REFERENCE_MANIFEST.json')


def _cell(kind, source):
    cell = {'cell_type': kind, 'id': kind[0] + '-' + hashlib.sha256(source.encode()).hexdigest()[:12],
            'metadata': {}, 'source': source.strip().splitlines(keepends=True)}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    return cell


def build_notebook(run_dir=None):
    configured = json.dumps(str(Path(run_dir).resolve()), ensure_ascii=False) if run_dir is not None else 'None'
    cells = [
        _cell('markdown', r'''
# Truncatie tijdens gezamenlijke training — twee vijf-epochproeven

**Onderzoeksvraag:** hoe leren vijf MX-gewichtsformaten gezamenlijk wanneer de lagere precisies tijdens elke forward-pass door truncatie ontstaan, en maakt de bron van **E3M2** daarbij verschil?

De twee trainingen **A** en **B** beginnen afzonderlijk vanaf nul. Alleen de gewichtsroute naar E3M2 verandert. A gebruikt E4M3 → E3M2; B gebruikt E5M2 → E3M2. In beide trainingen blijft E5M2 de distillatieteacher voor E3M2. Activaties blijven A32. De historische directe vijf-epochtraining vormt een afzonderlijke referentie.

**Primair eindpunt:** alle vijf accuracies na epoch 5, zonder selectie van een beste testepoch. Een technische PASS geeft aan dat het protocol en de controles geslaagd zijn; ze stelt geen minimumaccuracy als voorwaarde.

Deze notebook start geen training en wijzigt geen ruwe onderzoeksdata. De twee nieuwe vijf-epochtrainingen zijn een verkennende vergelijking met één vaste seed. Ze leveren nog geen eindconclusie over honderd epochs, herhaalbaarheid over seeds of hardwarekosten.
        '''),
        _cell('code', r'''
from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import pandas as pd
import matplotlib.pyplot as plt
try:
    from IPython.display import display, Markdown
except ImportError:
    display = print
    Markdown = str

# Vul bij twijfel expliciet de bovenliggende resultaatmap in, met arms/A en arms/B.
RUN_DIR = None
CONFIGURED_RUN_DIR = ''' + configured + r'''
PACKAGE = 'mx_weights_five_truncation_pilot5_v1'
FORMATS = ['E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1']
BITS = dict(zip(FORMATS, [8, 8, 6, 6, 4]))
METHODS = ['direct5', 'A', 'B']
LABELS = {'direct5': 'Direct\n(historisch)', 'A': 'A\nE4M3 → E3M2', 'B': 'B\nE5M2 → E3M2'}
SHORT_LABELS = {'direct5': 'Direct (historisch)', 'A': 'A: E3M2 uit E4M3', 'B': 'B: E3M2 uit E5M2'}
COLORS = {'direct5': '#747d8c', 'A': '#1768ac', 'B': '#c45119'}
EXPECTED_N = {'train': 73257, 'test': 26032}

def is_pair_run(path):
    source = path / 'report.json'
    if not source.is_file():
        return False
    try:
        value = json.loads(source.read_text(encoding='utf-8'))
        return value.get('package') == PACKAGE and 'arm' not in value
    except (OSError, ValueError):
        return False

if RUN_DIR is not None:
    RUN_DIR = Path(RUN_DIR).expanduser().resolve()
else:
    local = Path.cwd().resolve()
    configured = Path(CONFIGURED_RUN_DIR).resolve() if CONFIGURED_RUN_DIR else None
    # A locally extracted feedback bundle takes precedence over an old absolute path.
    if is_pair_run(local):
        RUN_DIR = local
    elif configured is not None and is_pair_run(configured):
        RUN_DIR = configured
    else:
        candidates = set()
        for base in (local, *local.parents):
            collection = base / 'mx_runs' / PACKAGE
            if collection.is_dir():
                candidates.update(p.resolve() for p in collection.iterdir() if p.is_dir() and is_pair_run(p))
        if len(candidates) == 1:
            RUN_DIR = candidates.pop()
        else:
            listed = '\n'.join(str(p) for p in sorted(candidates)) or '(geen gevonden)'
            raise FileNotFoundError('Geen eenduidige resultaatmap. Vul RUN_DIR expliciet in. Kandidaten:\n' + listed)
if not is_pair_run(RUN_DIR):
    raise ValueError(f'{RUN_DIR} bevat geen hoofdrapport van deze gepaarde proef. Kies niet arms/A of arms/B.')
report = json.loads((RUN_DIR / 'report.json').read_text(encoding='utf-8'))
pair_path = RUN_DIR / 'paired_report.json'
pair = json.loads(pair_path.read_text(encoding='utf-8')) if pair_path.is_file() else {}
arm_reports = {}
for arm in ('A', 'B'):
    path = RUN_DIR / 'arms' / arm / 'report.json'
    arm_reports[arm] = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
print('Geselecteerde resultaatmap:', RUN_DIR)
print('Opdracht:', report.get('command', 'ontbreekt'), '| hoofdstatus:', report.get('status', 'ontbreekt'))
print('Status vergelijking:', pair.get('status', 'niet beschikbaar'))
if report.get('synthetic_fixture_only') or any(r.get('synthetic_fixture_only') for r in arm_reports.values()):
    print('ONTWIKKELFIXTURE: de nieuwe waarden zijn synthetisch en vormen geen onderzoeksresultaten.')
        '''),
        _cell('markdown', r'''
## Routes en trainingsdoelen

| Gewichtsformaat | Route A | Route B | Totale scalefactor | Trainingsdoel in beide trainingen |
|---|---|---|---:|---|
| E4M3 | Direct uit `G(W)` | Direct uit `G(W)` | Direct bepaalde bronschaal | Echte labels |
| E5M2 | Direct uit `G(W)` | Direct uit `G(W)` | Direct bepaalde bronschaal | Echte labels |
| E2M3 | E4M3 → E2M3 | E4M3 → E2M3 | ×64 t.o.v. E4M3 | Losgekoppelde E4M3-kansen |
| E3M2 | E4M3 → E3M2 | E5M2 → E3M2 | A: ×16; B: ×2048 | Losgekoppelde **E5M2**-kansen |
| E2M1 | E4M3 → E2M3 → E2M1 | E4M3 → E2M3 → E2M1 | ×64 t.o.v. E4M3 | Gemiddelde van losgekoppelde E2M3- en E3M2-kansen |

De scalefactoren zijn vaste offsets op de E8M0-schaalexponent van de bron. Ze worden niet geleerd. Het bestaande beleid voor begrenzing en volledig nul geworden blokken blijft gelden. Truncatie houdt de hoogste overblijvende exponent- en mantissabits bij; ze rondt de doelcode niet opnieuw vanuit FP32 af.

De twee 8-bitbronnen worden bij elke forward-pass uit de actuele `G(W)` berekend. De gezamenlijke FP32-mastergewichten en de formaatspecifieke BatchNorm-toestanden leren dus vanaf de eerste minibatch met de gebruikte routes. Een identity-STE geldt over de hele quantisatie- en truncatieroute; de oorspronkelijke afgeleide van `G(W)` blijft behouden.

Elke minibatch heeft vijf forward/backward-passes in de volgorde E4M3, E5M2, E2M3, E3M2, E2M1, gevolgd door één Adam-update. Alle lossgewichten zijn 1; de losses worden opgeteld. Temperatuur is 1. E2M1 krijgt **één** loss, met het gemiddelde van de twee kansverdelingen na softmax. Er zijn geen extra harde studentlosses.
        '''),
        _cell('markdown', r'''
## Integriteit en volledigheid

De historische directe pilot staat in `reference_direct5/`. De bijgeleverde manifesthashes worden gecontroleerd voordat haar scores worden gebruikt. Nieuwe metingen worden uitsluitend uit de twee nieuwe `metrics.csv`-bestanden gelezen. Accuracies worden opnieuw berekend uit de aantallen correcte voorspellingen.

Ontbrekende metingen worden niet aangevuld. Bij een technische `check` zijn er geen nieuwe SVHN-metingen. Bij een mislukte of gedeeltelijke training blijven de beschikbare curves zichtbaar, maar de primaire vergelijking blijft geblokkeerd. De historische referentie wordt niet als nieuwe meting voorgesteld.
        '''),
        _cell('code', r'''
notes = []
def read_metrics(path, method):
    if not path.is_file():
        notes.append(f'{SHORT_LABELS[method]}: geen metrics.csv beschikbaar.')
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if frame.empty:
        notes.append(f'{SHORT_LABELS[method]}: lege meettabel.')
        return frame
    required = {'epoch', 'phase', 'weight_format', 'weight_bits', 'activation_bits', 'n',
                'correct1', 'correct5', 'top1_percent', 'top5_percent', 'objective_loss', 'hard_ce', 'lr'}
    missing = required - set(frame)
    if missing:
        raise ValueError(f'{method}: ontbrekende velden: {sorted(missing)}')
    if not set(frame['weight_format']).issubset(FORMATS) or not set(frame['phase']).issubset(EXPECTED_N):
        raise ValueError(f'{method}: onbekend formaat of fase.')
    if frame.duplicated(['epoch', 'phase', 'weight_format']).any():
        raise ValueError(f'{method}: dubbele epoch/fase/formaatrij.')
    numeric = ['epoch', 'weight_bits', 'activation_bits', 'n', 'correct1', 'correct5',
               'top1_percent', 'top5_percent', 'objective_loss', 'hard_ce', 'lr']
    for key in numeric:
        frame[key] = pd.to_numeric(frame[key], errors='raise')
        if not frame[key].map(math.isfinite).all():
            raise ValueError(f'{method}: niet-eindige waarden in {key}.')
    for key in ('epoch', 'weight_bits', 'activation_bits', 'n', 'correct1', 'correct5'):
        if not (frame[key] == frame[key].round()).all():
            raise ValueError(f'{method}: niet-gehele waarden in {key}.')
        frame[key] = frame[key].astype('int64')
    if not frame['epoch'].between(1, 5).all():
        raise ValueError(f'{method}: epoch buiten de vijf-epochpilot.')
    if not (frame['activation_bits'] == 32).all() or not (frame['weight_bits'] == frame['weight_format'].map(BITS)).all():
        raise ValueError(f'{method}: onjuist formaat-/activatiebeleid.')
    if not ((frame['n'] > 0) & (frame['correct1'] >= 0) &
            (frame['correct1'] <= frame['correct5']) & (frame['correct5'] <= frame['n'])).all():
        raise ValueError(f'{method}: ongeldige tellingen.')
    if not (frame[['objective_loss', 'hard_ce']] >= 0).all().all() or not (frame['lr'] > 0).all():
        raise ValueError(f'{method}: ongeldige loss of learningrate.')
    frame['accuracy_from_counts'] = 100.0 * frame['correct1'] / frame['n']
    for actual, expected in [(frame['accuracy_from_counts'], frame['top1_percent']),
                             (100.0 * frame['correct5'] / frame['n'], frame['top5_percent'])]:
        if not ((actual - expected).abs() < 1e-6).all():
            raise ValueError(f'{method}: gerapporteerde accuracy wijkt af van de tellingen.')
    frame['full_split'] = frame['n'] == frame['phase'].map(EXPECTED_N)
    if not frame['full_split'].all():
        notes.append(f'{SHORT_LABELS[method]}: onvolledige splits worden niet als volledige epoch gebruikt.')
    frame['method'] = method
    return frame

reference_ok = False
reference_report = {}
reference = pd.DataFrame()
ref_dir = RUN_DIR / 'reference_direct5'
identity_path = ref_dir / 'REFERENCE_MANIFEST.json'
if identity_path.is_file():
    reference_identity = json.loads(identity_path.read_text(encoding='utf-8'))
    for name in ('metrics.csv', 'report.json', 'training_history.json'):
        entry = reference_identity.get('files', {}).get(name, {})
        expected_hash = entry if isinstance(entry, str) else entry.get('sha256')
        path = ref_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError('Historisch referentiebestand ontbreekt of is gewijzigd: ' + name)
    reference_report = json.loads((ref_dir / 'report.json').read_text(encoding='utf-8'))
    if (reference_identity.get('source_epoch') != 5 or reference_report.get('status') != 'PASS'
            or reference_report.get('completed_epochs') != 5
            or reference_report.get('config', {}).get('truncation') is not False):
        raise ValueError('De historische bron bevestigt geen voltooide directe vijf-epochtraining.')
    reference = read_metrics(ref_dir / 'metrics.csv', 'direct5')
    expected_keys = {(epoch, phase, fmt) for epoch in range(1, 6) for phase in EXPECTED_N for fmt in FORMATS}
    observed_keys = set(reference[['epoch', 'phase', 'weight_format']].itertuples(index=False, name=None))
    if expected_keys != observed_keys or not reference['full_split'].all():
        raise ValueError('De historische bron bevat niet alle vijftig volledige meetrijen.')
    reference_ok = True
    print('Historische bronrun:', reference_identity.get('source_run_id', reference_report.get('output_directory')))
    print('SHA-256 bronbundel:', reference_identity.get('source_feedback_sha256', 'niet opgegeven'))
else:
    notes.append('Historisch referentiemanifest ontbreekt; primaire vergelijking niet beschikbaar.')

frames = {'direct5': reference}
frames.update({arm: read_metrics(RUN_DIR / 'arms' / arm / 'metrics.csv', arm) for arm in ('A', 'B')})
available = [frame for frame in frames.values() if not frame.empty]
metrics = pd.concat(available, ignore_index=True) if available else pd.DataFrame()
for method in METHODS:
    frame = frames[method]
    print(f'{SHORT_LABELS[method]}: {len(frame)} beschikbare meetrijen.')
for note in notes:
    print('LET OP:', note)

check_labels = {
    'both_arms_completed': 'Beide armen hebben vijf opgeslagen epochs',
    'expected_routes': 'Beide armen gebruiken de afgesproken routes',
    'same_initialization_state': 'Dezelfde initiële modelstaat',
    'same_initial_rng': 'Dezelfde RNG-toestand bij trainingsstart',
    'same_protocol_except_E3M2_route': 'Gelijk protocol buiten E3M2-route',
    'same_environment': 'Dezelfde software- en hardwareomgeving',
    'same_execution_settings': 'Dezelfde uitvoeringsinstellingen',
    'same_dataset': 'Dezelfde datasetbestanden en selectie',
    'same_transforms': 'Dezelfde beeldvoorbewerking',
    'same_source': 'Dezelfde upstreambron',
    'same_train_test_orders': 'Dezelfde train- en testvolgorde per epoch',
    'same_epoch_rng_states': 'Dezelfde RNG-toestanden op epochgrenzen',
}
pair_checks = pair.get('checks', {})
checks_ok = bool(pair_checks) and all(pair_checks.get(key) is True for key in check_labels)
display(pd.DataFrame([{'Controle': label,
                       'Uitkomst': 'PASS' if pair_checks.get(key) is True else
                       ('FAIL' if pair_checks.get(key) is False else 'Niet beschikbaar')}
                      for key, label in check_labels.items()]))

historical = pair.get('historical_reference_compatibility', {})
historical_labels = {
    'same_initialization_state': 'Initiële modelstaat',
    'same_environment': 'Software- en hardwareomgeving',
    'same_execution_settings': 'Uitvoeringsinstellingen',
    'same_dataset_selection': 'Datasetselectie',
    'same_transforms': 'Beeldvoorbewerking',
    'same_accuracy_denominators': 'Aantal beelden per accuracy',
    'same_train_test_orders': 'Train- en testvolgorde per epoch',
}
print('Historische context: directe pilot tegenover A. Deze controles bepalen de A/B-status niet.')
display(pd.DataFrame([{'Historische vergelijking': label,
                       'Overeenkomst': 'Ja' if historical.get(key) is True else
                       ('Nee — verschil in context' if historical.get(key) is False else 'Niet beschikbaar')}
                      for key, label in historical_labels.items()]))
if any(historical.get(key) is False for key in historical_labels):
    print('LET OP: er zijn verschillen met de historische run. Betrek die bij de interpretatie tegenover direct.')
        '''),
        _cell('markdown', r'''
## Primair eindpunt: alle drie de methoden op epoch 5

De tabel en categoriefiguur vereisen een volledige en geslaagde gepaarde training, volledige opgeslagen epoch-5-resultaten in beide armen, alle controles van de koppeling en een geldige historische referentie. Er wordt geen eerdere epoch ingevuld als epoch 5 ontbreekt.

Verschillen zijn **procentpunten**. Een negatief verschil tegenover direct betekent een lagere accuracy in deze pilot. De historische referentie is een eerdere afzonderlijke training met dezelfde afgesproken basisinstellingen. De afzonderlijke contexttabel hierboven toont welke gecontroleerde kenmerken werkelijk overeenkomen. Zij is geen derde nieuwe, gelijktijdig uitgevoerde arm; controles van de koppeling slaan op A versus B.
        '''),
        _cell('code', r'''
def complete_five(frame):
    if frame.empty:
        return False
    expected = {(epoch, phase, fmt) for epoch in range(1, 6) for phase in EXPECTED_N for fmt in FORMATS}
    actual = set(frame[['epoch', 'phase', 'weight_format']].itertuples(index=False, name=None))
    return expected == actual and bool(frame['full_split'].all())

primary_ready = (report.get('command') == 'train' and report.get('status') == 'PASS'
                 and pair.get('status') == 'PASS' and checks_ok and reference_ok
                 and all(arm_reports[arm].get('status') == 'PASS'
                         and arm_reports[arm].get('completed_epochs') == 5
                         and complete_five(frames[arm]) for arm in ('A', 'B')))
endpoint = pd.DataFrame()
comparison = pd.DataFrame()
fig_endpoint = None
if primary_ready:
    endpoint = metrics[(metrics['epoch'] == 5) & (metrics['phase'] == 'test') & metrics['full_split']].copy()
    score = endpoint.pivot(index='weight_format', columns='method', values='accuracy_from_counts').loc[FORMATS, METHODS]
    counts = endpoint.pivot(index='weight_format', columns='method', values='correct1').loc[FORMATS, METHODS]
    comparison = pd.DataFrame({'Formaat': FORMATS,
        'Direct (%)': score['direct5'].values, 'A (%)': score['A'].values, 'B (%)': score['B'].values,
        'A − direct (pp)': (score['A'] - score['direct5']).values,
        'B − direct (pp)': (score['B'] - score['direct5']).values,
        'B − A (pp)': (score['B'] - score['A']).values})
    display(comparison.round(6))
    count_table = counts.rename(columns={'direct5': 'Direct correct', 'A': 'A correct', 'B': 'B correct'}).reset_index()
    count_table['Testbeelden per score'] = 26032
    display(count_table)
    fig_endpoint, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    axes = axes.ravel()
    ymin = max(0, math.floor(float(score.min().min()) - 3))
    ymax = min(100, math.ceil(float(score.max().max()) + 3))
    if ymax <= ymin:
        ymin, ymax = max(0, ymax - 5), min(100, ymin + 5)
    for ax, fmt in zip(axes, FORMATS):
        for position, method in enumerate(METHODS):
            value = float(score.loc[fmt, method])
            ax.scatter(position, value, color=COLORS[method], marker='o', s=48, zorder=3)
            ax.annotate(f'{value:.3f}%', (position, value), xytext=(0, 9),
                        textcoords='offset points', ha='center', fontsize=9, color=COLORS[method])
        ax.set_title(f'{fmt} · W{BITS[fmt]}/A32')
        ax.set_xticks(range(3), [LABELS[m] for m in METHODS], fontsize=8)
        ax.set_xlim(-0.45, 2.45)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel('Testaccuracy (%)')
        ax.grid(axis='y', alpha=0.22)
    axes[-1].axis('off')
    fig_endpoint.suptitle('SVHN · epoch 5 · directe referentie en twee truncatietrainingen', fontsize=13)
    fig_endpoint.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()
else:
    print('Primaire vergelijking niet beschikbaar: de complete gepaarde vijf-epochproef is niet bevestigd.')
    print('Hoofdstatus:', report.get('status'), '| vergelijkingsstatus:', pair.get('status'),
          '| koppeling volledig:', checks_ok, '| referentie geldig:', reference_ok)
    for arm in ('A', 'B'):
        print(arm, '| status:', arm_reports[arm].get('status', 'ontbreekt'),
              '| opgeslagen epochs:', arm_reports[arm].get('completed_epochs', 0))
        '''),
        _cell('markdown', r'''
## Leerverloop per formaat

Test- en trainingsaccuracies staan in afzonderlijke figuren. Elke methode heeft een vaste kleur; alle punten hebben dezelfde ronde marker. Alleen aanwezige metingen op de volledige split worden getoond. De percentageannotaties slaan op de werkelijk beschikbare punten. Bij een mislukte run zijn dit gedeeltelijke metingen, geen bevestigd eindresultaat.

Het effect van een andere E3M2-route kan ook zichtbaar worden in de andere formaten: alle vijf losses werken op dezelfde mastergewichten, en E3M2 levert samen met E2M3 de teacherkansen voor E2M1. De routes van die andere formaten zijn tussen A en B gelijk, maar hun geleerde gewichten hoeven dat niet te zijn.
        '''),
        _cell('code', r'''
figures = {}
if fig_endpoint is not None:
    figures['epoch5_accuracies'] = fig_endpoint
if not metrics.empty:
    for phase, title in [('test', 'Testaccuracy'), ('train', 'Trainingsaccuracy')]:
        data = metrics[(metrics['phase'] == phase) & metrics['full_split']].copy()
        if data.empty:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
        axes = axes.ravel()
        ymin = max(0, math.floor(float(data['accuracy_from_counts'].min()) - 4))
        ymax = min(100, math.ceil(float(data['accuracy_from_counts'].max()) + 4))
        for ax, fmt in zip(axes, FORMATS):
            for method, offset in [('direct5', 21), ('A', 8), ('B', -12)]:
                frame = data[(data['weight_format'] == fmt) & (data['method'] == method)].sort_values('epoch')
                if frame.empty:
                    continue
                ax.plot(frame['epoch'], frame['accuracy_from_counts'], marker='o', markersize=4,
                        linewidth=1.5, color=COLORS[method], label=SHORT_LABELS[method])
                for row in frame.itertuples():
                    ax.annotate(f'{row.accuracy_from_counts:.2f}%', (row.epoch, row.accuracy_from_counts),
                                xytext=(0, offset), textcoords='offset points', ha='center', fontsize=7,
                                color=COLORS[method])
            ax.set_title(f'{fmt} · W{BITS[fmt]}/A32')
            ax.set_xticks(range(1, 6))
            ax.set_xlim(0.6, 5.4)
            ax.set_ylim(ymin, ymax)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Accuracy (%)')
            ax.grid(alpha=0.22)
            if ax.lines:
                ax.legend(frameon=False, fontsize=7)
        axes[-1].axis('off')
        suffix = '' if primary_ready else ' · beschikbare metingen; geen bevestigde primaire vergelijking'
        fig.suptitle(title + ' per formaat' + suffix, fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        figures[phase + '_accuracy_curves'] = fig
        plt.show()
else:
    print('Geen meetgegevens beschikbaar voor accuracycurves.')
        '''),
        _cell('markdown', r'''
## Losses en looptijd

Harde test-cross-entropy vergelijkt alle modi met de echte labels. De zachte trainingsloss voor de lagere formaten heeft een veranderende teacherverdeling; haar absolute hoogte is daarom niet zonder meer met harde cross-entropy of andere teachers te vergelijken. De volledige meettabel bewaart beide waarden.

De tijdtabel toont de gemeten duur van de train- en testfasen uit de opgeslagen epochgeschiedenis. Deze duur omvat de software-emulatie en meetinstrumentatie. Ze is geen meting van native MX-hardware, energie of extra schakelingen. Een raming voor honderd epochs is geen gemeten honderd-epochlooptijd.
        '''),
        _cell('code', r'''
if not metrics.empty:
    test = metrics[(metrics['phase'] == 'test') & metrics['full_split']]
    if not test.empty:
        fig_loss, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
        axes = axes.ravel()
        for ax, fmt in zip(axes, FORMATS):
            for method in METHODS:
                frame = test[(test['weight_format'] == fmt) & (test['method'] == method)].sort_values('epoch')
                if not frame.empty:
                    ax.plot(frame['epoch'], frame['hard_ce'], marker='o', markersize=4,
                            color=COLORS[method], label=SHORT_LABELS[method])
            ax.set_title(fmt)
            ax.set_xticks(range(1, 6))
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Harde test-CE')
            ax.grid(alpha=0.22)
            if ax.lines:
                ax.legend(frameon=False, fontsize=7)
        axes[-1].axis('off')
        fig_loss.suptitle('Harde test-cross-entropy per formaat')
        fig_loss.tight_layout(rect=[0, 0, 1, 0.94])
        figures['test_hard_ce'] = fig_loss
        plt.show()

timing_rows = []
for method in METHODS:
    folder = ref_dir if method == 'direct5' else RUN_DIR / 'arms' / method
    path = folder / 'training_history.json'
    if not path.is_file():
        continue
    history = json.loads(path.read_text(encoding='utf-8'))
    epochs = history.get('epochs', [])
    durations = [row.get('epoch_seconds') for row in epochs]
    if not all(isinstance(value, (float, int)) and math.isfinite(value) and value >= 0 for value in durations):
        raise ValueError(f'{method}: ongeldige epochtijden.')
    if durations:
        total = sum(durations)
        timing_rows.append({'Methode': SHORT_LABELS[method], 'Opgeslagen epochs': len(durations),
                            'Gemeten train+test (s)': total, 'Gemiddeld per epoch (s)': total / len(durations),
                            'Raming 100 epochs (min)': (100 * total / len(durations)) / 60})
timing = pd.DataFrame(timing_rows)
if not timing.empty:
    display(timing.round(3))
if not metrics.empty:
    display(metrics.sort_values(['method', 'epoch', 'phase', 'weight_format']).reset_index(drop=True))
        '''),
        _cell('markdown', r'''
## Interpretatie en export

- A tegenover B onderzoekt de bronroute van E3M2 onder hetzelfde trainingsprotocol. De distillatieteacher blijft E5M2 in beide armen.
- A en B tegenover de historische directe pilot laten zien wat de invoering van truncatie tijdens deze vijf epochs verandert. Die vergelijking verandert meerdere gewichtsconversies tegelijk en is geen geïsoleerde test van alleen E3M2.
- Een lagere post-hocaccuracy bewijst niet dat truncatietraining niet kan leren. Omgekeerd bewijst een goede vijf-epochscore nog geen gelijkwaardig eindresultaat na honderd epochs.
- Eén vaste seed geeft geen schatting van variatie over onafhankelijke trainingen. De originele CUDA-backendinstellingen blijven behouden; dezelfde seed garandeert geen bitidentieke CUDA-uitvoering.
- Vaste shared-scalecorrecties herstellen de orde van de schaal. Ze reconstrueren de verwijderde exponentbits niet. Deze proef meet geen hardwarekosten.

De optionele cel hieronder schrijft afgeleide tabellen en figuren naar een **nieuwe** analysemap. Ze overschrijft geen meetgegevens. Stuur voor beoordeling de oorspronkelijke `feedback_bundle.zip` van de run terug; de notebookexport is aanvullend.
        '''),
        _cell('code', r'''
EXPORT_FIGURES = False
if EXPORT_FIGURES:
    analysis_dir = RUN_DIR / ('analysis_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    analysis_dir.mkdir(exist_ok=False)
    for name, fig in figures.items():
        fig.savefig(analysis_dir / (name + '.png'), dpi=180, bbox_inches='tight')
        fig.savefig(analysis_dir / (name + '.pdf'), bbox_inches='tight')
    if not comparison.empty:
        comparison.to_csv(analysis_dir / 'epoch5_comparison.csv', index=False)
    if not timing.empty:
        timing.to_csv(analysis_dir / 'timing.csv', index=False)
    if not metrics.empty:
        metrics.to_csv(analysis_dir / 'validated_available_metrics.csv', index=False)
    print('Nieuwe analysemap:', analysis_dir)
else:
    print('Geen bestanden geschreven. Zet EXPORT_FIGURES=True voor een afzonderlijke analysemap.')
        '''),
    ]
    return {'cells': cells, 'metadata': {
        'kernelspec': {'display_name': 'Python (.venv-train)', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.13'},
        'title': 'Vijf MX-formaten — gepaarde truncatietraining, vijf epochs'},
        'nbformat': 4, 'nbformat_minor': 5}


def write_notebook(out):
    out = Path(out)
    reference_dir = out / 'reference_direct5'
    reference_dir.mkdir(parents=True, exist_ok=True)
    for name in REFERENCE_FILES:
        source, destination = ROOT / 'reference_direct5' / name, reference_dir / name
        if source.resolve() == destination.resolve():
            continue
        if destination.exists():
            if destination.read_bytes() != source.read_bytes():
                raise RuntimeError('Bestaande referentiebestemming wijkt af: ' + str(destination))
        else:
            shutil.copy2(source, destination)
    path = out / NOTEBOOK_NAME
    with path.open('x', encoding='utf-8', newline='\n') as file:
        json.dump(build_notebook(out), file, ensure_ascii=False, indent=1)
        file.write('\n')
    return path


if __name__ == '__main__':
    path = ROOT / NOTEBOOK_NAME
    with path.open('x', encoding='utf-8', newline='\n') as file:
        json.dump(build_notebook(), file, ensure_ascii=False, indent=1)
        file.write('\n')
    print(path)
