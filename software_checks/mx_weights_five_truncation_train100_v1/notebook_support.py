"""Portable analysis of independent 100-epoch runs and their later comparison.

Notebook writing and immutable reference copying use only the standard library.
No measured A/B result is embedded in the unexecuted notebook.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
PACKAGE = 'mx_weights_five_truncation_train100_v1'
NOTEBOOK_NAME = 'MX_five_truncation_train100_resultaten.ipynb'
REFERENCE_FILES = ('report.json', 'metrics.csv', 'training_history.json', 'REFERENCE_MANIFEST.json')


def _cell(kind, source):
    value = {'cell_type': kind, 'id': kind[0] + '-' + hashlib.sha256(source.encode()).hexdigest()[:12],
             'metadata': {}, 'source': source.strip().splitlines(keepends=True)}
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def build_notebook(run_dir=None):
    configured = json.dumps(str(Path(run_dir).resolve()), ensure_ascii=False) if run_dir is not None else 'None'
    cells = [
        _cell('markdown', r'''
# Truncatie tijdens gezamenlijke training — afzonderlijke runs van honderd epochs

**A** en **B** zijn twee afzonderlijke gezamenlijke trainingen met vijf MX-gewichtsformaten. Alleen de route naar **E3M2** verschilt: A gebruikt E4M3 → E3M2, B gebruikt E5M2 → E3M2. E5M2 blijft in beide armen de distillatieteacher voor E3M2. Activaties blijven A32.

Elke nieuwe arm begint vanaf nul. A en B worden met afzonderlijke commando's gestart; de pc mag na een voltooide arm worden uitgezet. De opdracht `compare` voegt de beschikbare voltooide runs later samen zonder training te starten.

**Vast eindpunt:** epoch 100, zonder selectie van een beste testepoch. Deze notebook ondersteunt een afzonderlijke arm, een gedeeltelijke run, een technische check en de volledige A/B-vergelijking. Bij één arm verschijnt alleen die arm met de historische directe honderd-epochreferentie. Een ontbrekende tweede arm wordt niet ingevuld.

Dit is onderzoek met één vaste seed per arm. Een technische PASS vereist correcte uitvoering, niet een minimumaccuracy. De notebook start geen training en overschrijft geen ruwe onderzoeksgegevens.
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
    from IPython.display import display
except ImportError:
    display = print

# Gebruik de resultaatmap van één training, check of vergelijking.
RUN_DIR = None
CONFIGURED_RUN_DIR = ''' + configured + r'''
PACKAGE = 'mx_weights_five_truncation_train100_v1'
FORMATS = ['E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1']
BITS = dict(zip(FORMATS, [8, 8, 6, 6, 4]))
METHODS = ['direct100', 'A', 'B']
LABELS = {'direct100': 'Direct\n(historisch)', 'A': 'A\nE4M3 → E3M2', 'B': 'B\nE5M2 → E3M2'}
SHORT_LABELS = {'direct100': 'Direct (historisch)', 'A': 'A: E3M2 uit E4M3', 'B': 'B: E3M2 uit E5M2'}
COLORS = {'direct100': '#747d8c', 'A': '#1768ac', 'B': '#c45119'}
EXPECTED_N = {'train': 73257, 'test': 26032}
END_EPOCH = 100

def is_run(path):
    try:
        value = json.loads((path / 'report.json').read_text(encoding='utf-8'))
        return value.get('package') == PACKAGE and value.get('command') in ('check', 'train', 'compare')
    except (OSError, ValueError):
        return False

if RUN_DIR is not None:
    RUN_DIR = Path(RUN_DIR).expanduser().resolve()
else:
    local = Path.cwd().resolve()
    configured = Path(CONFIGURED_RUN_DIR).resolve() if CONFIGURED_RUN_DIR else None
    # An extracted local bundle takes precedence over a now-stale absolute path.
    if is_run(local):
        RUN_DIR = local
    elif configured is not None and is_run(configured):
        RUN_DIR = configured
    else:
        candidates = set()
        for base in (local, *local.parents):
            collection = base / 'mx_runs' / PACKAGE
            if collection.is_dir():
                candidates.update(p.resolve() for p in collection.iterdir() if p.is_dir() and is_run(p))
        if len(candidates) == 1:
            RUN_DIR = candidates.pop()
        else:
            listed = '\n'.join(str(p) for p in sorted(candidates)) or '(geen gevonden)'
            raise FileNotFoundError('Geen eenduidige resultaatmap. Vul RUN_DIR expliciet in. Kandidaten:\n' + listed)
if not is_run(RUN_DIR):
    raise ValueError(f'{RUN_DIR} bevat geen resultaatrapport van deze honderd-epochproef.')
report = json.loads((RUN_DIR / 'report.json').read_text(encoding='utf-8'))
command = report['command']
pair_path = RUN_DIR / 'paired_report.json'
pair = json.loads(pair_path.read_text(encoding='utf-8')) if pair_path.is_file() else {}
arm_reports, arm_folders = {}, {}
if command == 'train':
    arm = report.get('arm')
    if arm not in ('A', 'B'):
        raise ValueError('Afzonderlijk trainingsrapport mist een geldige armnaam.')
    arm_reports[arm], arm_folders[arm] = report, RUN_DIR
elif command == 'compare':
    for arm in ('A', 'B'):
        folder = RUN_DIR / 'arms' / arm
        path = folder / 'report.json'
        if path.is_file():
            arm_reports[arm] = json.loads(path.read_text(encoding='utf-8'))
            arm_folders[arm] = folder
print('Geselecteerde resultaatmap:', RUN_DIR)
print('Opdracht:', command, '| status:', report.get('status', 'ontbreekt'))
print('Beschikbare nieuwe armen:', ', '.join(arm_reports) or 'geen')
if command == 'train':
    print('Dit is één afzonderlijke arm. Gebruik later compare voor de gecontroleerde A/B-vergelijking.')
if report.get('synthetic_fixture_only') or any(r.get('synthetic_fixture_only') for r in arm_reports.values()):
    print('ONTWIKKELFIXTURE: de nieuwe waarden zijn synthetisch; geen onderzoeksresultaten.')
if report.get('resume_command_powershell'):
    print('Opgeslagen hervatcommando:', report['resume_command_powershell'])
        '''),
        _cell('markdown', r'''
## Routes en trainingsdoelen

| Formaat | Route A | Route B | Nominale scalefactor t.o.v. bron | Trainingsdoel |
|---|---|---|---:|---|
| E4M3 | Direct uit `G(W)` | Direct uit `G(W)` | Direct bepaald | Echte labels |
| E5M2 | Direct uit `G(W)` | Direct uit `G(W)` | Direct bepaald | Echte labels |
| E2M3 | E4M3 → E2M3 | E4M3 → E2M3 | ×64 | Losgekoppelde E4M3-kansen |
| E3M2 | E4M3 → E3M2 | E5M2 → E3M2 | A: ×16; B: ×2048 | Losgekoppelde **E5M2**-kansen in beide armen |
| E2M1 | E4M3 → E2M3 → E2M1 | E4M3 → E2M3 → E2M1 | ×64 totaal | ½ E2M3-kansen + ½ E3M2-kansen, losgekoppeld |

De bronschalen worden uit de actuele `G(W)` bepaald. De doelcodes en hun schalen ontstaan vervolgens door de bestaande integerconversies met vaste schaalexponent-offsets. Er zijn geen onafhankelijk geleerde schalen. Het bestaande beleid voor begrenzing en nulblokken blijft gelden.

Elke minibatch heeft vijf forward/backward-passes en één Adam-update met de som van de vijf losses. Alle lossgewichten zijn 1, temperatuur is 1. E2M1 draagt eenmaal bij. Eén identity-STE geldt over de volledige quantisatie- en truncatieroute; de oorspronkelijke afgeleide van `G(W)` blijft behouden.

De learningrate is 0,001 in epochs 1–50, 0,0001 in 51–75, 0,00001 in 76–90 en 0,000001 in 91–100. Verticale lijnen bij 50, 75 en 90 markeren de epochgrenzen waarna de learningrate daalt.
        '''),
        _cell('markdown', r'''
## Gegevenscontrole en volledigheid

De historische directe honderd-epochreferentie wordt uitsluitend uit `reference_direct100/` gelezen nadat de manifesthashes zijn gecontroleerd. Nieuwe accuracies worden uit de opgeslagen correcte aantallen en noemers herberekend. Ontbrekende epochs worden niet ingevuld.

Een volledige vergelijking vereist twee geslaagde honderd-epochruns én de controles uit `compare`. Een geslaagde afzonderlijke arm mag wel op epoch 100 met de historische directe referentie worden vergeleken. Bij een fout na epoch 100 blijft het primaire eindpunt geblokkeerd totdat die run technisch is afgerond.
        '''),
        _cell('code', r'''
notes = []
def read_metrics(path, method):
    if not path.is_file():
        notes.append(f'{SHORT_LABELS[method]}: geen metrics.csv beschikbaar.')
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        notes.append(f'{SHORT_LABELS[method]}: leeg meetbestand; geen metingen ingevuld.')
        return pd.DataFrame()
    if frame.empty:
        notes.append(f'{SHORT_LABELS[method]}: lege meettabel.')
        return frame
    required = {'epoch', 'phase', 'weight_format', 'weight_bits', 'activation_bits', 'n', 'correct1',
                'correct5', 'top1_percent', 'top5_percent', 'objective_loss', 'hard_ce', 'lr'}
    if required - set(frame):
        raise ValueError(f'{method}: ontbrekende meetvelden: {sorted(required - set(frame))}')
    if not set(frame.weight_format).issubset(FORMATS) or not set(frame.phase).issubset(EXPECTED_N):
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
    if not frame.epoch.between(1, END_EPOCH).all():
        raise ValueError(f'{method}: epoch buiten 1–100.')
    if not (frame.activation_bits == 32).all() or not (frame.weight_bits == frame.weight_format.map(BITS)).all():
        raise ValueError(f'{method}: onjuist formaat-/activatiebeleid.')
    if not ((frame.n > 0) & (frame.correct1 >= 0) & (frame.correct1 <= frame.correct5) & (frame.correct5 <= frame.n)).all():
        raise ValueError(f'{method}: ongeldige tellingen.')
    if not (frame[['objective_loss', 'hard_ce']] >= 0).all().all() or not (frame.lr > 0).all():
        raise ValueError(f'{method}: ongeldige loss of learningrate.')
    frame['accuracy_from_counts'] = 100.0 * frame.correct1 / frame.n
    if not ((frame.accuracy_from_counts - frame.top1_percent).abs() < 1e-6).all():
        raise ValueError(f'{method}: accuracy wijkt af van de tellingen.')
    if not ((100.0 * frame.correct5 / frame.n - frame.top5_percent).abs() < 1e-6).all():
        raise ValueError(f'{method}: top5-accuracy wijkt af van de tellingen.')
    expected_lr = frame.epoch.map(lambda e: .001 if e <= 50 else (.0001 if e <= 75 else (.00001 if e <= 90 else .000001)))
    if not ((frame.lr - expected_lr).abs() < 1e-14).all():
        raise ValueError(f'{method}: afwijkende learningrateplanning.')
    frame['full_split'] = frame.n == frame.phase.map(EXPECTED_N)
    if not frame.full_split.all():
        notes.append(f'{SHORT_LABELS[method]}: onvolledige of synthetische splits worden niet als volledige SVHN-epoch getoond.')
    frame['method'] = method
    return frame

def complete_hundred(frame):
    expected = {(e, phase, fmt) for e in range(1, 101) for phase in EXPECTED_N for fmt in FORMATS}
    return (not frame.empty and len(frame) == 1000 and bool(frame.full_split.all())
            and set(frame[['epoch', 'phase', 'weight_format']].itertuples(index=False, name=None)) == expected)

reference_ok, reference_report = False, {}
reference = pd.DataFrame()
ref_dir = RUN_DIR / 'reference_direct100'
identity_path = ref_dir / 'REFERENCE_MANIFEST.json'
if identity_path.is_file():
    identity = json.loads(identity_path.read_text(encoding='utf-8'))
    for name in ('metrics.csv', 'report.json', 'training_history.json'):
        item = identity.get('files', {}).get(name, {})
        expected_hash = item if isinstance(item, str) else item.get('sha256')
        path = ref_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError('Historisch referentiebestand ontbreekt of is gewijzigd: ' + name)
    reference_report = json.loads((ref_dir / 'report.json').read_text(encoding='utf-8'))
    if (reference_report.get('status') != 'PASS' or reference_report.get('completed_epochs') != 100
            or reference_report.get('config', {}).get('truncation') is not False):
        raise ValueError('Historische bron bevestigt geen directe honderd-epochtraining.')
    reference = read_metrics(ref_dir / 'metrics.csv', 'direct100')
    if not complete_hundred(reference):
        raise ValueError('Historische bron mist volledige meetrijen voor epochs 1–100.')
    reference_ok = True
    print('Historische bronrun:', identity.get('source_run_id', reference_report.get('output_directory')))
    print('SHA-256 bronbundel:', identity.get('source_feedback_sha256', 'niet opgegeven'))
else:
    notes.append('Referentiemanifest ontbreekt; geen primaire vergelijking met direct beschikbaar.')
frames = {'direct100': reference}
for arm in ('A', 'B'):
    frames[arm] = read_metrics(arm_folders[arm] / 'metrics.csv', arm) if arm in arm_folders else pd.DataFrame()
available = [frame for frame in frames.values() if not frame.empty]
metrics = pd.concat(available, ignore_index=True) if available else pd.DataFrame()
for method in METHODS:
    print(f'{SHORT_LABELS[method]}: {len(frames[method])} beschikbare meetrijen.')
for note in notes:
    print('LET OP:', note)

check_labels = {
    'arm_labels_correct': 'Correcte armidentiteit',
    'both_arms_completed': 'Beide armen honderd epochs voltooid',
    'same_initialization_state': 'Dezelfde initiële modelstaat',
    'same_initial_rng': 'Dezelfde RNG-toestand bij trainingsstart',
    'same_protocol_except_E3M2_route': 'Gelijk protocol buiten E3M2-route',
    'same_environment': 'Dezelfde software- en hardwareomgeving',
    'same_execution_settings': 'Dezelfde uitvoeringsinstellingen',
    'same_dataset': 'Dezelfde datasetbestanden en selectie',
    'same_transforms': 'Dezelfde beeldvoorbewerking',
    'same_source': 'Dezelfde upstreambron',
    'expected_routes': 'De afgesproken routes',
    'same_train_test_orders': 'Dezelfde beeldvolgorden per epoch',
    'same_epoch_rng_states': 'Dezelfde RNG-toestanden op epochgrenzen',
    'same_package': 'Dezelfde pakketversie',
    'expected_training_protocol': 'Het afgesproken honderd-epochprotocol',
    'full_epoch_evidence_verified': 'Alle epochbestanden gecontroleerd',
    'metric_history_agreement': 'Metrics komen overeen met de geschiedenis',
    'expected_training_counts_lr_schedule': 'Correcte aantallen en learningrates',
}
pair_checks = pair.get('checks', {})
checks_ok = (bool(pair_checks) and all(pair_checks.get(key) is True for key in check_labels)
             and all(value is True for value in pair_checks.values()))
if command == 'compare':
    all_keys = list(check_labels) + [key for key in pair_checks if key not in check_labels]
    display(pd.DataFrame([{'Controle A/B': check_labels.get(key, key),
        'Uitkomst': 'PASS' if pair_checks.get(key) is True else ('FAIL' if pair_checks.get(key) is False else 'Niet beschikbaar')}
        for key in all_keys]))
    historical = pair.get('historical_reference_compatibility', {})
    historical_rows = []
    for key, value in historical.items():
        if isinstance(value, bool):
            historical_rows.append({'Arm': 'A/B-context', 'Historische context': key, 'Gelijk': value})
        elif isinstance(value, dict):
            historical_rows.extend({'Arm': key, 'Historische context': subkey, 'Gelijk': flag}
                for subkey, flag in value.items() if isinstance(flag, bool))
    if historical_rows:
        print('Aanvullende historische context; verschillen hierin zijn geen zelfstandige A/B-afkeur.')
        display(pd.DataFrame(historical_rows))
elif command == 'train' and reference_ok:
    arm = report['arm']
    historical_rows = [
        {'Historische context': 'Dezelfde geregistreerde initialisatie', 'Gelijk': report.get('initialization_state_sha256') == reference_report.get('initialization_state_sha256')},
        {'Historische context': 'Dezelfde omgeving', 'Gelijk': report.get('environment') == reference_report.get('environment')},
        {'Historische context': 'Dezelfde uitvoeringsinstellingen', 'Gelijk': report.get('execution_settings') == reference_report.get('execution_settings')},
    ]
    display(pd.DataFrame(historical_rows))
        '''),
        _cell('markdown', r'''
## Vast eindpunt: epoch 100

Bij `train` toont deze sectie uitsluitend de voltooide eigen arm tegenover de historische directe referentie. Bij `compare` verschijnen A en B pas als beide volledig geslaagd zijn en alle controles van de koppeling slagen. De vergelijking gebruikt nooit een eerder of best scorend epoch als vervanging voor epoch 100.

Verschillen zijn **procentpunten**. Een vergelijking met direct verandert meerdere gewichtsconversies tegelijk. De gecontroleerde vergelijking A tegenover B onderzoekt specifiek de bronroute van E3M2.
        '''),
        _cell('code', r'''
completed_arms = [arm for arm in ('A', 'B') if arm in arm_reports
    and arm_reports[arm].get('status') == 'PASS'
    and arm_reports[arm].get('completed_epochs') == 100
    and complete_hundred(frames[arm])]
pair_ready = (command == 'compare' and report.get('status') == 'PASS'
              and pair.get('status') == 'PASS' and checks_ok and reference_ok
              and completed_arms == ['A', 'B'])
single_ready = (command == 'train' and report.get('status') == 'PASS' and reference_ok
                and completed_arms == [report.get('arm')])
primary_ready = pair_ready or single_ready
endpoint_methods = ['direct100'] + (['A', 'B'] if pair_ready else completed_arms if single_ready else [])
endpoint, comparison, fig_endpoint = pd.DataFrame(), pd.DataFrame(), None
if primary_ready:
    endpoint = metrics[(metrics.epoch == 100) & (metrics.phase == 'test')
                       & metrics.full_split & metrics.method.isin(endpoint_methods)].copy()
    score = endpoint.pivot(index='weight_format', columns='method', values='accuracy_from_counts').loc[FORMATS, endpoint_methods]
    counts = endpoint.pivot(index='weight_format', columns='method', values='correct1').loc[FORMATS, endpoint_methods]
    comparison = pd.DataFrame({'Formaat': FORMATS, 'Direct (%)': score.direct100.values})
    for arm in endpoint_methods[1:]:
        comparison[arm + ' (%)'] = score[arm].values
        comparison[arm + ' − direct (pp)'] = (score[arm] - score.direct100).values
    if pair_ready:
        comparison['B − A (pp)'] = (score.B - score.A).values
    display(comparison.round(6))
    counts = counts.rename(columns={method: SHORT_LABELS[method] + ' correct' for method in endpoint_methods}).reset_index()
    counts['Testbeelden per score'] = 26032
    display(counts)
    fig_endpoint, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    axes = axes.ravel()
    ymin, ymax = max(0, math.floor(float(score.min().min()) - 3)), min(100, math.ceil(float(score.max().max()) + 3))
    for ax, fmt in zip(axes, FORMATS):
        for position, method in enumerate(endpoint_methods):
            value = float(score.loc[fmt, method])
            ax.scatter(position, value, color=COLORS[method], marker='o', s=48, zorder=3)
            ax.annotate(f'{value:.3f}%', (position, value), xytext=(0, 9), textcoords='offset points',
                        ha='center', fontsize=9, color=COLORS[method])
        ax.set_title(f'{fmt} · W{BITS[fmt]}/A32')
        ax.set_xticks(range(len(endpoint_methods)), [LABELS[m] for m in endpoint_methods], fontsize=8)
        ax.set_xlim(-0.45, len(endpoint_methods) - .55)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel('Testaccuracy (%)')
        ax.grid(axis='y', alpha=.22)
    axes[-1].axis('off')
    suffix = 'A en B' if pair_ready else completed_arms[0] + ' afzonderlijk'
    fig_endpoint.suptitle('SVHN · epoch 100 · ' + suffix + ' tegenover de directe referentie', fontsize=13)
    fig_endpoint.tight_layout(rect=[0, 0, 1, .94])
    plt.show()
else:
    print('Geen bevestigd primair eindpunt beschikbaar.')
    print('Hoofdstatus:', report.get('status'), '| referentie geldig:', reference_ok)
    for arm in ('A', 'B'):
        print(arm, '| status:', arm_reports.get(arm, {}).get('status', 'niet aanwezig'),
              '| opgeslagen epochs:', arm_reports.get(arm, {}).get('completed_epochs', 0))
    if command == 'compare':
        print('Vergelijkingsstatus:', pair.get('status', 'ontbreekt'), '| koppeling volledig:', checks_ok)
        '''),
        _cell('markdown', r'''
## Leerverloop per formaat

Elke methode heeft een vaste kleur en ronde markers. Alle beschikbare meetpunten worden met een lijn verbonden; markers staan op geselecteerde epochgrenzen en percentages bij de laatste aanwezige metingen. De verticale lijnen tonen de grenzen 50, 75 en 90. Bij een gedeeltelijke training wordt de historische curve beperkt tot het beschikbare nieuwe tijdvenster.

Een mislukte of gepauzeerde run behoudt haar beschikbare curves, met een expliciete aanduiding dat het eindpunt niet bevestigd is. De curves van één afzonderlijke arm geven geen vergelijking met de nog niet ingelezen andere arm.
        '''),
        _cell('code', r'''
figures = {}
if fig_endpoint is not None:
    figures['epoch100_accuracies'] = fig_endpoint
new_ends = [int(frames[arm].epoch.max()) for arm in ('A', 'B') if not frames[arm].empty]
plot_end_epoch = max(new_ends) if new_ends else 100
if not metrics.empty:
    for phase, title in [('test', 'Testaccuracy'), ('train', 'Trainingsaccuracy')]:
        data = metrics[(metrics.phase == phase) & metrics.full_split & (metrics.epoch <= plot_end_epoch)]
        if data.empty:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
        axes = axes.ravel()
        ymin = max(0, math.floor(float(data.accuracy_from_counts.min()) - 4))
        ymax = min(100, math.ceil(float(data.accuracy_from_counts.max()) + 4))
        for ax, fmt in zip(axes, FORMATS):
            for method, offset in [('direct100', 20), ('A', 7), ('B', -12)]:
                frame = data[(data.weight_format == fmt) & (data.method == method)].sort_values('epoch')
                if frame.empty:
                    continue
                mark = [i for i, e in enumerate(frame.epoch) if e in (1, 50, 75, 90, 100) or i == len(frame) - 1]
                ax.plot(frame.epoch, frame.accuracy_from_counts, color=COLORS[method], marker='o',
                        markersize=4, markevery=mark, linewidth=1.3, label=SHORT_LABELS[method])
                last = frame.iloc[-1]
                ax.annotate(f'{last.accuracy_from_counts:.2f}%', (last.epoch, last.accuracy_from_counts),
                            xytext=(0, offset), textcoords='offset points', ha='center', fontsize=8, color=COLORS[method])
            for milestone in (50, 75, 90):
                if milestone <= plot_end_epoch:
                    ax.axvline(milestone, color='#808080', linestyle=':', linewidth=.8, alpha=.6)
            ax.set_title(f'{fmt} · W{BITS[fmt]}/A32')
            ax.set_xlim(.5, plot_end_epoch + max(.5, plot_end_epoch * .05))
            ax.set_ylim(ymin, ymax)
            ax.set_xlabel('Epoch')
            ax.tick_params(axis='x', labelbottom=True)
            ax.set_ylabel('Accuracy (%)')
            ax.grid(alpha=.2)
            ax.legend(frameon=False, fontsize=7)
        axes[-1].axis('off')
        suffix = '' if primary_ready else ' · beschikbare metingen; eindpunt niet bevestigd'
        fig.suptitle(title + ' per formaat' + suffix, fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, .94])
        figures[phase + '_accuracy_curves'] = fig
        plt.show()
        '''),
        _cell('markdown', r'''
## Harde test-loss en looptijd

De harde test-cross-entropy vergelijkt elke modus met de echte labels. De zachte trainingsloss hangt ook af van haar veranderende teacherverdeling; de absolute hoogte daarvan is niet zonder meer tussen verschillende teachers vergelijkbaar.

De tijden hieronder zijn de gemeten train- en testfasen, inclusief software-emulatie en instrumentatie. Ze zijn geen meting van native MX-hardware of energie. Bij een hervatte run omvat de epochgeschiedenis ook de overgenomen voltooide epochs. Een raming voor honderd epochs verschijnt alleen voor een onvoltooide reeks.
        '''),
        _cell('code', r'''
if not metrics.empty:
    data = metrics[(metrics.phase == 'test') & metrics.full_split & (metrics.epoch <= plot_end_epoch)]
    if not data.empty:
        fig_loss, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
        axes = axes.ravel()
        for ax, fmt in zip(axes, FORMATS):
            for method in METHODS:
                frame = data[(data.weight_format == fmt) & (data.method == method)].sort_values('epoch')
                if frame.empty:
                    continue
                mark = [i for i, e in enumerate(frame.epoch) if e in (1, 50, 75, 90, 100) or i == len(frame) - 1]
                ax.plot(frame.epoch, frame.hard_ce, marker='o', markevery=mark, markersize=4,
                        linewidth=1.3, color=COLORS[method], label=SHORT_LABELS[method])
            for milestone in (50, 75, 90):
                if milestone <= plot_end_epoch:
                    ax.axvline(milestone, color='#808080', linestyle=':', linewidth=.8, alpha=.6)
            ax.set_title(fmt)
            ax.set_xlabel('Epoch')
            ax.tick_params(axis='x', labelbottom=True)
            ax.set_ylabel('Harde test-CE')
            ax.grid(alpha=.2)
            ax.legend(frameon=False, fontsize=7)
        axes[-1].axis('off')
        fig_loss.suptitle('Harde test-cross-entropy per formaat')
        fig_loss.tight_layout(rect=[0, 0, 1, .94])
        figures['test_hard_ce'] = fig_loss
        plt.show()

timing_rows = []
for method in METHODS:
    folder = ref_dir if method == 'direct100' else arm_folders.get(method)
    if folder is None or not (folder / 'training_history.json').is_file():
        continue
    history = json.loads((folder / 'training_history.json').read_text(encoding='utf-8'))
    epochs = history.get('epochs', [])
    durations = [row.get('epoch_seconds') for row in epochs]
    if not all(isinstance(v, (float, int)) and math.isfinite(v) and v >= 0 for v in durations):
        raise ValueError(f'{method}: ongeldige epochtijden.')
    if durations:
        total = sum(durations)
        timing_rows.append({'Methode': SHORT_LABELS[method], 'Opgeslagen epochs': len(durations),
            'Gemeten train+test (min)': total / 60, 'Gemiddeld per epoch (s)': total / len(durations),
            'Raming 100 epochs (uur)': (100 * total / len(durations)) / 3600 if len(durations) < 100 else None})
timing = pd.DataFrame(timing_rows)
if not timing.empty:
    display(timing.round(3))
if not metrics.empty:
    display(metrics.sort_values(['method', 'epoch', 'phase', 'weight_format']).reset_index(drop=True))

scope_path = RUN_DIR / 'bundle_scope.json'
sources_path = RUN_DIR / 'comparison_sources.json'
if command == 'compare':
    print('De vergelijkingsbundel is compact. De volledige oorspronkelijke armruns blijven het ruwe archief.')
    for path in (scope_path, sources_path):
        if path.is_file():
            print('Beschrijving van bronnen/bundelinhoud:', path.name)
        '''),
        _cell('markdown', r'''
## Interpretatie en optionele export

- A tegenover B onderzoekt de E3M2-bronroute bij hetzelfde trainingsprotocol. De teacher blijft E5M2.
- E2M1 gebruikt in beide armen de keten E4M3 → E2M3 → E2M1. Een E2M1-verschil kan doorwerken via gedeelde mastergewichten en de bijdrage van E3M2 aan het teacherdoel.
- De historische directe referentie is een eerdere afzonderlijke honderd-epochtraining. De vergelijking met direct verandert meerdere conversies tegelijk.
- Eén seed geeft geen schatting van variatie over onafhankelijke trainingen. De oorspronkelijke CUDA-instellingen blijven behouden; dezelfde seed of checkpoint garandeert geen bitidentieke CUDA-uitvoering.
- Vaste shared-scalecorrecties reconstrueren de verwijderde exponentbits niet. Deze proef meet geen hardwarekosten.

De optionele cel schrijft afgeleide tabellen en figuren naar een nieuwe analysemap. Bewaar de volledige oorspronkelijke armrunmappen, vooral voor hervatten en aanvullend onderzoek. De compacte vergelijkingsbundel vervangt deze mappen niet.
        '''),
        _cell('code', r'''
EXPORT_FIGURES = False
if EXPORT_FIGURES:
    analysis_dir = RUN_DIR / ('analysis_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    analysis_dir.mkdir(exist_ok=False)
    for name, figure in figures.items():
        figure.savefig(analysis_dir / (name + '.png'), dpi=180, bbox_inches='tight')
        figure.savefig(analysis_dir / (name + '.pdf'), bbox_inches='tight')
    if not comparison.empty:
        comparison.to_csv(analysis_dir / 'epoch100_comparison.csv', index=False)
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
        'title': 'Vijf MX-formaten — afzonderlijke truncatietrainingen van honderd epochs'},
        'nbformat': 4, 'nbformat_minor': 5}


def write_notebook(out):
    out = Path(out)
    reference_dir = out / 'reference_direct100'
    reference_dir.mkdir(parents=True, exist_ok=True)
    for name in REFERENCE_FILES:
        source, destination = ROOT / 'reference_direct100' / name, reference_dir / name
        if source.resolve() == destination.resolve():
            continue
        if destination.exists():
            if destination.read_bytes() != source.read_bytes():
                raise RuntimeError('Bestaande referentiebestemming wijkt af: ' + str(destination))
        else:
            shutil.copy2(source, destination)
    path = out / NOTEBOOK_NAME
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(build_notebook(out), handle, ensure_ascii=False, indent=1)
        handle.write('\n')
    return path


if __name__ == '__main__':
    path = ROOT / NOTEBOOK_NAME
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(build_notebook(), handle, ensure_ascii=False, indent=1)
        handle.write('\n')
    print(path)
