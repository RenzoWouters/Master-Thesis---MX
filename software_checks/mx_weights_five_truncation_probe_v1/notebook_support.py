"""Self-contained, unexecuted notebook for the five-format truncation probe.

Current results are read from a new run folder. Original source evidence is
copied byte for byte; no research measurements are invented or overwritten.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK_NAME = 'MX_five_truncation_probe_resultaten.ipynb'
FORMATS = ('E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1')
EXPECTED = [
    {'variant': 'direct_' + name, 'group': 'direct', 'route': [name],
     'source_format': name, 'target_format': name, 'scale_exponent_delta': 0,
     'label': 'Direct ' + name} for name in FORMATS
] + [
    {'variant': 'single_E4M3_E2M3', 'group': 'single', 'route': ['E4M3', 'E2M3'],
     'source_format': 'E4M3', 'target_format': 'E2M3', 'scale_exponent_delta': 6,
     'label': 'E4M3 → E2M3'},
    {'variant': 'single_E2M3_E2M1', 'group': 'single', 'route': ['E2M3', 'E2M1'],
     'source_format': 'E2M3', 'target_format': 'E2M1', 'scale_exponent_delta': 0,
     'label': 'E2M3 → E2M1\n(directe E2M3-bron)'},
    {'variant': 'single_E5M2_E3M2', 'group': 'single', 'route': ['E5M2', 'E3M2'],
     'source_format': 'E5M2', 'target_format': 'E3M2', 'scale_exponent_delta': 11,
     'label': 'E5M2 → E3M2'},
    {'variant': 'single_E4M3_E3M2', 'group': 'single', 'route': ['E4M3', 'E3M2'],
     'source_format': 'E4M3', 'target_format': 'E3M2', 'scale_exponent_delta': 4,
     'label': 'E4M3 → E3M2'},
    {'variant': 'single_E3M2_E2M1', 'group': 'single', 'route': ['E3M2', 'E2M1'],
     'source_format': 'E3M2', 'target_format': 'E2M1', 'scale_exponent_delta': 2,
     'label': 'E3M2 → E2M1\n(directe E3M2-bron)'},
    {'variant': 'chain_E4M3_E2M3_E2M1', 'group': 'chain',
     'route': ['E4M3', 'E2M3', 'E2M1'], 'source_format': 'E4M3',
     'target_format': 'E2M1', 'scale_exponent_delta': 6,
     'label': 'E4M3 → E2M3 → E2M1'},
    {'variant': 'chain_E4M3_E3M2_E2M1', 'group': 'chain',
     'route': ['E4M3', 'E3M2', 'E2M1'], 'source_format': 'E4M3',
     'target_format': 'E2M1', 'scale_exponent_delta': 6,
     'label': 'E4M3 → E3M2 → E2M1'},
    {'variant': 'chain_E5M2_E3M2_E2M1', 'group': 'chain',
     'route': ['E5M2', 'E3M2', 'E2M1'], 'source_format': 'E5M2',
     'target_format': 'E2M1', 'scale_exponent_delta': 13,
     'label': 'E5M2 → E3M2 → E2M1'},
]


def _cell(kind: str, source: str) -> dict:
    cell = {'cell_type': kind,
            'id': kind[0] + '-' + hashlib.sha256(source.encode()).hexdigest()[:12],
            'metadata': {}, 'source': source.strip().splitlines(keepends=True)}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    return cell


def build_notebook(run_dir: Path | None = None) -> dict:
    configured = json.dumps(str(run_dir.resolve()) if run_dir is not None else '.', ensure_ascii=False)
    cells = [
        _cell('markdown', r'''
# Vijf MX-gewichtsformaten — numerieke en post-hoctruncatieproef

**Onderzoeksvraag:** wat doet zuivere bitselectie met vaste shared-scalecorrecties met de gewichtswaarden en SVHN-accuracy van het bestaande vijf-formaatmodel?

SVHN · CNN-8 (`svhnq`, expand=2) · vast checkpoint epoch 100 · A32 · MX-blokken van 32 · batch 128 · alle 26.032 officiële testbeelden.

Er zijn **dertien afzonderlijk geëvalueerde varianten**: vijf directe controles, vijf omzettingen van één stap en drie volledige 8 → 6 → 4-bitketens. Beide E4M3-ketens staan expliciet in de resultaten. Hun verwachte gelijkheid is een controle van de routes, geen onafhankelijke herhaling van het experiment.

De modelparameters en BatchNorm-statistieken blijven vast. Elke variant gebruikt de BatchNorm-bank van zijn **doelformaat**. De proef voert geen training of BatchNorm-herkalibratie uit. Truncatie gebruikt uitsluitend broncodes en hun shared scale.

Een technische PASS betekent dat de afgesproken proef correct is uitgevoerd. De accuracy mag daarbij lager zijn dan die van de directe referentie.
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

RUN_DIR = Path(''' + configured + ''').resolve()
EXPECTED = ''' + json.dumps(EXPECTED, ensure_ascii=False) + r'''
FORMATS = ['E4M3', 'E5M2', 'E2M3', 'E3M2', 'E2M1']
EXPECTED_BY_ID = {row['variant']: row for row in EXPECTED}
EXPECTED_IDS = list(EXPECTED_BY_ID)
report_path = RUN_DIR / 'report.json'
if not report_path.is_file():
    raise FileNotFoundError(f'Geen report.json in {RUN_DIR}. Vul RUN_DIR in met de resultaatmap.')
report = json.loads(report_path.read_text(encoding='utf-8'))
metrics_file = RUN_DIR / 'metrics.csv'
metrics = pd.read_csv(metrics_file) if metrics_file.is_file() else pd.DataFrame()
print('Resultaatmap:', RUN_DIR)
print('Opdracht:', report.get('command'), '| status:', report.get('status'))
print('Voltooide testbeelden:', report.get('completed_examples', 0))
if report.get('synthetic_fixture_only'):
    print('ONTWIKKELFIXTURE: synthetische nieuwe waarden; geen onderzoeksresultaten.')
        '''),
        _cell('markdown', r'''
## De vijf omzettingen

| Omzetting | Verwijderde bits | Schaalexponent-offset | Factor |
|---|---|---:|---:|
| E4M3 → E2M3 | Twee laagste exponentbits | +6 | ×64 |
| E2M3 → E2M1 | Twee laagste mantissabits | +0 | ×1 |
| E5M2 → E3M2 | Twee laagste exponentbits | +11 | ×2048 |
| E4M3 → E3M2 | Laagste exponentbit en laagste mantissabit | +4 | ×16 |
| E3M2 → E2M1 | Laagste exponentbit en laagste mantissabit | +2 | ×4 |

De vaste offsets volgen uit het bestaande projectschaalbeleid. Ze herstellen de schaalorde; de weggegooide exponentinformatie blijft verloren. De schaalexponent wordt begrensd tot het eindige E8M0-bereik. Een doelblok met uitsluitend nulmagnitudes krijgt de canonieke schaal 1. Deze grensgevallen worden geteld en numeriek gecontroleerd.

De volledige ketens hebben totale offsets +6, +6 en +13. De twee E4M3-ketens houden hetzelfde teken, dezelfde twee hoogste exponentbits en dezelfde hoogste mantissabit over.
        '''),
        _cell('markdown', r'''
## Controle van bron en meettabel

De originele vijf-formaatreferentie is afzonderlijk opgenomen in `reference_data/`. Haar waarden worden alleen als broncontrole gebruikt. Nieuwe post-hocscores komen uitsluitend uit `metrics.csv` van deze run.

Ontbrekende, gedeeltelijke of mislukte evaluaties krijgen geen primaire accuracyfiguur. Ruwe diagnostiek blijft zichtbaar. Een lage maar geldige accuracy wordt wel getoond.
        '''),
        _cell('code', r'''
validation_notes = []
reference = pd.DataFrame()
reference_ok = False
identity_path = RUN_DIR / 'reference_data' / 'SOURCE_INPUTS.json'
reference_path = RUN_DIR / 'reference_data' / 'metrics_epoch_00100.csv'
reference_report_path = RUN_DIR / 'reference_data' / 'report.json'
if all(path.is_file() for path in [identity_path, reference_path, reference_report_path]):
    identity = json.loads(identity_path.read_text(encoding='utf-8'))
    source_report = json.loads(reference_report_path.read_text(encoding='utf-8'))
    for name, path in [('metrics_epoch_00100.csv', reference_path), ('report.json', reference_report_path)]:
        expected_hash = identity.get('files', {}).get(name, {}).get('sha256')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError('De bronreferentie wijkt af van haar opgeslagen hash: ' + name)
    if (identity.get('source_epoch') != 100 or source_report.get('completed_epochs') != 100
            or source_report.get('status') != 'PASS'
            or source_report.get('config', {}).get('truncation') is not False):
        raise ValueError('De opgenomen bron bevestigt geen directe vijf-formaatrun op epoch 100.')
    reference = pd.read_csv(reference_path)
    reference = reference[(reference['phase'] == 'test') & (reference['epoch'] == 100)].copy()
    if (len(reference) != 5 or set(reference['weight_format']) != set(FORMATS)
            or reference['weight_format'].duplicated().any()):
        raise ValueError('De bron bevat geen vijf unieke epoch-100-testmetingen.')
    for field in ['n', 'correct1', 'correct5', 'top1_percent', 'top5_percent']:
        reference[field] = pd.to_numeric(reference[field], errors='raise')
        if not reference[field].map(math.isfinite).all():
            raise ValueError('Niet-eindige bronwaarde: ' + field)
    for field in ['n', 'correct1', 'correct5']:
        if not (reference[field] == reference[field].round()).all():
            raise ValueError('Niet-gehele brontelling: ' + field)
    if not ((reference['n'] == 26032) & (reference['correct1'] >= 0)
            & (reference['correct1'] <= reference['correct5'])
            & (reference['correct5'] <= reference['n'])).all():
        raise ValueError('Ongeldige tellingen in de bronreferentie.')
    reference['accuracy_from_counts'] = 100.0 * reference['correct1'] / reference['n']
    if not ((reference['accuracy_from_counts'] - reference['top1_percent']).abs() < 1e-6).all():
        raise ValueError('Bronaccuracy wijkt af van de tellingen.')
    reference_ok = True
    print('Bron:', identity.get('source_feedback_filename'), '| run:', identity.get('source_run_id'))
    print('Originele bronhash:', identity.get('source_feedback_sha256'))
else:
    validation_notes.append('De bronreferentie is onvolledig; geen primaire accuracyvergelijking.')

complete_metrics = False
if not metrics.empty:
    required = {'variant', 'group', 'source_format', 'target_format', 'route',
                'scale_exponent_delta', 'n', 'correct1', 'correct5', 'top1_percent',
                'top5_percent', 'hard_ce', 'delta_direct_pp', 'seconds'}
    if not required.issubset(metrics.columns):
        raise ValueError('Ontbrekende metricvelden: ' + ', '.join(sorted(required - set(metrics.columns))))
    if metrics['variant'].duplicated().any():
        raise ValueError('Dubbele varianten in metrics.csv.')
    if not set(metrics['variant']).issubset(EXPECTED_IDS):
        raise ValueError('Onbekende variant in metrics.csv.')
    for field in ['scale_exponent_delta', 'n', 'correct1', 'correct5', 'top1_percent',
                  'top5_percent', 'hard_ce', 'delta_direct_pp', 'seconds']:
        metrics[field] = pd.to_numeric(metrics[field], errors='raise')
        if not metrics[field].map(math.isfinite).all():
            raise ValueError('Niet-eindige metricwaarde: ' + field)
    for field in ['scale_exponent_delta', 'n', 'correct1', 'correct5']:
        if not (metrics[field] == metrics[field].round()).all():
            raise ValueError('Niet-gehele metricwaarde: ' + field)
        metrics[field] = metrics[field].astype('int64')
    if not ((metrics['n'] > 0) & (metrics['correct1'] >= 0)
            & (metrics['correct1'] <= metrics['correct5'])
            & (metrics['correct5'] <= metrics['n'])).all():
        raise ValueError('Ongeldige voorbeeldtellingen.')
    if not ((metrics['hard_ce'] >= 0) & (metrics['seconds'] >= 0)).all():
        raise ValueError('Negatieve loss of gemeten tijd.')
    for row in metrics.to_dict('records'):
        expected = EXPECTED_BY_ID[row['variant']]
        for field in ['group', 'source_format', 'target_format', 'scale_exponent_delta']:
            if row[field] != expected[field]:
                raise ValueError('Afwijkende variantmetadata: ' + row['variant'] + '/' + field)
        route = [part.strip() for part in str(row['route']).replace('→', '->').split('->')]
        if route != expected['route']:
            raise ValueError('Afwijkende conversieketen: ' + row['variant'])
    metrics['accuracy_from_counts'] = 100.0 * metrics['correct1'] / metrics['n']
    if not ((metrics['accuracy_from_counts'] - metrics['top1_percent']).abs() < 1e-6).all():
        raise ValueError('Top-1-accuracy wijkt af van de tellingen.')
    if not ((100.0 * metrics['correct5'] / metrics['n'] - metrics['top5_percent']).abs() < 1e-6).all():
        raise ValueError('Top-5-accuracy wijkt af van de tellingen.')
    complete_metrics = len(metrics) == 13 and set(metrics['variant']) == set(EXPECTED_IDS) and (metrics['n'] == 26032).all()
    if not complete_metrics:
        validation_notes.append('Niet alle dertien varianten hebben een volledige testmeting.')
    if complete_metrics:
        indexed = metrics.set_index('variant')
        for row in metrics.to_dict('records'):
            baseline = indexed.loc['direct_' + row['target_format']]
            delta = row['accuracy_from_counts'] - baseline['accuracy_from_counts']
            if not math.isclose(delta, row['delta_direct_pp'], abs_tol=1e-6):
                raise ValueError('Verschil met directe doelreferentie klopt niet: ' + row['variant'])
        if reference_ok:
            old = reference.set_index('weight_format')
            for fmt in FORMATS:
                current = indexed.loc['direct_' + fmt]
                if int(current['correct1']) != int(old.loc[fmt, 'correct1']):
                    validation_notes.append('De directe top-1-controle wijkt af van de bron: ' + fmt)
                    reference_ok = False
        e4_a = indexed.loc['chain_E4M3_E2M3_E2M1']
        e4_b = indexed.loc['chain_E4M3_E3M2_E2M1']
        if int(e4_a['correct1']) != int(e4_b['correct1']) or int(e4_a['correct5']) != int(e4_b['correct5']):
            raise ValueError('De twee E4M3-ketens hebben verschillende correcte aantallen.')
else:
    validation_notes.append('Geen volledige post-hocmeettabel aanwezig.')

check_fields = ['direct_reference_check', 'chain_equality_check', 'frozen_model_check']
checks_ok = all(isinstance(report.get(name), dict) and report[name].get('status') == 'PASS'
                for name in check_fields)
report_complete = (report.get('status') == 'PASS' and report.get('command') == 'evaluate'
                   and report.get('evaluation_complete') is True
                   and report.get('svhn_accuracy_measured') is True
                   and report.get('completed_examples') == 26032)
evaluation_valid = bool(report_complete and complete_metrics and reference_ok and checks_ok)
print('Geldige volledige post-hocevaluatie:', evaluation_valid)
for field in check_fields:
    print(field + ':', report.get(field, 'Niet beschikbaar bij deze opdracht.'))
for note in validation_notes:
    print('LET OP:', note)
if report_complete and not checks_ok:
    print('De gerapporteerde controles zijn onvolledig of niet geslaagd; primaire figuren blijven leeg.')
        '''),
        _cell('markdown', r'''
## Alle dertien varianten

Het verschil in procentpunten gebruikt steeds de **directe referentie van hetzelfde doelformaat**. Een negatief verschil betekent een lagere gemeten top-1-accuracy door deze post-hocvervanging binnen het vaste model.

Bij een onderbroken of mislukte proef wordt een beschikbare ruwe tabel hieronder uitsluitend als diagnostiek getoond. Deze telt niet als een voltooide meting.
        '''),
        _cell('code', r'''
results_table = pd.DataFrame()
if not metrics.empty:
    ordered = metrics.set_index('variant').reindex([name for name in EXPECTED_IDS if name in set(metrics['variant'])]).reset_index()
    results_table = ordered[['variant', 'group', 'source_format', 'target_format', 'route',
                             'n', 'correct1', 'accuracy_from_counts', 'delta_direct_pp', 'hard_ce', 'seconds']]
    display(Markdown('**Volledige gevalideerde evaluatie.**' if evaluation_valid else
                     '**Ruwe diagnostiek — geen gevalideerd volledig post-hocresultaat.**'))
    display(results_table.round(6))
else:
    print('Geen volledige metingen. Een technische check bevat geen SVHN-accuracy.')
partial_path = RUN_DIR / 'partial_metrics.csv'
if partial_path.is_file():
    display(Markdown('**Onvoltooide deelmeting — niet vergelijken met de volledige testreferentie.**'))
    display(pd.read_csv(partial_path))
        '''),
        _cell('markdown', r'''
## Accuracy per doelformaat

Ieder doelformaat heeft een eigen paneel. Alle methoden staan op de categorische as en gebruiken dezelfde ronde stippen met een percentage. Beide E4M3-ketens blijven afzonderlijke rijen, ook wanneer hun scores exact gelijk zijn.

De vijf directe controles staan in de volledige tabel. E4M3 en E5M2 zijn in deze proef alleen bronformaten en directe controles; er is geen truncatievariant met een 8-bitdoelformaat.
        '''),
        _cell('code', r'''
fig_accuracy = None
if evaluation_valid:
    panel_formats = ['E2M3', 'E3M2', 'E2M1']
    fig_accuracy, axes = plt.subplots(3, 1, figsize=(12, 12), gridspec_kw={'height_ratios': [2.6, 3.1, 5.2]})
    indexed = metrics.set_index('variant')
    colors = {'direct': '#1768ac', 'single': '#6b7280', 'chain': '#9752a1'}
    for ax, fmt in zip(axes, panel_formats):
        expected = [row for row in EXPECTED if row['target_format'] == fmt]
        scores = [float(indexed.loc[row['variant'], 'accuracy_from_counts']) for row in expected]
        for position, (row, score) in enumerate(zip(expected, scores)):
            ax.scatter(score, position, s=65, marker='o', color=colors[row['group']], zorder=3, clip_on=False)
            ax.annotate(f'{score:.3f}%', (score, position), xytext=(0, 9),
                        textcoords='offset points', ha='center', va='bottom', fontsize=10)
        span = max(scores) - min(scores)
        padding = max(0.25, span * 0.12)
        ax.set_xlim(max(0, min(scores) - padding), min(100, max(scores) + padding))
        if min(scores) == max(scores) and min(scores) in [0, 100]:
            ax.set_xlim((-0.5, 1) if min(scores) == 0 else (99, 100.5))
        ax.set_yticks(range(len(expected)), [row['label'] for row in expected])
        ax.set_ylim(len(expected) - 0.55, -0.65)
        ax.set_title(f'Doelformaat {fmt}', fontweight='bold', loc='left')
        ax.set_xlabel('Testaccuracy (%)')
        ax.grid(axis='x', alpha=0.23)
        ax.spines[['top', 'right']].set_visible(False)
    fig_accuracy.suptitle('Post-hoctruncatie · SVHN · CNN-8 · vast epoch-100-checkpoint\n'
                          'A32 · blokgrootte 32 · doel-BatchNorm vast · 26.032 testbeelden', fontsize=13)
    fig_accuracy.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0)
    plt.show()
else:
    print('Geen primaire accuracyfiguren: eerst alle dertien varianten volledig en geldig evalueren.')
        '''),
        _cell('markdown', r'''
## Controle van de drie volledige ketens

Routes E4M3 → E2M3 → E2M1 en E4M3 → E3M2 → E2M1 houden dezelfde bronbits over en hebben dezelfde totale schaaloffset +6. De proef controleert codes, schalen, gedecodeerde gewichten en de afzonderlijk berekende modeluitvoer. De E5M2-keten heeft offset +13 en vormt een andere afleiding.

De twee E4M3-scores tellen niet als twee onafhankelijke herhalingen. Een afwijking tussen hun uitkomsten wijst op een verschil in uitvoering of conversiebeleid dat eerst onderzocht moet worden.
        '''),
        _cell('code', r'''
for filename in ['numeric_report.json', 'source_validation.json', 'path_equivalence.json', 'synthetic_model_checks.json']:
    path = RUN_DIR / filename
    if path.is_file():
        print('\n' + filename + ':')
        print(json.dumps(json.loads(path.read_text(encoding='utf-8')), indent=2, ensure_ascii=False))
print('\nVolledige datasetcontrole van de E4M3-ketens:')
print(json.dumps(report.get('chain_equality_check', {}), indent=2, ensure_ascii=False))
        '''),
        _cell('markdown', r'''
## Gewichtsafwijkingen en conversiestappen

De numerieke diagnostiek gebruikt gedecodeerde waarden en onderscheidt de oorspronkelijke bron, de FP32-voorbewerking en de directe doelreferentie. Een klein verschil tussen bitcodes alleen garandeert geen kleine waardeafwijking. Bekijk afwijkingen per laag en het aandeel nulwaarden samen met de accuracy.

De vaste schaalfactoren zijn vooraf gekozen vanuit het projectschaalbeleid. Ze zijn niet op de testaccuracy geoptimaliseerd en vormen geen bewijs van een optimale omzetting.
        '''),
        _cell('code', r'''
numeric_tables = {}
for filename in ['weight_diagnostics.csv', 'conversion_steps.csv']:
    path = RUN_DIR / filename
    if path.is_file():
        frame = pd.read_csv(path)
        numeric_tables[filename] = frame
        display(Markdown('**' + filename + '**'))
        with pd.option_context('display.max_rows', 100, 'display.max_columns', 40):
            display(frame)
    else:
        print('Niet beschikbaar:', filename)
        '''),
        _cell('markdown', r'''
## Opslag en bewerkingen

De opslagdiagnostiek betreft de betekenisvolle MX-elementbits, padding en E8M0-schalen. De omvang van een `.pt`-bestand bevat ook container- en modelmetadata en is geen maat voor een hardwaregeheugen.

Een schaaloffset is een bewerking op de schaalexponent per blok, met grenscontrole en eventuele nulcanonicalisatie. De proef meet geen oppervlakte, energie of native MX-versnelling. E4M3 en E5M2 zijn afzonderlijke bronrepresentaties; hun gezamenlijke opslagkosten mogen niet als één 8-bitbron worden geboekt.
        '''),
        _cell('code', r'''
storage_path = RUN_DIR / 'storage.csv'
if storage_path.is_file():
    storage = pd.read_csv(storage_path)
    display(storage)
else:
    print('Geen opslagdiagnostiek aanwezig.')
print('\nTiming:')
print(json.dumps(report.get('timing', {}), indent=2, ensure_ascii=False))
print('Geregistreerde sessieduur (s):', report.get('session_wall_seconds', 'niet beschikbaar'))
for key in ['warnings', 'error', 'reporting_error', 'limitations']:
    if key in report:
        print('\n' + key + ':')
        print(json.dumps(report[key], indent=2, ensure_ascii=False))
        '''),
        _cell('markdown', r'''
## Interpretatie en vervolg

- Dit is een verkennende post-hocproef op één model dat met directe kwantisatie is getraind. Een accuracydaling omvat de gevoeligheid van dat model en zijn vastgezette doel-BatchNorm voor de gewijzigde gewichten.
- Een slecht post-hocresultaat bewijst niet dat dezelfde route na truncatiebewuste training slecht zal blijven. Een goed resultaat bewijst evenmin dat de route optimaal is.
- De afzonderlijke 6 → 4-metingen beginnen bij een direct gecodeerde 6-bitbron. De volledige ketens beginnen bij een 8-bitbron. Zo blijven de laatste stap en de volledige keten onderscheiden.
- De bestaande E4M3-afleiding blijft de primaire E2M1-route; de E5M2-afleiding is een verkennend alternatief. Er wordt in deze proef geen nieuwe training of selectie van een beste checkpoint uitgevoerd.
- Voor een volgende training blijven dataset, initialisatieprocedure, distillatie, lossgewichten, activaties en blokgrootte gelijk aan de directe vijf-formaatreferentie, tenzij een afzonderlijke wijziging vooraf wordt afgesproken.

Bronnen: `PROTOCOL_experiment.md` en `README_experiment.md`; originele gebruikersmetingen in `reference_data/`; nieuwe numerieke en post-hocmetingen in deze runmap. De MX-elementdefinities en E8M0 staan in de [OCP MX-specificatie v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), pp. 11–14. De conversieroutes en vaste offsets zijn projectkeuzes.
        '''),
        _cell('markdown', r'''
## Optioneel: figuur opslaan

Zet `SAVE_FIGURES` op `True`. Iedere uitvoering maakt een nieuwe analysemap; bestaande ruwe meetbestanden blijven behouden.
        '''),
        _cell('code', r'''
SAVE_FIGURES = False
if SAVE_FIGURES:
    if fig_accuracy is None:
        print('Geen geldige accuracyfiguur om op te slaan.')
    else:
        analysis_dir = RUN_DIR / ('analyse_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        analysis_dir.mkdir(exist_ok=False)
        fig_accuracy.savefig(analysis_dir / 'accuracy_per_doelformaat.png', dpi=200, bbox_inches='tight')
        fig_accuracy.savefig(analysis_dir / 'accuracy_per_doelformaat.pdf', bbox_inches='tight')
        print('Figuren opgeslagen in:', analysis_dir)
        '''),
    ]
    return {'cells': cells,
            'metadata': {'kernelspec': {'display_name': 'Python (.venv-train)', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.13'},
                         'mx_experiment': {'package': 'mx_weights_five_truncation_probe_v1',
                                           'source_epoch': 100, 'variants': 13,
                                           'unexecuted_template': True}},
            'nbformat': 4, 'nbformat_minor': 5}


def write_notebook(out: Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reference = out / 'reference_data'
    reference.mkdir(exist_ok=True)
    sources = {'SOURCE_INPUTS.json': ROOT / 'SOURCE_INPUTS.json',
               **{name: ROOT / 'source_inputs' / name for name in
                  ['report.json', 'metrics_epoch_00100.csv', 'dataset_manifest.json',
                   'test_predictions_epoch_00100.npz', 'test_order_epoch_00100.npy']}}
    for name, source in sources.items():
        target = reference / name
        data = source.read_bytes()
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError('Bestaande bronkopie wijkt af en blijft behouden: ' + str(target))
        else:
            with target.open('xb') as handle:
                handle.write(data)
    path = out / NOTEBOOK_NAME
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(build_notebook(out), handle, indent=1, ensure_ascii=False)
        handle.write('\n')
    return path


if __name__ == '__main__':
    target = ROOT / NOTEBOOK_NAME
    with target.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(build_notebook(), handle, indent=1, ensure_ascii=False)
        handle.write('\n')
    print(target)
