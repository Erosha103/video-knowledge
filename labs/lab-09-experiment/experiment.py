"""E01: словесный TF-IDF против char_wb 3-5 при неизменном NB."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import re
import sys
import unicodedata

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


BASELINE = 'word_tfidf_nb'
CANDIDATE = 'char_wb_3_5_nb'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalize_text(text):
    return unicodedata.normalize('NFC', text).casefold()


def validate_setup(root):
    root = Path(root)
    for name, expected in read_json(root / 'input_hashes.json').items():
        if sha(root / name) != expected:
            raise ValueError(f'Изменён вход: {name}')
    for name, expected in read_json(root / 'protocol_lock.json')['files'].items():
        if sha(root / name) != expected:
            raise ValueError(f'Изменён протокол: {name}')
    registration = read_json(root / 'registration.json')
    if not re.fullmatch(r'[0-9a-f]{40}', registration['protocol_commit']) or registration['protocol_commit'] == '0' * 40:
        raise ValueError('Протокол не зарегистрирован')
    config = read_json(root / 'experiment.json')
    expected = {'baseline': BASELINE, 'candidate': CANDIDATE, 'selection_split': 'validation',
                'final_split': 'test', 'candidate_analyzer': 'char_wb', 'candidate_ngram_range': [3, 5],
                'alpha': 1.0, 'fit_prior': True, 'tf': 'raw_count', 'smooth_idf': True,
                'norm': 'l2', 'dtype': 'float64', 'seed': None, 'randomness_used': False,
                'normalization': 'NFC + casefold', 'input_fields': ['title', 'description'],
                'coverage_basis': 'frozen_train_word_vocabulary', 'dataset_version': '2.0.1'}
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f'Неподдерживаемое условие: {key}')
    source = root / 'input/lab8'
    spec = importlib.util.spec_from_file_location('frozen_lab8_analysis', source / 'analyze.py')
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    policy = analysis.validate_inputs(source)
    if config['minimum_macro_f1_gain'] != policy['hypothesis']['minimum_macro_f1_gain'] or config['coverage_threshold'] != policy['coverage_split']:
        raise ValueError('H1 не совпала с ЛР 8')
    if config['minimum_accuracy'] != '10/12' or config['minimum_recall'] != ['2/3', '2/3', '1', '1'] or config['minimum_export_precision'] != '3/4' or config['maximum_mean_cost'] != '3/12':
        raise ValueError('Изменены защитные пороги H1')
    for key in ('comparison_tolerance', 'baseline_numeric_tolerance'):
        if config[key] != 1e-12:
            raise ValueError('Изменён числовой допуск')
    legacy = analysis.load_legacy(source)
    legacy_config, parts = legacy.load_data(source / 'input/lab7')
    return config, registration, analysis, policy, legacy, legacy_config, parts


def fit_variant(name, train, legacy, legacy_config, config):
    if not train or any(row['split'] != 'train' for row in train):
        raise ValueError('Обучение разрешено только на train')
    if name == BASELINE:
        vectorizer, models = legacy.fit_models(train, legacy_config)
        return vectorizer, models['tfidf_nb']
    if name != CANDIDATE:
        raise ValueError('Неизвестный вариант')
    vectorizer = TfidfVectorizer(analyzer=config['candidate_analyzer'], ngram_range=tuple(config['candidate_ngram_range']),
                                 preprocessor=normalize_text, lowercase=False, strip_accents=None,
                                 norm=config['norm'], use_idf=True, smooth_idf=config['smooth_idf'],
                                 sublinear_tf=False, binary=False, dtype=np.float64)
    matrix = vectorizer.fit_transform([legacy.card_text(row) for row in train])
    model = MultinomialNB(alpha=config['alpha'], fit_prior=config['fit_prior']).fit(matrix, [row['category_gold'] for row in train])
    return vectorizer, model


def representation(vectorizer, model, train):
    return {'vocabulary_size': len(vectorizer.vocabulary_),
            'vocabulary_sha256': object_hash(vectorizer.get_feature_names_out().tolist()),
            'idf_sha256': object_hash(vectorizer.idf_.tolist()),
            'model_weights_sha256': object_hash({'classes': model.classes_.tolist(), 'prior': model.class_log_prior_.tolist(),
                                               'weights': model.feature_log_prob_.tolist()}),
            'fit_split': 'train', 'train_ids': [r['card_id'] for r in train], 'n_train': len(train)}


def baseline_matches_reference(root, vectorizer, model, tolerance):
    reference = read_json(root / 'input/reference_word_model.json')
    if vectorizer.get_feature_names_out().tolist() != reference['vocabulary'] or model.classes_.tolist() != reference['classes']:
        raise ValueError('Baseline изменил словарь или классы')
    differences = []
    for actual, key in [(vectorizer.idf_, 'idf'), (model.class_log_prior_, 'class_log_prior'),
                        (model.feature_log_prob_, 'feature_log_prob'), (model.class_count_, 'class_count')]:
        expected = np.asarray(reference[key])
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=tolerance, rtol=0):
            raise ValueError(f'Baseline не совпал: {key}')
        differences.append(float(np.max(np.abs(actual - expected))))
    return max(differences)


def evaluate_variant(name, cards, vectorizer, model, legacy, analysis, policy, word_vocabulary):
    matrix = vectorizer.transform([legacy.card_text(row) for row in cards])
    predictions = model.predict(matrix).tolist()
    metrics = analysis.classification_metrics([row['category_gold'] for row in cards], predictions, policy['classes'])
    costs = [analysis.error_cost(row['category_gold'], pred, policy) for row, pred in zip(cards, predictions)]
    metrics.update(total_cost=sum(costs), mean_cost=sum(costs) / len(costs))
    scores = model.predict_log_proba(matrix)
    rows = []
    for i, (card, predicted) in enumerate(zip(cards, predictions)):
        tokens = legacy.tokenize(legacy.card_text(card))
        ordered = sorted((float(s) for s in scores[i]), reverse=True)
        rows.append({'variant': name, 'card_id': card['card_id'], 'title': card['title'], 'description': card['description'],
                     'source_group': card['source_group'], 'label': card['category_gold'], 'prediction': predicted,
                     'correct': predicted == card['category_gold'], 'cost': costs[i],
                     'train_word_coverage': sum(t in word_vocabulary for t in tokens) / len(tokens) if tokens else 0.0,
                     'score_margin_top1_top2': ordered[0] - ordered[1]})
    return metrics, rows


def guards_for_variant(name, vectorizer, model, legacy, config, rights_rejected):
    probes = []
    for item in config['special_probes']:
        if item['id'] == 'unknown_rights':
            probes.append({'variant': name, **item, 'rejected': rights_rejected})
        else:
            value = legacy.predict_text(item['title'], item['description'], vectorizer, model)
            probes.append({'variant': name, **item, 'observed': value})
    indexed = {p['id']: p for p in probes}
    checks = {'empty_without_category': indexed['empty_text']['observed']['category'] is None,
              'inherited_unknown_words_not_ok': indexed['inherited_unknown_words']['observed']['status'] != 'ok',
              'unknown_rights_rejected': rights_rejected}
    return probes, checks


def decide(baseline, candidate, guards, config):
    tolerance = config['comparison_tolerance']
    by_class = {r['category']: r for r in candidate['per_class']}
    baseline_classes = {r['category']: r for r in baseline['per_class']}
    gain = candidate['macro_f1'] - baseline['macro_f1']
    checks = {'macro_f1_gain': gain + tolerance >= config['minimum_macro_f1_gain'],
              'accuracy_not_lower': candidate['accuracy'] + tolerance >= baseline['accuracy'],
              'recall_each_class_not_lower': all(by_class[c]['recall'] + tolerance >= baseline_classes[c]['recall'] for c in by_class),
              'export_precision_not_lower': by_class['Экспорт']['precision'] + tolerance >= baseline_classes['Экспорт']['precision'],
              'mean_cost_not_higher': candidate['mean_cost'] <= baseline['mean_cost'] + tolerance,
              **guards}
    accepted = all(checks.values())
    return {'hypothesis': 'H1', 'accepted': accepted, 'action': 'включить' if accepted else 'не включать',
            'selected_variant': CANDIDATE if accepted else BASELINE, 'macro_f1_absolute_gain': gain,
            'checks': checks, 'failed_checks': [key for key, passed in checks.items() if not passed]}


def segment_rows(rows, classes, threshold):
    result = []
    for name in (BASELINE, CANDIDATE):
        subset = [r for r in rows if r['variant'] == name]
        groups = [('class', c, [r for r in subset if r['label'] == c]) for c in classes]
        groups += [('topic', g, [r for r in subset if r['source_group'] == g]) for g in sorted({r['source_group'] for r in subset})]
        groups += [('word_coverage', f'<= {threshold}', [r for r in subset if r['train_word_coverage'] <= threshold]),
                   ('word_coverage', f'> {threshold}', [r for r in subset if r['train_word_coverage'] > threshold])]
        for kind, group, entries in groups:
            n = len(entries)
            result.append({'variant': name, 'segment_type': kind, 'segment': group, 'n': n,
                           'correct': sum(r['correct'] for r in entries), 'errors': sum(not r['correct'] for r in entries),
                           'accuracy': sum(r['correct'] for r in entries) / n if n else None,
                           'mean_cost': sum(r['cost'] for r in entries) / n if n else None})
    return result


def receipt(config, phase, registration):
    return {'experiment_id': config['experiment_id'], 'phase': phase,
            'executed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'project_author': config['project_author'], 'execution_actor': config['execution_actor'],
            'protocol_commit': registration['protocol_commit'], 'command': f'python experiment.py {phase}'}


def run_validation(root):
    root = Path(root)
    config, registration, analysis, policy, legacy, legacy_config, parts = validate_setup(root)
    output = root / 'results'
    metrics, predictions, representations, all_probes = {}, [], {}, []
    variants = {}
    reference = read_json(root / 'input/lab8/results/analysis_summary.json')['models']['tfidf_nb']
    variants[BASELINE] = fit_variant(BASELINE, parts['train'], legacy, legacy_config, config)
    word_vectorizer, word_model = variants[BASELINE]
    maximum_difference = baseline_matches_reference(root, word_vectorizer, word_model, config['baseline_numeric_tolerance'])
    metrics[BASELINE], baseline_predictions = evaluate_variant(BASELINE, parts['validation'], word_vectorizer, word_model,
                                                               legacy, analysis, policy, word_vectorizer.vocabulary_)
    if metrics[BASELINE]['confusion_matrix'] != reference['confusion_matrix'] or not math.isclose(metrics[BASELINE]['macro_f1'], reference['macro_f1'], abs_tol=1e-12):
        raise ValueError('Baseline не воспроизвёл ЛР 8')
    with (root / 'input/reference_validation.csv').open(encoding='utf-8', newline='') as stream:
        previous = {row['card_id']: (row['label'], row['prediction']) for row in csv.DictReader(stream) if row['model'] == 'tfidf_nb'}
    if {row['card_id']: (row['label'], row['prediction']) for row in baseline_predictions} != previous:
        raise ValueError('Изменились прогнозы baseline по ID')
    predictions.extend(baseline_predictions)
    representations[BASELINE] = representation(word_vectorizer, word_model, parts['train'])
    variants[CANDIDATE] = fit_variant(CANDIDATE, parts['train'], legacy, legacy_config, config)
    char_vectorizer, char_model = variants[CANDIDATE]
    metrics[CANDIDATE], candidate_predictions = evaluate_variant(CANDIDATE, parts['validation'], char_vectorizer, char_model,
                                                                  legacy, analysis, policy, word_vectorizer.vocabulary_)
    predictions.extend(candidate_predictions)
    representations[CANDIDATE] = representation(char_vectorizer, char_model, parts['train'])
    # Один общий отрицательный контроль входного допуска, отдельный от validation.
    source_probes = analysis.special_checks(legacy, root / 'input/lab8/input/lab7', word_vectorizer, word_model)
    rights_rejected = next(p['rejected'] for p in source_probes if p['case'] == 'unknown_rights')
    variant_guards = {}
    for name, (vectorizer, model) in variants.items():
        probes, variant_guards[name] = guards_for_variant(name, vectorizer, model, legacy, config, rights_rejected)
        all_probes.extend(probes)
    if not all(variant_guards[BASELINE].values()):
        raise ValueError('Нарушена защита исходного baseline')
    decision = decide(metrics[BASELINE], metrics[CANDIDATE], variant_guards[CANDIDATE], config)
    write_json(output / 'validation_metrics.json', metrics)
    write_csv(output / 'validation_predictions.csv', predictions)
    write_csv(output / 'segments.csv', segment_rows(predictions, policy['classes'], config['coverage_threshold']))
    per_class = [{'variant': name, **row} for name, value in metrics.items() for row in value['per_class']]
    write_csv(output / 'per_class.csv', per_class)
    write_csv(output / 'confusion_matrix.csv', [{'variant': name, 'true_category': c, **dict(zip(policy['classes'], value['confusion_matrix'][i]))}
              for name, value in metrics.items() for i, c in enumerate(policy['classes'])])
    baseline_rows = {r['card_id']: r for r in predictions if r['variant'] == BASELINE}
    transitions = []
    for row in (r for r in predictions if r['variant'] == CANDIDATE):
        before = baseline_rows[row['card_id']]
        transitions.append({'card_id': row['card_id'], 'title': row['title'], 'label': row['label'],
                            'baseline_prediction': before['prediction'], 'candidate_prediction': row['prediction'],
                            'baseline_correct': before['correct'], 'candidate_correct': row['correct'],
                            'prediction_changed': before['prediction'] != row['prediction'],
                            'cost_before': before['cost'], 'cost_after': row['cost']})
    write_csv(output / 'error_transitions.csv', transitions)
    changed = [r for r in transitions if r['prediction_changed']]
    unchanged = [r for r in transitions if not r['prediction_changed']]
    write_json(output / 'examples.json', {'selection_rule': 'first card_id in each group, no manual selection',
                                         'changed': changed[0] if changed else None,
                                         'unchanged': unchanged[0] if unchanged else None})
    write_json(output / 'representations.json', {'variants': representations, 'baseline_max_absolute_difference': maximum_difference,
                                               'baseline_numeric_tolerance': config['baseline_numeric_tolerance']})
    write_json(output / 'special_checks.json', {'scope': 'separate_from_validation', 'shared_rights_probe_count': 1,
                                               'probes': all_probes, 'variant_guards': variant_guards})
    selection = {'experiment_id': config['experiment_id'], 'protocol_commit': registration['protocol_commit'],
                 'config_sha256': sha(root / 'experiment.json'), 'code_sha256': sha(Path(__file__)),
                 'validation_metrics_sha256': sha(output / 'validation_metrics.json'),
                 'special_checks_sha256': sha(output / 'special_checks.json'), **decision}
    write_json(output / 'selection.json', selection)
    write_json(output / 'validation_run.json', receipt(config, 'validate', registration))
    write_json(output / 'environment.json', {'python': platform.python_version(), 'scikit_learn': sklearn.__version__,
                                           'numpy': np.__version__, 'platform': sys.platform})
    return selection


def run_test(root):
    root = Path(root)
    config, registration, analysis, policy, legacy, legacy_config, parts = validate_setup(root)
    output = root / 'results'
    selection = read_json(output / 'selection.json')
    lock = read_json(root / 'selection_registration.json')
    if not re.fullmatch(r'[0-9a-f]{40}', lock['selection_commit']) or lock['selection_commit'] == '0' * 40 or sha(output / 'selection.json') != lock['selection_sha256']:
        raise ValueError('Решение по validation не зафиксировано')
    if selection['config_sha256'] != sha(root / 'experiment.json') or selection['code_sha256'] != sha(Path(__file__)):
        raise ValueError('Условия изменились после выбора')
    if selection['protocol_commit'] != registration['protocol_commit']:
        raise ValueError('Протокол выбора не совпал')
    for name, key in [('validation_metrics.json', 'validation_metrics_sha256'), ('special_checks.json', 'special_checks_sha256')]:
        if sha(output / name) != selection[key]:
            raise ValueError('Изменены результаты validation')
    metrics = read_json(output / 'validation_metrics.json')
    guards = read_json(output / 'special_checks.json')['variant_guards'][CANDIDATE]
    expected = decide(metrics[BASELINE], metrics[CANDIDATE], guards, config)
    if any(selection[key] != value for key, value in expected.items()):
        raise ValueError('Выбор не следует из H1')
    selected = selection['selected_variant']
    vectorizer, model = fit_variant(selected, parts['train'], legacy, legacy_config, config)
    if representation(vectorizer, model, parts['train']) != read_json(output / 'representations.json')['variants'][selected]:
        raise ValueError('Представление или веса изменились после validation')
    word_vocabulary = set(read_json(root / 'input/reference_word_model.json')['vocabulary'])
    result, rows = evaluate_variant(selected, parts['test'], vectorizer, model, legacy, analysis, policy, word_vocabulary)
    report = {'selected_variant': selected, 'selection_commit': lock['selection_commit'],
              'selection_sha256': lock['selection_sha256'], 'metrics': result, 'n_test': len(parts['test']),
              'refit_train_plus_validation': False, 'test_previously_seen_in_eda': True,
              'decision_revised_after_test': False, 'representation': representation(vectorizer, model, parts['train'])}
    write_json(output / 'test_metrics.json', report)
    write_csv(output / 'test_predictions.csv', rows)
    write_json(output / 'test_run.json', {**receipt(config, 'test', registration), 'selection_commit': lock['selection_commit']})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['validate', 'test'])
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = run_validation(args.root) if args.phase == 'validate' else run_test(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
