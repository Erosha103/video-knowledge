"""Метрики и разбор неизменного baseline карточек видеопроизводства."""
from __future__ import annotations

from collections import Counter
import argparse
import csv
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import shutil
import tempfile


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classification_metrics(labels, predictions, classes):
    """Отказ None сохраняется в знаменателе и даёт FN исходного класса."""
    if len(labels) != len(predictions):
        raise ValueError('Число меток и прогнозов различается')
    if any(label not in classes for label in labels) or any(p not in [None, *classes] for p in predictions):
        raise ValueError('Неизвестная категория')
    n = len(labels)
    matrix = [[0 for _ in classes] for _ in classes]
    abstentions = [0 for _ in classes]
    for label, prediction in zip(labels, predictions):
        i = classes.index(label)
        if prediction is None:
            abstentions[i] += 1
        else:
            matrix[i][classes.index(prediction)] += 1
    per_class = []
    for i, label in enumerate(classes):
        tp = matrix[i][i]
        fp = sum(row[i] for row in matrix) - tp
        fn = sum(matrix[i]) + abstentions[i] - tp
        per_class.append({'category': label, 'tp': tp, 'fp': fp, 'fn': fn,
                          'support': tp + fn, 'precision': tp / (tp + fp) if tp + fp else 0.0,
                          'recall': tp / (tp + fn) if tp + fn else 0.0,
                          'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0})
    correct = sum(matrix[i][i] for i in range(len(classes)))
    return {'n': n, 'correct': correct, 'errors': n - correct,
            'accuracy': correct / n if n else None,
            'macro_f1': sum(c['f1'] for c in per_class) / len(classes) if n else None,
            'prediction_coverage': sum(p is not None for p in predictions) / n if n else None,
            'per_class': per_class, 'confusion_matrix': matrix, 'abstentions_by_class': abstentions}


def error_cost(label, prediction, policy):
    if prediction is None:
        return policy['abstention_cost']
    return policy['cost_matrix'][policy['classes'].index(label)][policy['classes'].index(prediction)]


def load_legacy(root):
    source = Path(root) / 'input/lab7/baseline.py'
    spec = importlib.util.spec_from_file_location('frozen_lab7_baseline', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_inputs(root):
    for name, expected in read_json(root / 'input_hashes.json').items():
        if digest(root / name) != expected:
            raise ValueError(f'Изменён снимок ЛР 7: {name}')
    policy = read_json(root / 'policy.json')
    classes = ['Подготовка', 'Монтаж', 'Моушн-графика', 'Экспорт']
    if policy['classes'] != classes or policy['coverage_left_operator'] != '<=':
        raise ValueError('Неизвестный протокол сегментов')
    if policy['primary'] != 'macro_f1':
        raise ValueError('Неподдерживаемая основная метрика')
    for key in ('alpha_macro_f1_min', 'advantage_over_frequency_min', 'minimum_recall', 'minimum_export_precision', 'coverage_split'):
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Порог вне [0, 1]: {key}')
    value = policy['abstention_cost']
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('Неверная стоимость отказа')
    if policy['hypothesis']['change'] != 'word_unigrams_to_char_wb_3_5':
        raise ValueError('Неизвестная гипотеза')
    gain = policy['hypothesis']['minimum_macro_f1_gain']
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or not 0 < gain <= 1:
        raise ValueError('Неверный ожидаемый прирост')
    for key in ('retain_accuracy', 'retain_recall_each_class', 'retain_export_precision', 'do_not_increase_weighted_cost'):
        if policy['hypothesis'][key] is not True:
            raise ValueError(f'Неизвестное условие гипотезы: {key}')
    if len(policy['cost_matrix']) != 4 or any(len(row) != 4 for row in policy['cost_matrix']):
        raise ValueError('Неверная матрица стоимости')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for row in policy['cost_matrix'] for x in row):
        raise ValueError('Стоимость должна быть неотрицательной')
    if any(policy['cost_matrix'][i][i] != 0 for i in range(4)):
        raise ValueError('Верное решение должно иметь нулевую стоимость')
    return policy


def special_checks(module, source, vectorizer, model):
    rows = []
    for name, title, description in [
        ('empty_text', '', ''),
        ('no_known_tokens', 'квазикристаллический зяблик', ''),
        ('known_export', 'кодек итогового файла', 'Проверь разрешение и размер файла.')]:
        observed = module.predict_text(title, description, vectorizer, model)
        rows.append({'case': name, 'scope': 'special_probe', 'n': 1,
                     'title': title, 'description': description, 'observed': observed})
    with tempfile.TemporaryDirectory(prefix='lab8-rights-') as temporary:
        changed = Path(temporary) / 'lab7'
        shutil.copytree(source, changed, ignore=shutil.ignore_patterns('__pycache__'))
        path = changed / 'input/clean.jsonl'
        cards = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        card = next(row for row in cards if row['split'] == 'train')
        tested_id = card['card_id']
        card['rights_status'] = 'unknown'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in cards), encoding='utf-8')
        manifest = read_json(changed / 'input_hashes.json')
        # Контрольный хеш обновлён только во временной копии, чтобы проверить именно допуск.
        manifest['input/clean.jsonl'] = digest(path)
        write_json(changed / 'input_hashes.json', manifest)
        try:
            module.load_data(changed)
        except ValueError as error:
            rejected, message = str(error) == 'Недопущенная карточка', str(error)
        else:
            rejected, message = False, 'Набор принят'
        rows.append({'case': 'unknown_rights', 'scope': 'special_probe', 'n': 1,
                     'card_id': tested_id, 'rejected': rejected, 'message': message})
    return rows


def manual_calculation(classes):
    expected = [Fraction(4, 5), Fraction(2, 3), Fraction(1), Fraction(6, 7)]
    macro = sum(expected) / 4
    # Крайние сценарии проверены отдельно от validation.
    ideal = classification_metrics(classes, classes, classes)
    refused = classification_metrics(classes, [None] * 4, classes)
    empty = classification_metrics([], [], classes)
    return {'per_class_f1': {c: str(f) for c, f in zip(classes, expected)},
            'macro_f1_fraction': str(macro), 'macro_f1': float(macro),
            'accuracy_fraction': '5/6', 'accuracy': 10 / 12,
            'ideal_macro_f1': ideal['macro_f1'], 'all_refused_macro_f1': refused['macro_f1'],
            'all_refused_accuracy': refused['accuracy'], 'all_refused_n': refused['n'],
            'empty_dataset_metrics_defined': empty['macro_f1'] is not None}


def run(root, output=None):
    root = Path(root)
    output = Path(output) if output else root / 'results'
    policy = validate_inputs(root)
    classes = policy['classes']
    module = load_legacy(root)
    source = root / 'input/lab7'
    config, parts = module.load_data(source)
    reference = read_json(source / 'results/metrics.json')
    if digest(source / 'baseline.py') != reference['conditions']['baseline_code_sha256']:
        raise ValueError('Код baseline не совпал с ЛР 7')
    if module.object_hash(config) != reference['conditions']['settings_sha256']:
        raise ValueError('Настройки baseline не совпали с ЛР 7')
    vectorizer, models = module.fit_models(parts['train'], config)
    state = module.model_state(vectorizer, models)
    state.update(settings_sha256=module.object_hash(config), alpha=config['alpha'], fit_prior=config['fit_prior'])
    if module.object_hash(state) != reference['conditions']['model_sha256']:
        raise ValueError('Обученные параметры не совпали с ЛР 7')
    validation = parts['validation']
    matrix = vectorizer.transform([module.card_text(row) for row in validation])
    labels = [r['category_gold'] for r in validation]
    cases = [module.explain(card, matrix[i], vectorizer, models['tfidf_nb']) for i, card in enumerate(validation)]
    overall, per_class, confusion, segments, detailed = [], [], [], [], []
    evaluated = {}
    for name, model in models.items():
        predictions = model.predict(matrix).tolist()
        result = classification_metrics(labels, predictions, classes)
        expected = reference['models'][name]
        if not math.isclose(result['macro_f1'], expected['macro_f1'], abs_tol=1e-12) or result['confusion_matrix'] != expected['confusion_matrix']:
            raise ValueError('Baseline не воспроизвёл результат ЛР 7')
        costs = [error_cost(y, p, policy) for y, p in zip(labels, predictions)]
        result.update(total_cost=sum(costs), mean_cost=sum(costs) / len(costs))
        evaluated[name] = result
        overall.append({'model': name, **{k: result[k] for k in ('n', 'correct', 'errors', 'macro_f1', 'accuracy', 'prediction_coverage', 'total_cost', 'mean_cost')}})
        per_class.extend({'model': name, **row} for row in result['per_class'])
        for i, label in enumerate(classes):
            confusion.append({'model': name, 'true_category': label, **dict(zip(classes, result['confusion_matrix'][i]))})
        for i, (card, pred) in enumerate(zip(validation, predictions)):
            detailed.append({'model': name, 'card_id': card['card_id'], 'title': card['title'],
                             'label': card['category_gold'], 'prediction': pred, 'source_group': card['source_group'],
                             'correct': card['category_gold'] == pred, 'cost': costs[i],
                             'known_token_fraction': cases[i]['known_token_fraction'],
                             'human_verified': card['human_verified'], 'annotation_status': card['annotation_status']})
        selectors = [('class', c, [i for i, card in enumerate(validation) if card['category_gold'] == c]) for c in classes]
        selectors += [('topic', group, [i for i, card in enumerate(validation) if card['source_group'] == group])
                      for group in sorted({r['source_group'] for r in validation})]
        threshold = policy['coverage_split']
        selectors += [('vocabulary_coverage', f'<= {threshold}', [i for i, c in enumerate(cases) if c['known_token_fraction'] <= threshold]),
                      ('vocabulary_coverage', f'> {threshold}', [i for i, c in enumerate(cases) if c['known_token_fraction'] > threshold])]
        for kind, segment, indices in selectors:
            correct = sum(predictions[i] == labels[i] for i in indices)
            segments.append({'model': name, 'segment_type': kind, 'segment': segment, 'n': len(indices),
                             'correct': correct, 'errors': len(indices) - correct,
                             'accuracy': correct / len(indices) if indices else None,
                             'total_cost': sum(costs[i] for i in indices),
                             'mean_cost': sum(costs[i] for i in indices) / len(indices) if indices else None})
    probes = special_checks(module, source, vectorizer, models['tfidf_nb'])
    shared_guards = {
        'validation_unknown_rights': sum(card['rights_status'] != 'demo_allowed' for card in validation),
        'validation_n': len(validation),
        'unknown_rights_probe_rejected': next(p['rejected'] for p in probes if p['case'] == 'unknown_rights'),
        'unsupported_probe_status_ok': next(p['observed']['status'] == 'ok' for p in probes if p['case'] == 'no_known_tokens'),
        'empty_probe_without_category': next(p['observed']['category'] is None for p in probes if p['case'] == 'empty_text'),
    }
    acceptance = {}
    for name, result in evaluated.items():
        metrics = {r['category']: r for r in result['per_class']}
        checks = {'macro_f1_target': result['macro_f1'] >= policy['alpha_macro_f1_min'],
                  'advantage_over_frequency': result['macro_f1'] - evaluated['most_frequent']['macro_f1'] >= policy['advantage_over_frequency_min'],
                  'recall_each_class': all(r['recall'] >= policy['minimum_recall'] for r in result['per_class']),
                  'export_precision': metrics['Экспорт']['precision'] >= policy['minimum_export_precision'],
                  'no_unknown_rights': shared_guards['validation_unknown_rights'] == 0,
                  'unknown_rights_probe_rejected': shared_guards['unknown_rights_probe_rejected'],
                  'unsupported_not_marked_ok': not shared_guards['unsupported_probe_status_ok'],
                  'empty_without_category': shared_guards['empty_probe_without_category']}
        acceptance[name] = {'checks': checks, 'offline_conditions_met': all(checks.values()), 'product_ready': False}
    manual = manual_calculation(classes)
    if not math.isclose(manual['macro_f1'], evaluated['tfidf_nb']['macro_f1'], abs_tol=1e-12):
        raise ValueError('Ручной расчёт не совпал')
    manifest = {'dataset_version': config['dataset_version'], 'source_commit': policy['source_commit'],
                'policy_sha256': digest(root / 'policy.json'), 'input_manifest_sha256': digest(root / 'input_hashes.json'),
                'analysis_code_sha256': digest(Path(__file__)), 'baseline_model_sha256': reference['conditions']['model_sha256'],
                'fit_split': 'train', 'evaluation_split': 'validation', 'test_evaluated': False,
                'validation_ids': [r['card_id'] for r in validation], 'baseline_unchanged': True,
                'new_hypothesis_executed': False}
    write_csv(output / 'overall_metrics.csv', overall)
    write_csv(output / 'per_class.csv', per_class)
    write_csv(output / 'confusion_matrix.csv', confusion)
    write_csv(output / 'segments.csv', segments)
    write_csv(output / 'validation_analysis.csv', detailed)
    write_json(output / 'validation_cases.json', cases)
    write_json(output / 'special_checks.json', {'scope': 'separate_from_12_validation', 'probes': probes, 'guards': shared_guards})
    write_json(output / 'manual_check.json', manual)
    write_json(output / 'acceptance.json', acceptance)
    write_json(output / 'analysis_summary.json', {'conditions': manifest, 'models': evaluated,
                                                'product_metrics': {'suggestion_acceptance': None, 'categorization_time': None, 'search_success': None}})
    write_json(output / 'environment.json', {'python': platform.python_version(), 'scikit_learn': module.sklearn.__version__,
                                           'numpy': module.np.__version__, 'scipy': module.scipy.__version__})
    return {'overall': overall, 'segments': segments, 'acceptance': acceptance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.output)['overall'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
