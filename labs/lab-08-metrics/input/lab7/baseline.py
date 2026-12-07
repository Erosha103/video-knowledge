"""Детерминированный baseline классификации карточек видеопроизводства."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import sys
import unicodedata

import numpy as np
import scipy
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tokenize(text):
    return re.findall(r'[^\W\d_]{2,}', unicodedata.normalize('NFC', text).casefold())


def card_text(card):
    # Ни ID, ни категория, ни теги и другие метаданные сюда не попадают.
    return card['title'] + '\n' + card['description']


def validate_config(config):
    fixed = {
        'dataset_version': '2.0.1', 'preprocessing_version': '1.0.1',
        'classes': ['Подготовка', 'Монтаж', 'Моушн-графика', 'Экспорт'],
        'split_sizes': {'train': 24, 'validation': 12, 'test': 12},
        'input_fields': ['title', 'description'], 'target_field': 'category_gold',
        'evaluation_split': 'validation', 'models': ['most_frequent', 'tfidf_nb'],
        'token_pattern': r'[^\W\d_]{2,}', 'normalization': 'NFC + casefold',
        'tf': 'raw_count', 'idf': 'log((1 + n_train)/(1 + df_train)) + 1',
        'norm': 'l2', 'ngram_range': [1, 1], 'stop_words': None, 'stemming': False,
        'seed': None, 'randomness_used': False,
        'tie_break': 'first class in Unicode lexical order',
        'empty_text': 'no prediction',
        'unknown_words': 'zero vector: class prior, then fixed class order; manual check warning',
    }
    for key, value in fixed.items():
        if key not in config or config[key] != value:
            raise ValueError(f'Неподдерживаемая настройка: {key}')
    if set(config) != set(fixed) | {'alpha', 'fit_prior', 'selection', 'source_commit'}:
        raise ValueError('Неизвестные или неполные настройки')
    if isinstance(config['alpha'], bool) or not isinstance(config['alpha'], (int, float)) or not math.isfinite(config['alpha']) or config['alpha'] <= 0:
        raise ValueError('alpha должна быть положительной')
    if not isinstance(config['fit_prior'], bool):
        raise ValueError('fit_prior должна быть bool')


def load_data(root, verify=True):
    root = Path(root)
    config = read_json(root / 'settings.json')
    validate_config(config)
    if verify:
        for name, expected in read_json(root / 'input_hashes.json').items():
            if sha256(root / name) != expected:
                raise ValueError(f'Изменён входной файл: {name}')
    rows = [json.loads(line) for line in (root / 'input/clean.jsonl').read_text(encoding='utf-8').splitlines() if line]
    with (root / 'input/split_manifest.csv').open(encoding='utf-8', newline='') as stream:
        manifest = list(csv.DictReader(stream))
    ids = [r['card_id'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != {r['card_id'] for r in manifest} or len(manifest) != len(rows):
        raise ValueError('Несогласованные или повторные ID')
    manifest = {r['card_id']: r for r in manifest}
    parts = {name: [] for name in ('train', 'validation', 'test')}
    for row in sorted(rows, key=lambda r: r['card_id']):
        entry = manifest[row['card_id']]
        if row['split'] not in parts:
            raise ValueError('Неизвестный split')
        for field in ('source_group', 'category_gold', 'split', 'content_sha256'):
            if row[field] != entry[field]:
                raise ValueError(f'Несовпадение manifest: {field}')
        normalized = re.sub(r'\s+', ' ', unicodedata.normalize('NFC', card_text(row)).casefold()).strip()
        if hashlib.sha256(normalized.encode()).hexdigest() != row['content_sha256']:
            raise ValueError('Хеш текста не совпал')
        if row['dataset_version'] != config['dataset_version'] or row['category_gold'] not in config['classes']:
            raise ValueError('Неподходящая версия или категория')
        if row['rights_status'] != 'demo_allowed' or not row['title'].strip() or not row['description'].strip():
            raise ValueError('Недопущенная карточка')
        parts[row['split']].append(row)
    for split, expected in config['split_sizes'].items():
        if len(parts[split]) != expected:
            raise ValueError(f'Размер {split} изменился')
    for i, a in enumerate(parts):
        for b in list(parts)[i + 1:]:
            for field in ('card_id', 'source_group', 'content_sha256'):
                if {r[field] for r in parts[a]} & {r[field] for r in parts[b]}:
                    raise ValueError(f'Утечка {field}: {a}/{b}')
    return config, parts


def fit_models(train, config):
    validate_config(config)
    if not train or any(r['split'] != 'train' for r in train):
        raise ValueError('Обучение разрешено только на train')
    vectorizer = TfidfVectorizer(analyzer=tokenize, lowercase=False, token_pattern=None,
                                 norm='l2', smooth_idf=True, sublinear_tf=False, dtype=np.float64)
    matrix = vectorizer.fit_transform([card_text(r) for r in train])
    labels = [r['category_gold'] for r in train]
    models = {
        'most_frequent': DummyClassifier(strategy='most_frequent').fit(matrix, labels),
        'tfidf_nb': MultinomialNB(alpha=config['alpha'], fit_prior=config['fit_prior']).fit(matrix, labels),
    }
    return vectorizer, models


def model_state(vectorizer, models):
    nb = models['tfidf_nb']
    return {
        'vocabulary': vectorizer.get_feature_names_out().tolist(),
        'idf': vectorizer.idf_.tolist(),
        'classes': nb.classes_.tolist(),
        'class_log_prior': nb.class_log_prior_.tolist(),
        'feature_log_prob': nb.feature_log_prob_.tolist(),
        'class_count': nb.class_count_.tolist(),
        'most_frequent_class': models['most_frequent'].classes_[int(np.argmax(models['most_frequent'].class_prior_))],
    }


def evaluate(y_true, y_pred, classes):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0)
    per_class = [dict(category=c, precision=float(p), recall=float(r), f1=float(f), support=int(n))
                 for c, p, r, f, n in zip(classes, precision, recall, f1, support)]
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(np.mean(f1)),
        'correct': int(sum(a == b for a, b in zip(y_true, y_pred))),
        'n': len(y_true),
        'per_class': per_class,
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def explain(card, vector, vectorizer, model):
    names = vectorizer.get_feature_names_out()
    scores = model.predict_log_proba(vector)[0]
    ranked = sorted(range(len(scores)), key=lambda j: (-float(scores[j]), str(model.classes_[j])))
    predicted = ranked[0]
    target = list(model.classes_).index(card['category_gold'])
    # Для ошибки сравниваем прогноз с меткой; для успеха с ближайшим конкурентом.
    competitor = target if predicted != target else ranked[1]
    contributions = []
    for index, weight in zip(vector.indices, vector.data):
        delta = float(weight * (model.feature_log_prob_[predicted, index] - model.feature_log_prob_[competitor, index]))
        contributions.append({'token': str(names[index]), 'delta': delta})
    all_tokens = tokenize(card_text(card))
    unknown = sorted(set(all_tokens) - set(vectorizer.vocabulary_))
    return {
        'card_id': card['card_id'], 'title': card['title'], 'description': card['description'],
        'source_group': card['source_group'], 'label': card['category_gold'],
        'prediction': str(model.classes_[predicted]), 'correct': predicted == target,
        'comparison_class': str(model.classes_[competitor]),
        'log_score_margin': float(scores[predicted] - scores[competitor]),
        'known_token_fraction': sum(t in vectorizer.vocabulary_ for t in all_tokens) / len(all_tokens) if all_tokens else 0.0,
        'unknown_tokens': unknown,
        'evidence_for_prediction': sorted((c for c in contributions if c['delta'] > 0), key=lambda x: (-x['delta'], x['token']))[:5],
        'evidence_for_comparison': sorted((c for c in contributions if c['delta'] < 0), key=lambda x: (x['delta'], x['token']))[:5],
    }


def predict_text(title, description, vectorizer, model):
    text = title + '\n' + description
    if not text.strip():
        return {'status': 'empty_text', 'category': None, 'note': 'Не задан текст карточки.'}
    matrix = vectorizer.transform([text])
    prediction = str(model.predict(matrix)[0])
    return {
        'status': 'ok' if matrix.nnz else 'no_known_tokens', 'category': prediction,
        'known_features': int(matrix.nnz),
        'note': 'Оценка на основе текста.' if matrix.nnz else 'Известных слов нет. Ответ получен только из частот классов; категорию нужно проверить вручную.',
    }


def run(root, output=None):
    root = Path(root)
    output = Path(output) if output else root / 'results'
    config, parts = load_data(root)
    vectorizer, models = fit_models(parts['train'], config)
    previous = read_json(root / 'input/vectorizer_lab6.json')
    if vectorizer.get_feature_names_out().tolist() != previous['vocabulary'] or not np.allclose(vectorizer.idf_, previous['idf'], atol=1e-12, rtol=0):
        raise ValueError('Представление не совпало с ЛР 6')
    # Test намеренно не преобразуется и не оценивается.
    validation = parts['validation']
    matrix = vectorizer.transform([card_text(r) for r in validation])
    y_true = [r['category_gold'] for r in validation]
    summary, predictions, per_class, confusion = [], [], [], []
    metrics = {}
    for name, model in models.items():
        pred = model.predict(matrix).tolist()
        result = evaluate(y_true, pred, config['classes'])
        metrics[name] = result
        summary.append(dict(model=name, split='validation', n=result['n'], correct=result['correct'],
                            errors=result['n'] - result['correct'], macro_f1=result['macro_f1'], accuracy=result['accuracy']))
        per_class.extend(dict(model=name, **r) for r in result['per_class'])
        for i, label in enumerate(config['classes']):
            confusion.append(dict(model=name, true_category=label, **dict(zip(config['classes'], result['confusion_matrix'][i]))))
        for i, (card, p) in enumerate(zip(validation, pred)):
            predictions.append(dict(model=name, card_id=card['card_id'], source_group=card['source_group'],
                                    title=card['title'], label=card['category_gold'], prediction=p,
                                    correct=card['category_gold'] == p, known_features=int(matrix[i].nnz)))
    state = model_state(vectorizer, models)
    state['settings_sha256'] = object_hash(config)
    state['alpha'] = config['alpha']
    state['fit_prior'] = config['fit_prior']
    provenance = {
        'dataset_version': config['dataset_version'], 'settings_sha256': object_hash(config),
        'input_hashes_sha256': sha256(root / 'input_hashes.json'), 'baseline_code_sha256': sha256(Path(__file__)),
        'model_sha256': object_hash(state), 'fit_split': 'train', 'evaluation_split': 'validation',
        'test_evaluated': False, 'train_ids': [r['card_id'] for r in parts['train']],
        'validation_ids': [r['card_id'] for r in validation], 'vocabulary_size': len(vectorizer.vocabulary_),
        'seed': None, 'randomness_used': False,
    }
    write_csv(output / 'metrics.csv', summary)
    write_csv(output / 'per_class.csv', per_class)
    write_csv(output / 'confusion_matrix.csv', confusion)
    write_csv(output / 'validation_predictions.csv', predictions)
    write_json(output / 'metrics.json', {'conditions': provenance, 'classes': config['classes'], 'models': metrics})
    write_json(output / 'model.json', state)
    write_json(output / 'validation_cases.json', [explain(card, matrix[i], vectorizer, models['tfidf_nb']) for i, card in enumerate(validation)])
    write_json(output / 'environment.json', {'python': platform.python_version(), 'implementation': platform.python_implementation(),
               'platform': sys.platform, 'numpy': np.__version__, 'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__})
    write_json(output / 'input_probes.json', [dict(input_title=t, input_description=d, **predict_text(t, d, vectorizer, models['tfidf_nb']))
               for t, d in [('', ''), ('квазикристаллический зяблик', ''), ('кодек итогового файла', 'Проверь разрешение и размер файла.')]])
    return {'conditions': provenance, 'summary': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'predict'])
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--title', default='')
    parser.add_argument('--description', default='')
    args = parser.parse_args()
    if args.command == 'run':
        result = run(args.root, args.output)
        print(json.dumps(result['summary'], ensure_ascii=False, indent=2))
    else:
        config, parts = load_data(args.root)
        vectorizer, models = fit_models(parts['train'], config)
        print(json.dumps(predict_text(args.title, args.description, vectorizer, models['tfidf_nb']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
