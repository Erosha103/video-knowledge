"""Проверки изоляции выборок, признаков и арифметики baseline."""
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata
import unittest
from unittest.mock import patch

import numpy as np
import baseline

ROOT = Path(__file__).resolve().parent


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.parts = baseline.load_data(ROOT)
        cls.vectorizer, cls.models = baseline.fit_models(cls.parts['train'], cls.config)

    def clone_inputs(self, destination):
        shutil.copytree(ROOT / 'input', destination / 'input')
        for name in ('settings.json', 'input_hashes.json'):
            shutil.copyfile(ROOT / name, destination / name)
        return destination

    def save_rows_and_manifest(self, root, rows):
        (root / 'input/clean.jsonl').write_text(
            ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows), encoding='utf-8')
        with (root / 'input/split_manifest.csv').open(encoding='utf-8', newline='') as stream:
            manifest = list(csv.DictReader(stream))
        indexed = {row['card_id']: row for row in rows}
        for entry in manifest:
            for field in ('source_group', 'category_gold', 'split', 'content_sha256'):
                entry[field] = indexed[entry['card_id']][field]
        baseline.write_csv(root / 'input/split_manifest.csv', manifest)

    def refresh_hashes(self, root):
        hashes = baseline.read_json(root / 'input_hashes.json')
        baseline.write_json(root / 'input_hashes.json', {name: baseline.sha256(root / name) for name in hashes})

    def test_fit_rejects_non_train_rows(self):
        for wrong in ([], self.parts['validation'], self.parts['train'] + self.parts['validation'][:1]):
            with self.subTest(size=len(wrong)), self.assertRaisesRegex(ValueError, 'только на train'):
                baseline.fit_models(wrong, self.config)

    def test_metadata_do_not_change_features_or_model(self):
        rows = deepcopy(self.parts['train'])
        for index, row in enumerate(rows):
            row.update(card_id=f'SECRET{index}', tags=['leakuniquemetadata'], source_id='leakuniquesource',
                       source_group='leakuniquegroup', author_group='leakuniqueauthor', path='leakuniquepath',
                       review_status='leakuniquereview', synthetic=False)
            self.assertEqual(baseline.card_text(row), row['title'] + '\n' + row['description'])
        vectorizer, models = baseline.fit_models(rows, self.config)
        self.assertEqual(baseline.object_hash(baseline.model_state(vectorizer, models)),
                         baseline.object_hash(baseline.model_state(self.vectorizer, self.models)))
        self.assertFalse(any('leakunique' in token for token in vectorizer.vocabulary_))

    def test_vocabulary_and_idf_match_frozen_lab6(self):
        previous = baseline.read_json(ROOT / 'input/vectorizer_lab6.json')
        self.assertEqual(self.vectorizer.get_feature_names_out().tolist(), previous['vocabulary'])
        self.assertEqual(len(previous['vocabulary']), 415)
        self.assertEqual(previous['n_documents'], len(self.parts['train']))
        np.testing.assert_allclose(self.vectorizer.idf_, previous['idf'], rtol=0, atol=1e-12)
        train_words = set().union(*(set(baseline.tokenize(baseline.card_text(r))) for r in self.parts['train']))
        self.assertEqual(set(previous['vocabulary']), train_words)

    def test_tfidf_matrix_matches_independent_formula(self):
        # Эталонные веса вычислены без sklearn IDF и transform.
        train_tokens = [baseline.tokenize(baseline.card_text(r)) for r in self.parts['train']]
        vocabulary = sorted(set().union(*(set(tokens) for tokens in train_tokens)))
        frequencies = {token: sum(token in tokens for tokens in train_tokens) for token in vocabulary}
        for row in self.parts['validation']:
            tokens = baseline.tokenize(baseline.card_text(row))
            weights = [tokens.count(token) * (math.log((1 + len(train_tokens)) /
                       (1 + frequencies[token])) + 1) for token in vocabulary]
            norm = math.sqrt(sum(value * value for value in weights))
            expected = np.array([value / norm if norm else 0.0 for value in weights])
            actual = self.vectorizer.transform([baseline.card_text(row)]).toarray()[0]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_naive_bayes_matches_independent_sparse_formula(self):
        matrix = self.vectorizer.transform([baseline.card_text(r) for r in self.parts['train']])
        classes = sorted({row['category_gold'] for row in self.parts['train']})
        counts = {category: [self.config['alpha']] * matrix.shape[1] for category in classes}
        class_counts = {category: 0 for category in classes}
        for index, row in enumerate(self.parts['train']):
            category = row['category_gold']
            class_counts[category] += 1
            vector = matrix.getrow(index)
            for token_index, value in zip(vector.indices, vector.data):
                counts[category][token_index] += float(value)
        log_prob = {category: [math.log(value / sum(counts[category])) for value in counts[category]]
                    for category in classes}
        model = self.models['tfidf_nb']
        self.assertEqual(model.classes_.tolist(), classes)
        for index, category in enumerate(classes):
            np.testing.assert_allclose(model.feature_log_prob_[index], log_prob[category], atol=1e-12, rtol=0)
        for row in self.parts['validation']:
            vector = self.vectorizer.transform([baseline.card_text(row)])
            scores = {category: math.log(class_counts[category] / len(self.parts['train'])) +
                      sum(float(value) * log_prob[category][token_index]
                          for token_index, value in zip(vector.indices, vector.data)) for category in classes}
            expected = max(classes, key=lambda category: scores[category])
            self.assertEqual(model.predict(vector)[0], expected)

    def test_changed_input_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self.clone_inputs(Path(temporary))
            with (root / 'input/clean.jsonl').open('a', encoding='utf-8') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'Изменён входной файл'):
                baseline.load_data(root)

    def test_cross_split_group_and_content_overlaps_are_rejected(self):
        for overlap in ('source_group', 'content_sha256'):
            with self.subTest(overlap=overlap), tempfile.TemporaryDirectory() as temporary:
                root = self.clone_inputs(Path(temporary))
                rows = [json.loads(line) for line in (root / 'input/clean.jsonl').read_text(encoding='utf-8').splitlines()]
                train = next(row for row in rows if row['split'] == 'train')
                validation = next(row for row in rows if row['split'] == 'validation')
                if overlap == 'source_group':
                    validation['source_group'] = train['source_group']
                else:
                    for field in ('title', 'description', 'content_sha256'):
                        validation[field] = train[field]
                self.save_rows_and_manifest(root, rows)
                with self.assertRaisesRegex(ValueError, f'Утечка {overlap}'):
                    baseline.load_data(root, verify=False)

    def test_empty_and_unknown_text_have_explicit_behavior(self):
        for title, description in [('', ''), (' \t', '\n ')]:
            result = baseline.predict_text(title, description, self.vectorizer, self.models['tfidf_nb'])
            self.assertEqual(result['status'], 'empty_text')
            self.assertIsNone(result['category'])
        result = baseline.predict_text('квазикристаллический зяблик', '', self.vectorizer, self.models['tfidf_nb'])
        self.assertEqual(result['status'], 'no_known_tokens')
        self.assertEqual(result['known_features'], 0)
        self.assertEqual(result['category'], min(self.config['classes']))
        self.assertIn('проверить вручную', result['note'])

    def test_metrics_match_hand_calculated_example(self):
        prep, edit, motion, export = self.config['classes']
        result = baseline.evaluate([prep, prep, edit, export], [prep, edit, edit, edit], self.config['classes'])
        self.assertEqual((result['n'], result['correct'], result['accuracy']), (4, 2, 0.5))
        self.assertAlmostEqual(result['macro_f1'], 7 / 24)
        self.assertEqual(result['confusion_matrix'], [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]])
        actual = {item['category']: item for item in result['per_class']}
        self.assertEqual(actual[prep]['precision'], 1.0)
        self.assertEqual(actual[prep]['recall'], 0.5)
        self.assertAlmostEqual(actual[prep]['f1'], 2 / 3)
        self.assertAlmostEqual(actual[edit]['precision'], 1 / 3)
        self.assertEqual(actual[edit]['recall'], 1.0)
        self.assertEqual(actual[motion]['support'], 0)
        self.assertEqual(actual[motion]['f1'], 0.0)

    def test_held_out_changes_do_not_change_trained_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self.clone_inputs(Path(temporary))
            initial = baseline.run(root, root / 'before')
            rows = [json.loads(line) for line in (root / 'input/clean.jsonl').read_text(encoding='utf-8').splitlines()]
            for row in rows:
                if row['split'] != 'train':
                    row['title'] += ' контрольуникальныйтокен'
                    row['description'] += ' валидационныйсловарьнерасширяется'
                    index = self.config['classes'].index(row['category_gold'])
                    row['category_gold'] = self.config['classes'][(index + 1) % len(self.config['classes'])]
                    normalized = re.sub(r'\s+', ' ', unicodedata.normalize(
                        'NFC', row['title'] + '\n' + row['description']).casefold()).strip()
                    row['content_sha256'] = hashlib.sha256(normalized.encode()).hexdigest()
            self.save_rows_and_manifest(root, rows)
            self.refresh_hashes(root)
            changed = baseline.run(root, root / 'after')
            self.assertEqual(initial['conditions']['model_sha256'], changed['conditions']['model_sha256'])
            self.assertEqual((root / 'before/model.json').read_bytes(), (root / 'after/model.json').read_bytes())

    def test_run_does_not_transform_test_texts(self):
        test_texts = {baseline.card_text(row) for row in self.parts['test']}
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(baseline, 'fit_models', return_value=(self.vectorizer, self.models)):
                with patch.object(self.vectorizer, 'transform', wraps=self.vectorizer.transform) as transform:
                    baseline.run(ROOT, Path(temporary))
            seen = [text for call in transform.call_args_list for text in call.args[0]]
            self.assertTrue({baseline.card_text(row) for row in self.parts['validation']} <= set(seen))
            self.assertFalse(test_texts & set(seen))

    def test_configuration_is_checked_and_model_parameters_are_used(self):
        unsupported = [('input_fields', ['title', 'description', 'tags']), ('seed', 42),
                       ('norm', 'l1'), ('fit_prior', 'false')]
        unsupported += [('alpha', value) for value in (-1, True, float('nan'))]
        for key, value in unsupported:
            changed = deepcopy(self.config)
            changed[key] = value
            with self.subTest(setting=key, value=value), self.assertRaises(ValueError):
                baseline.fit_models(self.parts['train'], changed)
        # Убираем три train-объекта, чтобы learned prior отличался от uniform.
        # Временное обучение проверяет передачу параметров, а не выбирает их по validation.
        training = self.parts['train'][3:]
        changed = deepcopy(self.config)
        changed.update(alpha=2.0, fit_prior=False)
        _, altered = baseline.fit_models(training, changed)
        model = altered['tfidf_nb']
        self.assertEqual(model.alpha, 2.0)
        self.assertIs(model.fit_prior, False)
        np.testing.assert_allclose(model.class_log_prior_, [-math.log(4)] * 4, rtol=0, atol=1e-12)
        changed['fit_prior'] = True
        _, learned = baseline.fit_models(training, changed)
        empirical = [math.log(sum(row['category_gold'] == category for row in training) / len(training))
                     for category in learned['tfidf_nb'].classes_]
        np.testing.assert_allclose(learned['tfidf_nb'].class_log_prior_, empirical, rtol=0, atol=1e-12)
        self.assertFalse(np.allclose(model.class_log_prior_, empirical))
        changed['alpha'] = 1.0
        _, other_alpha = baseline.fit_models(training, changed)
        self.assertFalse(np.allclose(learned['tfidf_nb'].feature_log_prob_, other_alpha['tfidf_nb'].feature_log_prob_))

    def test_explanation_signs_and_margin_match_linear_scores(self):
        model = self.models['tfidf_nb']
        names = self.vectorizer.get_feature_names_out()
        indices = {str(category): index for index, category in enumerate(model.classes_)}
        for row in self.parts['validation']:
            with self.subTest(card=row['card_id']):
                vector = self.vectorizer.transform([baseline.card_text(row)])
                result = baseline.explain(row, vector, self.vectorizer, model)
                prediction, comparison = indices[result['prediction']], indices[result['comparison_class']]
                contributions = {
                    str(names[index]): float(value) *
                    float(model.feature_log_prob_[prediction, index] - model.feature_log_prob_[comparison, index])
                    for index, value in zip(vector.indices, vector.data)}
                margin = sum(contributions.values()) + float(
                    model.class_log_prior_[prediction] - model.class_log_prior_[comparison])
                self.assertAlmostEqual(result['log_score_margin'], margin, places=12)
                self.assertEqual(result['prediction'], model.predict(vector)[0])
                self.assertEqual(result['correct'], result['prediction'] == row['category_gold'])
                expected_positive = sorted(((token, delta) for token, delta in contributions.items() if delta > 0),
                                           key=lambda item: (-item[1], item[0]))[:5]
                expected_negative = sorted(((token, delta) for token, delta in contributions.items() if delta < 0),
                                           key=lambda item: (item[1], item[0]))[:5]
                for key, expected, sign in [('evidence_for_prediction', expected_positive, 1),
                                             ('evidence_for_comparison', expected_negative, -1)]:
                    self.assertEqual([item['token'] for item in result[key]], [token for token, _ in expected])
                    for actual, (_, expected_delta) in zip(result[key], expected):
                        self.assertGreater(sign * actual['delta'], 0)
                        self.assertAlmostEqual(actual['delta'], expected_delta, places=12)

    def test_saved_predictions_and_metric_reports_are_consistent(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            baseline.run(ROOT, output)
            def read_csv(name):
                with (output / name).open(encoding='utf-8', newline='') as stream:
                    return list(csv.DictReader(stream))
            predictions = read_csv('validation_predictions.csv')
            summary = {row['model']: row for row in read_csv('metrics.csv')}
            per_class = {(row['model'], row['category']): row for row in read_csv('per_class.csv')}
            confusion_rows = {(row['model'], row['true_category']): row for row in read_csv('confusion_matrix.csv')}
            report = baseline.read_json(output / 'metrics.json')
            classes = self.config['classes']
            self.assertEqual(report['classes'], classes)
            self.assertEqual(len(predictions), 24)
            self.assertEqual(set(summary), set(self.config['models']))
            expected_ids = {row['card_id'] for row in self.parts['validation']}
            for model_name in self.config['models']:
                with self.subTest(model=model_name):
                    rows = [row for row in predictions if row['model'] == model_name]
                    self.assertEqual(len(rows), 12)
                    self.assertEqual({row['card_id'] for row in rows}, expected_ids)
                    # Полный независимый подсчёт по CSV, без baseline.evaluate и sklearn metrics.
                    confusion = [[sum(row['label'] == actual and row['prediction'] == predicted for row in rows)
                                  for predicted in classes] for actual in classes]
                    correct = sum(confusion[index][index] for index in range(len(classes)))
                    accuracy = correct / len(rows)
                    expected_per_class = []
                    for index, category in enumerate(classes):
                        true_positive = confusion[index][index]
                        support = sum(confusion[index])
                        predicted_count = sum(confusion[line][index] for line in range(len(classes)))
                        precision = true_positive / predicted_count if predicted_count else 0.0
                        recall = true_positive / support if support else 0.0
                        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                        expected_per_class.append((precision, recall, f1, support))
                        json_row = next(item for item in report['models'][model_name]['per_class'] if item['category'] == category)
                        csv_row = per_class[model_name, category]
                        for key, expected in zip(('precision', 'recall', 'f1', 'support'), expected_per_class[-1]):
                            self.assertAlmostEqual(float(csv_row[key]), expected, places=12)
                            self.assertAlmostEqual(json_row[key], expected, places=12)
                        self.assertEqual([int(confusion_rows[model_name, category][name]) for name in classes], confusion[index])
                    macro_f1 = sum(item[2] for item in expected_per_class) / len(classes)
                    metrics = report['models'][model_name]
                    self.assertEqual(metrics['confusion_matrix'], confusion)
                    self.assertEqual((metrics['n'], metrics['correct']), (12, correct))
                    self.assertEqual((int(summary[model_name]['n']), int(summary[model_name]['correct']),
                                      int(summary[model_name]['errors'])), (12, correct, 12 - correct))
                    for key, expected in [('accuracy', accuracy), ('macro_f1', macro_f1)]:
                        self.assertAlmostEqual(metrics[key], expected, places=12)
                        self.assertAlmostEqual(float(summary[model_name][key]), expected, places=12)
                    for row in rows:
                        self.assertEqual(row['correct'], str(row['label'] == row['prediction']))

    def test_repeated_run_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / 'first', Path(temporary) / 'second'
            baseline.run(ROOT, first)
            baseline.run(ROOT, second)
            files = sorted(path.relative_to(first) for path in first.rglob('*') if path.is_file())
            self.assertEqual(files, sorted(path.relative_to(second) for path in second.rglob('*') if path.is_file()))
            self.assertIn(Path('validation_predictions.csv'), files)
            for name in files:
                with self.subTest(file=str(name)):
                    self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())


if __name__ == '__main__':
    unittest.main(verbosity=2)
