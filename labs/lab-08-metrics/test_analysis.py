"""Независимые проверки метрик, сегментов и неизменности baseline."""
from copy import deepcopy
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import analyze


ROOT = Path(__file__).resolve().parent
CLASSES = ['Подготовка', 'Монтаж', 'Моушн-графика', 'Экспорт']


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = analyze.read_json(ROOT / 'policy.json')

    def test_refusal_is_false_negative_and_remains_in_denominator(self):
        prep, edit, motion, export = CLASSES
        # Матрица примера: prep->prep, prep->edit, edit->None,
        # motion->motion, export->None. Ошибки: 3 из 5.
        result = analyze.classification_metrics(
            [prep, prep, edit, motion, export],
            [prep, edit, None, motion, None], CLASSES)
        self.assertEqual(result['n'], 5)
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['errors'], 3)
        self.assertEqual(result['accuracy'], 2 / 5)
        self.assertEqual(result['prediction_coverage'], 3 / 5)
        self.assertEqual(result['abstentions_by_class'], [0, 1, 0, 1])
        self.assertEqual(result['confusion_matrix'], [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
        classes = {row['category']: row for row in result['per_class']}
        self.assertEqual((classes[prep]['tp'], classes[prep]['fp'], classes[prep]['fn']), (1, 0, 1))
        self.assertEqual((classes[edit]['tp'], classes[edit]['fp'], classes[edit]['fn']), (0, 1, 1))
        self.assertAlmostEqual(classes[prep]['f1'], float(Fraction(2, 3)))
        self.assertEqual(classes[motion]['f1'], 1)
        self.assertEqual(classes[export]['support'], 1)
        self.assertAlmostEqual(result['macro_f1'], float((Fraction(2, 3) + 1) / 4))

    def test_empty_evaluation_is_undefined_but_all_refusals_are_zero(self):
        empty = analyze.classification_metrics([], [], CLASSES)
        for field in ('macro_f1', 'accuracy', 'prediction_coverage'):
            self.assertIsNone(empty[field], field)
        self.assertEqual(empty['n'], 0)
        refused = analyze.classification_metrics(CLASSES, [None] * 4, CLASSES)
        self.assertEqual((refused['macro_f1'], refused['accuracy'], refused['prediction_coverage']), (0, 0, 0))
        self.assertEqual(refused['errors'], 4)
        self.assertEqual([r['fn'] for r in refused['per_class']], [1, 1, 1, 1])
        ideal = analyze.classification_metrics(CLASSES, CLASSES, CLASSES)
        self.assertEqual((ideal['macro_f1'], ideal['accuracy'], ideal['prediction_coverage']), (1, 1, 1))

    def test_invalid_metric_inputs_are_rejected(self):
        for labels, predictions in [([CLASSES[0]], []), (['нет категории'], [CLASSES[0]]), ([CLASSES[0]], ['нет категории'])]:
            with self.subTest(labels=labels, predictions=predictions), self.assertRaises(ValueError):
                analyze.classification_metrics(labels, predictions, CLASSES)

    def test_manual_matrix_matches_exact_fraction_without_sklearn(self):
        prep, edit, motion, export = CLASSES
        expected_labels = [prep] * 3 + [edit] * 3 + [motion] * 3 + [export] * 3
        expected_predictions = [prep, prep, edit, export, edit, edit] + [motion] * 3 + [export] * 3
        result = analyze.classification_metrics(expected_labels, expected_predictions, CLASSES)
        expected_f1 = [Fraction(4, 5), Fraction(2, 3), Fraction(1), Fraction(6, 7)]
        for row, exact in zip(result['per_class'], expected_f1):
            self.assertAlmostEqual(row['f1'], float(exact))
        self.assertEqual(sum(expected_f1) / 4, Fraction(349, 420))
        self.assertAlmostEqual(result['macro_f1'], float(Fraction(349, 420)))
        self.assertEqual(result['accuracy'], 10 / 12)
        manual = analyze.manual_calculation(CLASSES)
        self.assertEqual(manual['macro_f1_fraction'], '349/420')
        self.assertAlmostEqual(manual['macro_f1'], result['macro_f1'])

    def test_hypothetical_cost_uses_direction_and_refusal(self):
        prep, edit, motion, export = CLASSES
        # Из матрицы policy: 1 + 2 + 1 + 3 = 7 условных единиц.
        labels = [prep, edit, motion, export]
        predictions = [edit, export, None, prep]
        self.assertEqual(sum(analyze.error_cost(a, b, self.policy) for a, b in zip(labels, predictions)), 7)
        self.assertEqual(analyze.error_cost(prep, export, self.policy), 2)
        self.assertEqual(analyze.error_cost(export, prep, self.policy), 3)
        self.assertEqual(analyze.error_cost(prep, prep, self.policy), 0)

    def test_saved_segments_cover_validation_and_include_exact_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = analyze.run(ROOT, output)
            detail = read_csv(output / 'validation_analysis.csv')
            segments = result['segments']
            for model in ('most_frequent', 'tfidf_nb'):
                current = [row for row in detail if row['model'] == model]
                self.assertEqual(len(current), 12)
                self.assertEqual(len({row['card_id'] for row in current}), 12)
                for kind in ('class', 'topic', 'vocabulary_coverage'):
                    group = [row for row in segments if row['model'] == model and row['segment_type'] == kind]
                    self.assertEqual(sum(row['n'] for row in group), 12)
                    self.assertEqual(sum(row['correct'] for row in group), sum(row['correct'] == 'True' for row in current))
                    self.assertEqual(sum(row['total_cost'] for row in group), sum(float(row['cost']) for row in current))
                slices = {row['segment']: row for row in segments if row['model'] == model and row['segment_type'] == 'vocabulary_coverage'}
                self.assertEqual(slices['<= 0.4']['n'], 6)
                self.assertEqual(slices['> 0.4']['n'], 6)
                left = [row for row in current if float(row['known_token_fraction']) <= .4]
                self.assertEqual({row['card_id'] for row in left}, {'VK007', 'VK008', 'VK019', 'VK020', 'VK031', 'VK032'})
                self.assertEqual(next(float(row['known_token_fraction']) for row in left if row['card_id'] == 'VK019'), .4)
                nb = model == 'tfidf_nb'
                expected_correct = (5, 5) if nb else (2, 1)
                self.assertEqual((slices['<= 0.4']['correct'], slices['> 0.4']['correct']), expected_correct)
            summary = {row['model']: row for row in result['overall']}
            self.assertAlmostEqual(summary['tfidf_nb']['macro_f1'], float(Fraction(349, 420)))
            self.assertEqual(summary['tfidf_nb']['total_cost'], 3)
            self.assertEqual(summary['tfidf_nb']['mean_cost'], 3 / 12)
            self.assertEqual(summary['most_frequent']['total_cost'], 15)

    def test_special_probe_denominators_do_not_expand_main_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = analyze.run(ROOT, output)
            probes = analyze.read_json(output / 'special_checks.json')
            self.assertEqual(len(probes['probes']), 4)
            self.assertTrue(all(p['scope'] == 'special_probe' and p['n'] == 1 for p in probes['probes']))
            self.assertEqual({row['n'] for row in result['overall']}, {12})
            self.assertEqual({p['case'] for p in probes['probes']}, {'empty_text', 'no_known_tokens', 'known_export', 'unknown_rights'})
            unsupported = next(p['observed'] for p in probes['probes'] if p['case'] == 'no_known_tokens')
            self.assertEqual(unsupported['status'], 'no_known_tokens')
            self.assertEqual(unsupported['category'], 'Монтаж')
            self.assertTrue(next(p['rejected'] for p in probes['probes'] if p['case'] == 'unknown_rights'))

    def test_rights_negative_probe_does_not_modify_original_inputs(self):
        names = list(analyze.read_json(ROOT / 'input_hashes.json'))
        before = {name: (ROOT / name).read_bytes() for name in names}
        with tempfile.TemporaryDirectory() as temporary:
            analyze.run(ROOT, Path(temporary))
        self.assertEqual(before, {name: (ROOT / name).read_bytes() for name in names})
        data = [json.loads(line) for line in (ROOT / 'input/lab7/input/clean.jsonl').read_text().splitlines()]
        self.assertTrue(all(row['rights_status'] == 'demo_allowed' for row in data))

    def test_changed_snapshot_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copytree(ROOT / 'input', root / 'input', ignore=shutil.ignore_patterns('__pycache__'))
            for name in ('input_hashes.json', 'policy.json'):
                shutil.copyfile(ROOT / name, root / name)
            path = root / 'input/lab7/input/clean.jsonl'
            with path.open('a', encoding='utf-8') as stream:
                stream.write('\n')
            with patch.object(analyze, 'load_legacy') as loader:
                with self.assertRaisesRegex(ValueError, 'Изменён снимок ЛР 7'):
                    analyze.run(root, root / 'results')
                loader.assert_not_called()

    def test_unsupported_metric_and_invalid_policy_numbers_are_rejected(self):
        changes = [
            ('primary', 'accuracy'),
            ('coverage_split', float('nan')),
            ('minimum_recall', float('nan')),
            ('abstention_cost', -1),
            ('alpha_macro_f1_min', 1.1),
        ]
        for key, value in changes:
            with self.subTest(field=key, value=value), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                shutil.copytree(ROOT / 'input', root / 'input', ignore=shutil.ignore_patterns('__pycache__'))
                shutil.copyfile(ROOT / 'input_hashes.json', root / 'input_hashes.json')
                policy = deepcopy(self.policy)
                policy[key] = value
                (root / 'policy.json').write_text(json.dumps(policy, ensure_ascii=False), encoding='utf-8')
                with self.assertRaises(ValueError):
                    analyze.validate_inputs(root)

    def test_training_and_transformation_do_not_use_test(self):
        legacy = analyze.load_legacy(ROOT)
        config, parts = legacy.load_data(ROOT / 'input/lab7')
        original_fit = legacy.fit_models
        test_texts = {legacy.card_text(row) for row in parts['test']}
        validation_texts = {legacy.card_text(row) for row in parts['validation']}
        seen_fit = []
        seen_transform = []

        def tracked_fit(rows, settings):
            seen_fit.extend((row['card_id'], row['split']) for row in rows)
            vectorizer, models = original_fit(rows, settings)
            original_transform = vectorizer.transform

            def tracked_transform(texts):
                texts = list(texts)
                seen_transform.extend(texts)
                return original_transform(texts)

            vectorizer.transform = tracked_transform
            return vectorizer, models

        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(analyze, 'load_legacy', return_value=legacy), patch.object(legacy, 'fit_models', side_effect=tracked_fit):
                analyze.run(ROOT, Path(temporary))
        self.assertEqual(len(seen_fit), 24)
        self.assertTrue(all(split == 'train' for _, split in seen_fit))
        self.assertEqual({id_ for id_, _ in seen_fit}, {row['card_id'] for row in parts['train']})
        self.assertTrue(validation_texts <= set(seen_transform))
        self.assertFalse(test_texts & set(seen_transform))

    def test_two_runs_produce_identical_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / 'first', Path(temporary) / 'second'
            analyze.run(ROOT, first)
            analyze.run(ROOT, second)
            names = sorted(p.name for p in first.iterdir() if p.is_file())
            self.assertEqual(names, sorted(p.name for p in second.iterdir() if p.is_file()))
            self.assertIn('segments.csv', names)
            self.assertIn('analysis_summary.json', names)
            for name in names:
                with self.subTest(file=name):
                    self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())


if __name__ == '__main__':
    unittest.main(verbosity=2)
