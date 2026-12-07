"""Проверки одного фактора, честного выбора и воспроизводимости E01."""
from collections import Counter
from copy import deepcopy
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import tempfile
import unicodedata
import unittest
from unittest.mock import patch

import numpy as np
import experiment


ROOT = Path(__file__).resolve().parent
CLASSES = ['Подготовка', 'Монтаж', 'Моушн-графика', 'Экспорт']


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def independent_character_counts(text):
    """Символьные окна внутри слова с пробелами по краям, без sklearn."""
    result = Counter()
    for word in unicodedata.normalize('NFC', text).casefold().split():
        padded = ' ' + word + ' '
        for length in (3, 4, 5):
            if len(padded) <= length:
                result[padded] += 1
                break
            result.update(padded[start:start + length] for start in range(len(padded) - length + 1))
    return result


def independent_character_model(train):
    documents = [independent_character_counts(row['title'] + '\n' + row['description']) for row in train]
    frequencies = Counter(token for doc in documents for token in doc)
    vocabulary = sorted(frequencies)
    idf = {token: math.log((1 + len(train)) / (1 + frequencies[token])) + 1 for token in vocabulary}

    def vectorize(text):
        counts = independent_character_counts(text)
        weights = {token: count * idf[token] for token, count in counts.items() if token in idf}
        norm = math.sqrt(sum(value * value for value in weights.values()))
        return {token: value / norm for token, value in weights.items()} if norm else {}

    classes = sorted({row['category_gold'] for row in train})
    count_by_class = Counter(row['category_gold'] for row in train)
    sums = {category: {token: 1.0 for token in vocabulary} for category in classes}
    for row in train:
        weights = vectorize(row['title'] + '\n' + row['description'])
        for token, value in weights.items():
            sums[row['category_gold']][token] += value
    probabilities = {}
    for category in classes:
        denominator = sum(sums[category].values())
        probabilities[category] = {token: math.log(value / denominator) for token, value in sums[category].items()}

    def predict(text):
        weights = vectorize(text)
        scores = {category: math.log(count_by_class[category] / len(train)) +
                  sum(value * probabilities[category][token] for token, value in weights.items()) for category in classes}
        return max(classes, key=scores.get)

    return vocabulary, idf, probabilities, predict


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.config, cls.registration, cls.analysis, cls.policy, cls.legacy,
         cls.legacy_config, cls.parts) = experiment.validate_setup(ROOT)

    def clone_setup(self, directory, with_selection=False):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / 'input', directory / 'input', ignore=shutil.ignore_patterns('__pycache__'))
        for name in ('experiment.py', 'experiment.json', 'experiment_plan.md', 'requirements.txt',
                     'input_hashes.json', 'protocol_lock.json', 'registration.json'):
            shutil.copyfile(ROOT / name, directory / name)
        if with_selection:
            (directory / 'results').mkdir()
            for name in ('selection.json', 'validation_metrics.json', 'special_checks.json', 'representations.json'):
                shutil.copyfile(ROOT / 'results' / name, directory / 'results' / name)
            if (ROOT / 'selection_registration.json').exists():
                shutil.copyfile(ROOT / 'selection_registration.json', directory / 'selection_registration.json')
        return directory

    def decision_fixture(self):
        baseline = {'macro_f1': .5, 'accuracy': .5, 'mean_cost': .5,
                    'per_class': [{'category': c, 'recall': .5, 'precision': .5} for c in CLASSES]}
        candidate = deepcopy(baseline)
        candidate['macro_f1'] = .6
        guards = {'empty_without_category': True, 'inherited_unknown_words_not_ok': True, 'unknown_rights_rejected': True}
        return baseline, candidate, guards

    def test_decision_requires_absolute_gain_with_only_numeric_tolerance(self):
        baseline, candidate, guards = self.decision_fixture()
        candidate['macro_f1'] = baseline['macro_f1'] + .05
        accepted = experiment.decide(baseline, candidate, guards, self.config)
        self.assertTrue(accepted['accepted'])
        self.assertEqual(accepted['selected_variant'], experiment.CANDIDATE)
        candidate['macro_f1'] = baseline['macro_f1'] + .05 - 2e-12
        self.assertFalse(experiment.decide(baseline, candidate, guards, self.config)['accepted'])
        candidate['macro_f1'] = baseline['macro_f1'] + .05 - .5e-12
        self.assertTrue(experiment.decide(baseline, candidate, guards, self.config)['accepted'])
        baseline['macro_f1'], candidate['macro_f1'] = .8, .84
        self.assertFalse(experiment.decide(baseline, candidate, guards, self.config)['accepted'])

    def test_each_quality_and_special_guard_can_reject_candidate(self):
        cases = ['accuracy', 'recall', 'export_precision', 'cost',
                 'empty_without_category', 'inherited_unknown_words_not_ok', 'unknown_rights_rejected']
        for condition in cases:
            with self.subTest(condition=condition):
                baseline, candidate, guards = self.decision_fixture()
                if condition == 'accuracy':
                    candidate['accuracy'] = .4
                elif condition == 'recall':
                    candidate['per_class'][0]['recall'] = .4
                elif condition == 'export_precision':
                    candidate['per_class'][3]['precision'] = .4
                elif condition == 'cost':
                    candidate['mean_cost'] = .6
                else:
                    guards[condition] = False
                decision = experiment.decide(baseline, candidate, guards, self.config)
                self.assertFalse(decision['accepted'])
                self.assertEqual(decision['selected_variant'], experiment.BASELINE)
                self.assertEqual(decision['action'], 'не включать')

    def test_independent_character_math_matches_candidate_only_on_validation(self):
        vocabulary, idf, log_prob, predict = independent_character_model(self.parts['train'])
        vectorizer, model = experiment.fit_variant(experiment.CANDIDATE, self.parts['train'], self.legacy, self.legacy_config, self.config)
        self.assertEqual(len(vocabulary), 4910)
        self.assertEqual(vocabulary, vectorizer.get_feature_names_out().tolist())
        np.testing.assert_allclose(vectorizer.idf_, [idf[t] for t in vocabulary], atol=1e-12, rtol=0)
        for i, category in enumerate(model.classes_):
            np.testing.assert_allclose(model.feature_log_prob_[i], [log_prob[category][t] for t in vocabulary], atol=1e-12, rtol=0)
        expected = {r['card_id']: predict(r['title'] + '\n' + r['description']) for r in self.parts['validation']}
        actual = {r['card_id']: r['prediction'] for r in read_csv(ROOT / 'results/validation_predictions.csv')
                  if r['variant'] == experiment.CANDIDATE}
        self.assertEqual(expected, actual)
        # Из независимых прогнозов строим собственную матрицу и точные F1.
        matrix = [[sum(r['category_gold'] == a and expected[r['card_id']] == b for r in self.parts['validation'])
                   for b in CLASSES] for a in CLASSES]
        self.assertEqual(matrix, [[3, 0, 0, 0], [0, 1, 0, 2], [0, 0, 3, 0], [0, 0, 0, 3]])
        f1 = [Fraction(2 * matrix[i][i], sum(matrix[i]) + sum(row[i] for row in matrix)) for i in range(4)]
        self.assertEqual(sum(f1) / 4, Fraction(13, 16))
        cost = sum(self.policy['cost_matrix'][CLASSES.index(r['category_gold'])][CLASSES.index(expected[r['card_id']])]
                   for r in self.parts['validation'])
        self.assertEqual(cost, 4)

    def test_saved_selection_follows_all_registered_conditions(self):
        metrics = experiment.read_json(ROOT / 'results/validation_metrics.json')
        guards = experiment.read_json(ROOT / 'results/special_checks.json')['variant_guards'][experiment.CANDIDATE]
        calculated = experiment.decide(metrics[experiment.BASELINE], metrics[experiment.CANDIDATE], guards, self.config)
        saved = experiment.read_json(ROOT / 'results/selection.json')
        for key, value in calculated.items():
            self.assertEqual(saved[key], value, key)
        self.assertFalse(saved['accepted'])
        self.assertEqual(saved['selected_variant'], experiment.BASELINE)
        self.assertAlmostEqual(saved['macro_f1_absolute_gain'], float(Fraction(13, 16) - Fraction(349, 420)))
        self.assertEqual(set(saved['failed_checks']), {'macro_f1_gain', 'recall_each_class_not_lower',
                         'export_precision_not_lower', 'mean_cost_not_higher', 'inherited_unknown_words_not_ok'})

    def test_changed_inputs_or_protocol_reject_before_any_fit(self):
        for name in ('input/reference_word_model.json', 'experiment.json'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = self.clone_setup(Path(temporary) / 'copy')
                with (root / name).open('a', encoding='utf-8') as stream:
                    stream.write('\n')
                with patch.object(experiment, 'fit_variant') as fit:
                    with self.assertRaisesRegex(ValueError, 'Изменён (вход|протокол)'):
                        experiment.run_validation(root)
                    fit.assert_not_called()

    def test_missing_protocol_registration_rejects_before_fit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self.clone_setup(Path(temporary) / 'copy')
            experiment.write_json(root / 'registration.json', {'protocol_commit': '0' * 40})
            with patch.object(experiment, 'fit_variant') as fit:
                with self.assertRaisesRegex(ValueError, 'Протокол не зарегистрирован'):
                    experiment.run_validation(root)
                fit.assert_not_called()

    def test_test_stage_registration_failure_cannot_fit_or_evaluate(self):
        # Валидный test-stage здесь намеренно не вызывается: только отрицательный gate.
        with tempfile.TemporaryDirectory() as temporary:
            root = self.clone_setup(Path(temporary) / 'copy', with_selection=True)
            experiment.write_json(root / 'selection_registration.json', {
                'selection_commit': '0' * 40, 'selection_sha256': experiment.sha(root / 'results/selection.json')})
            with patch.object(experiment, 'fit_variant') as fit, patch.object(experiment, 'evaluate_variant') as evaluate:
                with self.assertRaisesRegex(ValueError, 'Решение по validation не зафиксировано'):
                    experiment.run_test(root)
                fit.assert_not_called()
                evaluate.assert_not_called()

    def test_validation_trains_only_on_train_and_never_evaluates_test(self):
        original_fit, original_evaluate = experiment.fit_variant, experiment.evaluate_variant
        fitted, evaluated = [], []
        transforms = []

        def tracked_fit(name, rows, legacy, legacy_config, config):
            fitted.append((name, [(r['card_id'], r['split']) for r in rows]))
            vectorizer, model = original_fit(name, rows, legacy, legacy_config, config)
            transform = vectorizer.transform

            def tracked_transform(texts):
                texts = list(texts)
                transforms.extend(texts)
                return transform(texts)

            vectorizer.transform = tracked_transform
            return vectorizer, model

        def tracked_evaluate(name, cards, *args):
            evaluated.append((name, [r['split'] for r in cards]))
            return original_evaluate(name, cards, *args)

        with tempfile.TemporaryDirectory() as temporary:
            root = self.clone_setup(Path(temporary) / 'copy')
            with patch.object(experiment, 'fit_variant', side_effect=tracked_fit), patch.object(experiment, 'evaluate_variant', side_effect=tracked_evaluate):
                experiment.run_validation(root)
        self.assertEqual([name for name, _ in fitted], [experiment.BASELINE, experiment.CANDIDATE])
        for _, rows in fitted:
            self.assertEqual(len(rows), 24)
            self.assertTrue(all(split == 'train' for _, split in rows))
            self.assertEqual({id_ for id_, _ in rows}, {r['card_id'] for r in self.parts['train']})
        self.assertEqual([name for name, _ in evaluated], [experiment.BASELINE, experiment.CANDIDATE])
        self.assertTrue(all(splits == ['validation'] * 12 for _, splits in evaluated))
        self.assertFalse({self.legacy.card_text(r) for r in self.parts['test']} & set(transforms))

    def test_special_controls_do_not_modify_frozen_source_or_main_denominators(self):
        names = list(experiment.read_json(ROOT / 'input_hashes.json'))
        before = {name: (ROOT / name).read_bytes() for name in names}
        with tempfile.TemporaryDirectory() as temporary:
            root = self.clone_setup(Path(temporary) / 'copy')
            copied_before = {name: (root / name).read_bytes() for name in names}
            experiment.run_validation(root)
            self.assertEqual(copied_before, {name: (root / name).read_bytes() for name in names})
            metrics = experiment.read_json(root / 'results/validation_metrics.json')
            self.assertEqual({m['n'] for m in metrics.values()}, {12})
            special = experiment.read_json(root / 'results/special_checks.json')
            self.assertEqual(special['shared_rights_probe_count'], 1)
            self.assertEqual(len(special['probes']), 10)
            self.assertTrue(all(special['variant_guards'][experiment.BASELINE].values()))
        self.assertEqual(before, {name: (ROOT / name).read_bytes() for name in names})

    def test_repeated_validation_has_identical_data_not_extra_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = self.clone_setup(Path(temporary) / 'first')
            second = self.clone_setup(Path(temporary) / 'second')
            selection_first = experiment.run_validation(first)
            selection_second = experiment.run_validation(second)
            self.assertEqual(selection_first, selection_second)
            names = sorted(p.name for p in (first / 'results').iterdir() if p.is_file())
            self.assertEqual(names, sorted(p.name for p in (second / 'results').iterdir() if p.is_file()))
            for name in names:
                with self.subTest(name=name):
                    if name == 'validation_run.json':
                        a = experiment.read_json(first / 'results' / name)
                        b = experiment.read_json(second / 'results' / name)
                        self.assertTrue(a.pop('executed_at_utc'))
                        self.assertTrue(b.pop('executed_at_utc'))
                        self.assertEqual(a, b)
                    else:
                        self.assertEqual((first / 'results' / name).read_bytes(), (second / 'results' / name).read_bytes())
            metrics = experiment.read_json(first / 'results/validation_metrics.json')
            self.assertEqual([m['n'] for m in metrics.values()], [12, 12])

    def test_final_stage_trains_and_evaluates_only_selected_baseline(self):
        original_fit, original_evaluate = experiment.fit_variant, experiment.evaluate_variant
        fits, evaluations = [], []
        original_selection = (ROOT / 'results/selection.json').read_bytes()

        def tracked_fit(name, rows, *args):
            self.assertEqual(name, experiment.BASELINE, 'Candidate test запрещён')
            fits.append((name, [(row['card_id'], row['split']) for row in rows]))
            return original_fit(name, rows, *args)

        def tracked_evaluate(name, cards, *args):
            self.assertEqual(name, experiment.BASELINE, 'Candidate test запрещён')
            evaluations.append((name, [row['split'] for row in cards]))
            return original_evaluate(name, cards, *args)

        with tempfile.TemporaryDirectory() as temporary:
            root = self.clone_setup(Path(temporary) / 'copy', with_selection=True)
            input_names = list(experiment.read_json(root / 'input_hashes.json'))
            before_inputs = {name: (root / name).read_bytes() for name in input_names}
            before_selection = (root / 'results/selection.json').read_bytes()
            with patch.object(experiment, 'fit_variant', side_effect=tracked_fit), patch.object(experiment, 'evaluate_variant', side_effect=tracked_evaluate):
                report = experiment.run_test(root)
            self.assertEqual(report['selected_variant'], experiment.BASELINE)
            self.assertFalse(report['refit_train_plus_validation'])
            self.assertFalse(report['decision_revised_after_test'])
            self.assertEqual(report['representation'], experiment.read_json(root / 'results/representations.json')['variants'][experiment.BASELINE])
            self.assertEqual((root / 'results/selection.json').read_bytes(), before_selection)
            self.assertEqual(before_inputs, {name: (root / name).read_bytes() for name in input_names})
            self.assertEqual({row['variant'] for row in read_csv(root / 'results/test_predictions.csv')}, {experiment.BASELINE})
        self.assertEqual(len(fits), 1)
        self.assertEqual(len(fits[0][1]), 24)
        self.assertTrue(all(split == 'train' for _, split in fits[0][1]))
        self.assertEqual(evaluations, [(experiment.BASELINE, ['test'] * 12)])
        self.assertEqual((ROOT / 'results/selection.json').read_bytes(), original_selection)

    def test_changed_representation_stops_before_test_transformation(self):
        original_fit = experiment.fit_variant
        fits, transforms = [], []

        def tracked_fit(name, rows, *args):
            self.assertEqual(name, experiment.BASELINE, 'Candidate test запрещён')
            fits.append(name)
            vectorizer, model = original_fit(name, rows, *args)
            transform = vectorizer.transform

            def tracked_transform(texts):
                texts = list(texts)
                transforms.extend(texts)
                return transform(texts)

            vectorizer.transform = tracked_transform
            return vectorizer, model

        with tempfile.TemporaryDirectory() as temporary:
            root = self.clone_setup(Path(temporary) / 'copy', with_selection=True)
            path = root / 'results/representations.json'
            representations = experiment.read_json(path)
            representations['variants'][experiment.BASELINE]['model_weights_sha256'] = '0' * 64
            experiment.write_json(path, representations)
            with patch.object(experiment, 'fit_variant', side_effect=tracked_fit), patch.object(experiment, 'evaluate_variant') as evaluate:
                with self.assertRaisesRegex(ValueError, 'Представление или веса изменились после validation'):
                    experiment.run_test(root)
                evaluate.assert_not_called()
            self.assertFalse((root / 'results/test_metrics.json').exists())
            self.assertFalse((root / 'results/test_predictions.csv').exists())
        self.assertEqual(fits, [experiment.BASELINE])
        self.assertEqual(transforms, [])

    def test_selected_test_csv_matches_exact_manual_metrics(self):
        # Только сохранённый контроль выбранного baseline, без других моделей.
        rows = read_csv(ROOT / 'results/test_predictions.csv')
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({r['card_id'] for r in rows}), 12)
        self.assertEqual({r['variant'] for r in rows}, {experiment.BASELINE})
        matrix = [[sum(r['label'] == a and r['prediction'] == b for r in rows) for b in CLASSES] for a in CLASSES]
        self.assertEqual(matrix, [[3, 0, 0, 0], [0, 2, 0, 1], [0, 0, 2, 1], [0, 0, 0, 3]])
        f1 = [Fraction(2 * matrix[i][i], sum(matrix[i]) + sum(row[i] for row in matrix)) for i in range(4)]
        self.assertEqual(sum(f1) / 4, Fraction(67, 80))
        expected_cost = sum(self.policy['cost_matrix'][CLASSES.index(r['label'])][CLASSES.index(r['prediction'])] for r in rows)
        self.assertEqual(expected_cost, 4)
        report = experiment.read_json(ROOT / 'results/test_metrics.json')
        self.assertEqual(report['metrics']['macro_f1'], float(Fraction(67, 80)))
        self.assertEqual(report['metrics']['accuracy'], 10 / 12)
        self.assertEqual(report['metrics']['mean_cost'], 4 / 12)
        export = next(r for r in report['metrics']['per_class'] if r['category'] == 'Экспорт')
        self.assertEqual(export['precision'], 3 / 5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
