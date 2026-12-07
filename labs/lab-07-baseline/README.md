# Лабораторная работа 7. Baseline для карточек видеопроизводства

[Открыть notebook в Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-07-baseline/lab07_baseline.ipynb)

Подготовил простой классификатор для проекта системы управления знаниями о производстве видео и моушн-графики. По названию и описанию карточки он предложил одну из четырёх категорий: Подготовка, Монтаж, Моушн-графика или Экспорт.

Сравнил два решения. Частотный контроль всегда выбрал самый частый train-класс. Текстовый baseline использовал TF-IDF и MultinomialNB с alpha=1. Перебор параметров не проводил. LogisticRegression и другие улучшения оставил следующим работам.

## Запуск

Из папки этой работы, Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python baseline.py run
python baseline.py predict --title "Кодек итогового файла" --description "Проверь разрешение и размер файла."
```

Команда `run` проверила хеши входов, обучила оба решения только на train и сохранила оценку validation в `results/`. `predict` повторно обучил этот небольшой baseline на тех же train-карточках перед прогнозом. В `model.json` сохранил снимок весов для сравнения запусков, отдельного загрузчика этого файла не добавлял. Для проверки реализации: `python -m unittest -v test_baseline.py`. Notebook `lab07_baseline.ipynb` вызвал тот же модуль; первая ячейка загрузила закреплённый снимок файлов и библиотеки. При первом запуске в Colab нужен интернет.

## Данные и оценка

Использовал набор 2.0.1 из ЛР 6: 48 карточек, по 12 на категорию. Сохранил групповой split: 24 train, 12 validation, 12 test. В каждом split оказались разные темы. Общий источник и способ создания остались, поэтому независимости по авторам здесь нет.

В модель передал только `title` и `description`. Словарь из 415 токенов и IDF пересчитал только на train и сверил с ЛР 6. ID, теги, категории и группы в признаки не добавлял. Test не оценивал. Он уже просматривался при EDA, поэтому для будущей независимой проверки на реальных материалах потребуется новый набор.

Основной метрикой сохранил macro-F1 из постановки проекта в ЛР 2. Дополнительно рассчитал accuracy, показатели каждого класса и матрицу ошибок. ЛР 3 о качестве вина была отдельной задачей и в этот проект не входила. Поисковые NDCG и top-3 из образца ЛР 7 здесь не использовал.

Все карточки синтетические, тексты были созданы с помощью ИИ. Метки предварительные; независимой проверки человеком не было. Оценка отражает совпадение с этими метками и не доказывает качество на рабочих архивах. Исходный паспорт и статусы сохранил в `input/`. Учебные тексты разрешены для этого комплекта, открытая лицензия на них не объявлена.

## Файлы

- `baseline.py` - отдельный модуль: загрузка, представление, обучение, прогноз и оценка.
- `settings.json`, `settings.md`, `requirements.txt`, `input_hashes.json` - условия запуска и контроль неизменности.
- `results/metrics.csv`, `metrics.json`, `per_class.csv`, `confusion_matrix.csv` - метрики и условия оценки.
- `results/validation_predictions.csv`, `validation_cases.json` - все прогнозы validation и признаки для разбора.
- `results/model.json`, `environment.json`, `input_probes.json` - параметры обученного baseline, фактическое окружение и граничные пробы.
- `baseline_findings.md` - удачные случаи, ошибки и следующая гипотеза.
- `lab07_baseline.ipynb` - запуск и результаты в одном notebook.

## Источники

- [Методичка ЛР 7](https://github.com/Irina-64/ml-creative-technologies-course/tree/main/labs/07).
- [Подготовленные данные ЛР 6](https://github.com/Erosha103/video-knowledge/tree/11fa6ecbc578a85c8aa977fe87d21c9d0b950332/labs/lab-06-annotation).
- [MultinomialNB](https://scikit-learn.org/1.7/modules/generated/sklearn.naive_bayes.MultinomialNB.html), [TF-IDF](https://scikit-learn.org/1.7/modules/feature_extraction.html#text-feature-extraction), [метрики классификации](https://scikit-learn.org/1.7/modules/model_evaluation.html#classification-metrics).
