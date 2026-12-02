# Лабораторная работа 6. Разметка и подготовка данных

Проект: система управления знаниями для производства видеороликов и моушн-графики.

| Результат | Файл |
|---|---|
| Инструкция разметчика 1.0 | [annotation_guideline.md](annotation_guideline.md) |
| Пилот, исходные ответы | [pilot_initial.csv](annotations/pilot_initial.csv) |
| Финальные предварительные метки | [pilot_final.csv](annotations/pilot_final.csv) |
| Основания и спорный случай | [decision_log.csv](annotations/decision_log.csv) |
| Статистика и альтернативный контроль | [annotation_results.md](annotation_results.md) |
| Набор 2.0.1 и разделение | [clean.jsonl](data/clean.jsonl), [split_manifest.csv](data/split_manifest.csv), [VERSION.json](VERSION.json) |
| Код подготовки и проверок | [prepare.py](prepare.py), [test_preprocessing.py](test_preprocessing.py) |
| Обновлённая Data Card | [data_card.md](data_card.md) |

[Выполненный notebook](lab06_annotation.ipynb) содержит инструкцию, код, статистику, контроль и паспорт. [Открыть в Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-06-annotation/lab06_annotation.ipynb).

Пилот состоял из 12 train-карточек. Разметку и разбор выполнил ИИ-ассистент; независимого второго человека не было. Альтернативой стала проверка правил, цитат и шести пограничных ситуаций. Каппа не рассчитывалась. Набор остался синтетическим, все метки предварительные; 36 карточек вне пилота не пересматривались.

Для повторной подготовки нужен Python 3.10+, сторонние пакеты не требуются:

```bash
python prepare.py
python test_preprocessing.py
```

Notebook дополнительно использует стандартный интерфейс Jupyter/IPython. При первом запуске notebook скачивает входные файлы из закреплённой версии GitHub. Контрольные суммы проверяются автоматически; подключение Диска и ручная загрузка файлов не нужны. Тексты при запуске не генерируются. Полный код подготовки показан в ячейке notebook.

Первичные метки и инструкция защищены input_hashes.json. Версии набора, инструкции, меток и предобработки записываются из единого config.json. Повторный запуск перезаписывает только результаты подготовки. В data/vectorizer.json записаны веса, рассчитанные только по train; features содержит разреженные векторы, labels_*.csv - отдельные целевые метки и их статусы.

Тексты имеют учебный допуск, открытая лицензия не объявлена. Методические указания МУ_ЛР_06.docx и три примера из папки ЛР 6 использованы как образец структуры. [Исходное задание курса](https://github.com/Irina-64/ml-creative-technologies-course/blob/main/source_prompts/06.md).
