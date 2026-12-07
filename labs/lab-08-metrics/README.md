# Лабораторная работа 8. Метрики и анализ ошибок

[Открыть notebook в Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-08-metrics/lab08_metrics.ipynb)

Для классификации карточек видеопроизводства выбрал систему показателей, воспроизвёл baseline и разобрал его ошибки по классам, темам и покрытию словарём. Новое решение не обучал: проверил прежние параметры и сформулировал одну гипотезу для следующего эксперимента.

## Запуск

Python 3.12, из папки работы:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
```

Расчёты сохранил в results/. Неизменные входы baseline находятся в input/lab7/, их SHA-256 в input_hashes.json. Настройки анализа и условную стоимость ошибок записал в policy.json. Снимок соответствует commit `09a0b46158b8e95ccc283ff9a268d7c612db28e6` проекта video-knowledge.

## Материалы

| Результат | Файл |
|---|---|
| Система метрик и пороги | [metric_spec.md](metric_spec.md) |
| Ручной расчёт и сверка | [manual_calculation.md](manual_calculation.md) |
| Baseline по сегментам, taxonomy и риски | [error_taxonomy.md](error_taxonomy.md) |
| Вывод и гипотеза для ЛР 9 | [hypothesis.md](hypothesis.md) |
| Матрица ошибок и показатели классов | [confusion_matrix.csv](results/confusion_matrix.csv), [per_class.csv](results/per_class.csv) |
| Все сегменты и ответы | [segments.csv](results/segments.csv), [validation_analysis.csv](results/validation_analysis.csv) |

Все 48 карточек синтетические, метки предварительные, независимой проверки человеком не было. Test не оценивал, пользовательские показатели не измерял. Числа отражают текущий учебный набор.
