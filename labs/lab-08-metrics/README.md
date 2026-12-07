# Лабораторная работа 8. Метрики и анализ ошибок

Для карточек видеопроизводства выбрал метрики, разобрал baseline по сегментам и сформулировал гипотезу для ЛР 9.

## Запуск

Python 3.12, из папки работы:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
```

Результаты сохранил в results/, настройки анализа в policy.json.

[Открыть в Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-08-metrics/lab08_metrics.ipynb).

## Материалы

| Результат | Файл |
|---|---|
| Метрики и пороги | [metric_spec.md](metric_spec.md) |
| Ручной расчёт | [manual_calculation.md](manual_calculation.md) |
| Сегменты, таксономия и риски | [error_taxonomy.md](error_taxonomy.md) |
| Вывод и H1 | [hypothesis.md](hypothesis.md) |
| Матрица ошибок и показатели классов | [confusion_matrix.csv](results/confusion_matrix.csv), [per_class.csv](results/per_class.csv) |
| Все сегменты и ответы | [segments.csv](results/segments.csv), [validation_analysis.csv](results/validation_analysis.csv) |

Данные синтетические, метки предварительные. Test и пользовательскую полезность не оценивал.
