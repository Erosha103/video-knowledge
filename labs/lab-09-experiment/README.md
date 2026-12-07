# Лабораторная работа 9. Эксперимент с улучшением

[Открыть в Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-09-experiment/lab09_experiment.ipynb)

Проверил H1 для классификации карточек видеопроизводства: словесный TF-IDF заменил на char_wb 3-5 при прежнем MultinomialNB. Условия зафиксировал до первого запуска кандидата. Гипотеза не подтвердилась: macro-F1 снизился с 0,8310 до 0,8125, защитные показатели тоже ухудшились.

## Запуск

Python 3.12, из папки работы:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py validate
python experiment.py test
```

Фаза test требует сохранённого решения по validation и его регистрации. При повторении запуска условия и решение должны совпасть с опубликованными; test не используется для настройки.

## Материалы

| Результат | Файл |
|---|---|
| Гипотеза и контрольные условия | [experiment_plan.md](experiment_plan.md) |
| Конфигурация | [experiment.json](experiment.json) |
| Журнал запуска | [experiment_log.md](experiment_log.md) |
| Сравнение вариантов | [comparison.md](comparison.md) |
| Интерпретация и решение | [decision.md](decision.md) |

Все карточки синтетические, метки предварительные. Отложенная проверка выбранного baseline не подтвердила продуктовый допуск по precision Экспорта. Подробности и ограничения сохранил в решении.
