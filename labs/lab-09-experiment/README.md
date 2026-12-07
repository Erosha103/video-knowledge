# Лабораторная работа 9. Эксперимент с улучшением

Сравнил словесный TF-IDF и char_wb 3-5 при прежнем MultinomialNB. H1 не подтвердилась: macro-F1 снизился с 0,8310 до 0,8125.

[Открыть в Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-09-experiment/lab09_experiment.ipynb).

## Запуск

Python 3.12, из папки работы:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py validate
python experiment.py test
```

Первая фаза сравнила варианты и сохранила выбор, вторая проверила выбранный вариант на test. Для повтора сохранил конфигурацию и обе регистрации.

## Материалы

| Результат | Файл |
|---|---|
| Гипотеза и условия | [experiment_plan.md](experiment_plan.md) |
| Конфигурация | [experiment.json](experiment.json) |
| Журнал | [experiment_log.md](experiment_log.md) |
| Сравнение | [comparison.md](comparison.md) |
| Вывод и решение | [decision.md](decision.md) |

Эксперимент завершён. Кандидат отклонён; готовность baseline к пользовательскому применению не подтверждена. Данные синтетические, метки предварительные.
