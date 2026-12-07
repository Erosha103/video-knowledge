# Журнал эксперимента E01

Автор проекта: Артём Ерошенков. Код эксперимента и запуск подготовлены ИИ-ассистентом Codex по заданию автора.

## До запуска

2026-12-07T18:28:04+00:00 (UTC). Перенёс H1 из ЛР 8 до обучения кандидата: словесный TF-IDF заменяется на char_wb 3-5; ожидаемый абсолютный прирост macro-F1 не меньше 0,05 при сохранении всех защитных условий. Полные условия записал в experiment_plan.md и experiment.json, первичную запись сохранил в input/pre_run_log.json. Результаты кандидата ещё не получены.

## Validation

2026-12-07T18:30:58+00:00 (UTC). Выполнил `python experiment.py validate`. Протокол до запуска: [7ac5ec7](https://github.com/Erosha103/video-knowledge/commit/7ac5ec70ab74a466985b43d485a623d69e30a81c).

Проверяемое изменение проекта находится в experiment.py, функции fit_variant: заменил представление карточки на char_wb 3-5 при том же NB. Baseline воспроизвёл все прежние прогнозы по ID; коэффициенты совпали с исходными.

Macro-F1: 0,83095238 → 0,8125; accuracy: 10/12 → 10/12; стоимость: 3/12 → 4/12. H1 не подтверждена, выбран word_tfidf_nb. Записал решение до test. Артефакт запуска: [validation_run.json](results/validation_run.json), конфигурация: [experiment.json](experiment.json), все ответы: [validation_predictions.csv](results/validation_predictions.csv), хеши IDF и представлений: [representations.json](results/representations.json). Фактические версии Python и библиотек сохранил в results/environment.json.

## Фиксация решения и test

Выбор word_tfidf_nb сохранён отдельным [commit ce4b274](https://github.com/Erosha103/video-knowledge/commit/ce4b274cf08dae34f6583717b9ffcf47a947f052). Публикацию selection.json прочитал через GitHub до test; регистрацию сохранил в selection_registration.json.

2026-12-07T18:34:26+00:00 (UTC). Выполнил `python experiment.py test` только для выбранного baseline. Macro-F1=0,8375, accuracy=10/12, precision Экспорта=0,60, стоимость=4/12. Представление и веса совпали с validation. Результат не использовал для настройки; решение H1 не менял. Артефакты запуска: [test_run.json](results/test_run.json), [test_metrics.json](results/test_metrics.json), [test_predictions.csv](results/test_predictions.csv).

Проверка отложенных групп не подтвердила продуктовый допуск baseline по защите Экспорта. Данные и условия не исправлял после результата. Повторный запуск нужен для проверки воспроизводимости, а не увеличения числа независимых наблюдений.

Первичные запуски сохранены в JSON-журналах выше. Повтор полного эксперимента и его результаты находятся в [выполненном notebook](lab09_experiment.ipynb).
