# Лабораторная работа 7. Baseline для карточек видеопроизводства

Сравнил частотный контроль и TF-IDF + MultinomialNB для классификации карточек знаний. По названию и описанию определил одну из четырёх категорий: Подготовка, Монтаж, Моушн-графика или Экспорт.

## Запуск

Из папки этой работы, Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python baseline.py run
```

Команда воспроизвела обучение и оценку, результаты сохранила в `results/`.

[Открыть notebook в Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-07-baseline/lab07_baseline.ipynb). Для первого запуска нужен интернет.

## Условия и результат

Использовал набор 2.0.1: 24 train-карточки, 12 validation и 12 test. Темы между частями не пересекались. В признаки передал только `title` и `description`; словарь и IDF построил на train. У MultinomialNB задал alpha=1, параметры не подбирал. Алгоритмы детерминированы, seed не понадобился. Test не оценивал.

| Решение | Macro-F1 | Accuracy | Верно |
|---|---:|---:|---:|
| Частотный класс | 0,1000 | 0,2500 | 3/12 |
| TF-IDF + MultinomialNB | 0,8310 | 0,8333 | 10/12 |

Все 48 карточек синтетические, созданы с помощью ИИ. Метки предварительные, независимой проверки человеком не было. Результат не переносил на реальные рабочие архивы.

## Материалы работы

| Материал | Файл |
|---|---|
| Код baseline | [baseline.py](baseline.py) |
| Фиксированные настройки | [settings.json](settings.json), [описание условий](settings.md) |
| Таблица метрик | [metrics.csv](results/metrics.csv) |
| Все случаи validation | [validation_predictions.csv](results/validation_predictions.csv) |
| Удачные случаи, ошибки и следующая гипотеза | [baseline_findings.md](baseline_findings.md) |

В validation было всего 12 карточек. Показал все 10 верных ответов и две ошибки текстового baseline, поэтому меньший объём относительно требования 10+10 обосновал размером набора.
