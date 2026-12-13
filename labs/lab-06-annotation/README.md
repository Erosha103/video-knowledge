# ЛР 6. Разметка карточек видеопроизводства

Артём Ерошенков. Проект: система управления знаниями для производства видеороликов и моушн-графики.

[Notebook](Eroshenkov_Artem_LR6_annotation.ipynb) · [Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-06-annotation/Eroshenkov_Artem_LR6_annotation.ipynb)

Для подготовки и проверок нужен Python 3.10+, сторонние библиотеки не требуются:

```bash
python prepare.py
python test_preprocessing.py
```

| Требуемый результат | Файл |
|---|---|
| Инструкция | annotation_guideline.md |
| Пилот и повторный разбор | annotations/pilot_initial.csv, annotations/pilot_review.csv, annotations/pilot_final.csv |
| Статистика и контроль | annotation_results.md, results/agreement.json |
| Журнал и карантин | annotations/decision_log.csv, annotations/quarantine.csv |
| Версия набора | VERSION.json, data/clean.jsonl, data/split_manifest.csv |
| Предобработка | prepare.py, test_preprocessing.py |
| Обновлённая Data Card | data_card.md |
| Материалы в Word | submission/ |

Набор 2.0.2: 54 исходные записи, 48 после очистки, split 24/12/12. Пилот - 12 train-карточек. Отдельный повторный разбор сохранил метки: 12/12 совпадений, каппа 1,0. Оба прохода выполнил ИИ с доступной историей; это зависимый контроль, не согласие людей. **Критерий одинакового применения классов разными людьми не достигнут.** Шаблон для человеческого прохода: annotations/human_review_template.csv.

Итоговая метка поступает из повторного разбора; спорные и изменённые темы сохраняются в карантине до проверки связанных формулировок. В текущем выпуске исправлений меток и карточек в карантине нет. Все метки предварительные. Данные синтетические, открытая лицензия не объявлена. Словарь и IDF рассчитаны только по train; модель в ЛР 6 не обучалась.
