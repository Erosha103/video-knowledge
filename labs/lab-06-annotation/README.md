# ЛР 6. Разметка карточек видеопроизводства

Ерошенков Артём Олегович. Проект: система управления знаниями для производства видеороликов и моушн-графики.

[Notebook](Eroshenkov_Artem_LR6_annotation.ipynb) · [Google Colab](https://colab.research.google.com/github/Erosha103/video-knowledge/blob/main/labs/lab-06-annotation/Eroshenkov_Artem_LR6_annotation.ipynb)

Python 3.10+, для подготовки и проверок сторонние библиотеки не требуются:

```bash
python prepare.py
python test_preprocessing.py
```

| Результат | Файлы |
|---|---|
| Инструкция | annotation_guideline.md |
| Исходные человеческие ответы | annotations/source_documents/, annotations/Eroshenkov_Artem_LR6_initial.csv, annotations/Zhukov_Maksim_LR6_initial.csv |
| Итоги и журнал | annotations/pilot_final.csv, annotations/decision_log.csv |
| Согласие и статистика | annotation_results.md, results/agreement.json, results/annotation_statistics.json |
| Версия набора | VERSION.json, data/clean.jsonl, data/split_manifest.csv |
| Предобработка | prepare.py, test_preprocessing.py |
| Data Card | data_card.md |
| Материалы для сдачи в Word | submission/ |

Набор 2.1.0: 54 исходные записи, 48 после очистки, split 24/12/12. Ерошенков Артём Олегович и Жуков Максим Андреевич заполнили отдельные бланки на 12 одинаковых train-карточек. Самостоятельность заполнения подтверждена участником проекта. Совпали 12/12 категорий, доля совпадений 1,0, ожидаемое согласие 0,25, каппа 1,0. Это результат небольшого учебного пилота; остальные 36 карточек не проходили двойную человеческую разметку.

Первичные DOCX сохранены без изменений. Дата Жукова в исходнике 06.12 исправлена в учёте на 13.12.2026 по подтверждению пользователя; запись об этом находится в input/human_provenance.json. ИИ-пилот сохранён отдельно в annotations/ai_history и в согласие людей не включён. Тексты карточек и исходная инструкция подготовлены с помощью ИИ.

При расхождении или спорной метке сохраняются оба ответа и журнал, связанная тема помещается в карантин до человеческого разбора. Сейчас расхождений и карантина нет. Словарь и IDF вычислены только по train; test и категории не изменены. Данные синтетические, открытая лицензия не объявлена. Классификатор в ЛР 6 не обучался.
