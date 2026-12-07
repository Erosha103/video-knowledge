# Лабораторная работа 10. Выбор архитектуры и инструментов

Для карточек видеопроизводства выбрал локальную модульную архитектуру на словесном TF-IDF + NB с ручным резервным режимом. Сравнил три варианта на одном сценарии. Статус текущего выпуска not_ready сохранил по результатам ЛР 9.

| Материал | Текст | Word |
|---|---|---|
| Матрица выбора | [architecture_matrix.md](architecture_matrix.md) | [Скачать](submission/architecture_matrix.docx) |
| Схема и обмен данными | [architecture.md](architecture.md) | [Скачать](submission/architecture.docx) |
| Инструменты, решение и допущения | [architecture_decision.md](architecture_decision.md) | [Скачать](submission/architecture_decision.docx) |

Схема: [PNG](assets/architecture.png), [SVG](assets/architecture.svg). В Word схема включена в документ.

Общая оболочка здесь спроектирована; ML-эксперимент для обоснования уже сохранён в [ЛР 9](../lab-09-experiment/README.md). Установка новой модели или платный API для чтения этой работы не нужны.
