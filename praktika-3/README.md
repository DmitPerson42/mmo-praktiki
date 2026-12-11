# Практика 3. Fine-Tuning RuBERT (классификация фейковых новостей)

- **Дисциплина:** Методы машинного обучения (ММО)
- **ВУЗ:** АНО ВО РосНОУ, кафедра ИСИиК
- **Преподаватель:** Марков Артём Алексеевич
- **Студент:** Галимский Дмитрий Евгеньевич, группа 423м

## Описание работы
Компактный ноутбук [Praktika_3_RuBERT_Fake_News_v3.ipynb](Praktika_3_RuBERT_Fake_News_v3.ipynb) для дообучения предобученного трансформера `tellowit/rubert-fake-news-classification` на русскоязычных новостях:
- класс `1` (фейк / сатира): `Arigadam/panarama-news-2025-2024`;
- класс `0` (реальные новости): `Sovenok-Hacker/lenta-mini-171733`.

Используемые функции библиотеки `transformers`:
- `set_seed`, `AutoTokenizer`, `AutoModelForSequenceClassification`;
- `DataCollatorWithPadding`, `TrainingArguments`, `Trainer`, `EarlyStoppingCallback`;
- `pipeline("text-classification")` для проверки модели на своих текстах.

Также в ноутбуке есть очистка данных (пропуски, дубликаты, выбросы IQR), EDA с графиками и полной матрицей корреляции, сравнение с `DummyClassifier` и замер до/после дообучения.

## Запуск
Рекомендуется запускать в Google Colab с GPU T4 (на CPU обучение RuBERT занимает много времени):
```bash
pip install -r requirements.txt
```
Откройте `Praktika_3_RuBERT_Fake_News_v3.ipynb` и выполните все ячейки последовательно.

## Коммиты
Все коммиты в репозитории пишутся на английском языке (All commits are written in English).

## Лицензия
[MIT](../LICENSE)
