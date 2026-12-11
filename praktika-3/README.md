# Практика 3. Глубокое обучение и Fine-Tuning: детекция фейковых новостей (RuBERT)

- **Дисциплина:** Методы машинного обучения (ММО)
- **ВУЗ:** АНО ВО «РосНОУ», кафедра ИСИиК
- **Преподаватель:** Марков Артём Алексеевич
- **Студент:** Галимский Дмитрий Евгеньевич, группа 423м

## Описание работы
Исследование сдвига домена (domain shift) и дообучение (Fine-Tuning) предобученной русскоязычной модели-трансформера `tellowit/rubert-fake-news-classification` (на базе `DeepPavlov/rubert-base-cased`) на корпусе современных русскоязычных новостей:
- класс `1` (фейк / сатира): `Arigadam/panarama-news-2025-2024` (Hugging Face, лицензия MIT);
- класс `0` (реальные новости): `Sovenok-Hacker/lenta-mini-171733` (Hugging Face, лицензия Apache-2.0).

В ноутбуке [Praktika_3_RuBERT_Fake_News_v3.ipynb](Praktika_3_RuBERT_Fake_News_v3.ipynb) реализованы:
- очистка HTML и нормализованных дубликатов, балансировка классов, диагностика выбросов по длине текста (IQR) и полная матрица корреляций текстовых характеристик без маски;
- стратифицированное разбиение `train / val / test` (`70 / 15 / 15`) и упаковка в `datasets.DatasetDict` с `DataCollatorWithPadding`;
- базовая линия `DummyClassifier(strategy="most_frequent")` и замер качества предобученного RuBERT до дообучения;
- полноценное дообучение через `transformers.Trainer` с потолком `EPOCHS = 30`, автоматической остановкой `EarlyStoppingCallback` по `eval_loss` (`patience=2`, `threshold=0.001`) и откатом к лучшим весам (`load_best_model_at_end=True`);
- единый флаг `USE_FP16 = torch.cuda.is_available()` (устранён конфликт `AcceleratorState` в Google Colab);
- инференс через `transformers.pipeline("text-classification")`.

## Запуск
Рекомендуется запускать в Google Colab с ускорителем **GPU T4**:
```bash
pip install -r requirements.txt
```
Откройте `Praktika_3_RuBERT_Fake_News_v3.ipynb` и выполните все ячейки последовательно (`Runtime -> Run all`).

## Лицензия
Проект распространяется под лицензией [MIT](LICENSE).
