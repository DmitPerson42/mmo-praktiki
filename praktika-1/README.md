# Практика 1. Классические алгоритмы машинного обучения (упрощённая версия)

**Дисциплина:** Методы машинного обучения (ММО)  
**Кафедра:** Интеллектуальных информационных систем и кибербезопасности  
**ВУЗ:** АНО ВО РосНОУ  
**Преподаватель:** Марков Артём Алексеевич  
**Студент:** Галимский Дмитрий Евгеньевич, группа 413м  

Минималистичная реализация 4 классических моделей машинного обучения строго по требованиям `ТЗ_Практики_1-3.pdf` и замечаниям преподавателя: только необходимый минимум чистого кода, понятный для объяснения на защите.

---

## Состав и датасеты

| № | Файл | Модель | Датасет | Источник |
|---|---|---|---|---|
| 1 | `1_Линейная_регрессия.ipynb` | Линейная регрессия / `Ridge` (`GridSearchCV`) | California Housing (20640 x 8) | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) / [StatLib](https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html) |
| 2 | `2_Логистическая_регрессия.ipynb` | Логистическая регрессия (`GridSearchCV`) | Breast Cancer Wisconsin (569 x 30) | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) / [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) |
| 3 | `3_Дерево_решений.ipynb` | Дерево решений (`max_depth=2`) | Iris (150 x 4, 149 после удаления дубликата) | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) / [UCI](https://archive.ics.uci.edu/dataset/53/iris) |
| 4 | `4_Случайный_лес.ipynb` | Случайный лес (`RandomizedSearchCV`) | Wine (178 x 13) | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) / [UCI](https://archive.ics.uci.edu/dataset/109/wine) |

---

## Результаты на тестовой выборке (`test`)

| № | Модель | Метрики на тесте | Базовая линия (`Dummy`) |
|---|---|---|---|
| 1 | `Ridge(alpha=0.1)` (California Housing, в `$`) | `MAE = 53 330.17 $`, `RMSE = 74 951.52 $`, `R2 = 0.5713` | `DummyRegressor(mean)`: `MAE = 90 529.57 $`, `RMSE = 114 480.56 $`, `R2 = -0.0001` |
| 2 | `LogisticRegression(C=0.1)` (Breast Cancer) | `Accuracy = 0.9825`, `Precision = 0.9726`, `Recall = 1.0000`, `F1 = 0.9861`, `ROC-AUC = 0.9954` | `DummyClassifier(most_frequent)`: `Accuracy = 0.6228`, `F1 = 0.7676`, `ROC-AUC = 0.5000` |
| 3 | `DecisionTreeClassifier(max_depth=2)` (Iris) | `Accuracy = 0.9000`, `Macro F1 = 0.8977` | `DummyClassifier(most_frequent)`: `Accuracy = 0.3333`, `Macro F1 = 0.1667` |
| 4 | `RandomForestClassifier` (Wine) | `Accuracy = 1.0000`, `Macro F1 = 1.0000` | `DummyClassifier(most_frequent)`: `Accuracy = 0.3889`, `Macro F1 = 0.1867` |

---

## Что соблюдено по ТЗ

- **Ячейка 1 (код):** только `%pip install -q ...`.
- **Ячейка 2 (код):** все импорты и `SEED = 42` (поздних импортов по ноутбуку нет).
- **Структура:** пояснения в Markdown, логика в коде; в каждом ноутбуке по 14 ячеек (7 Markdown + 7 Code, ~87-107 строк кода).
- **Очистка и EDA:** явные проверки пропусков (`isna().sum()`), дубликатов (`duplicated().sum()`), выбросов (IQR), графики распределений и полные матрицы корреляций без маски.
- **Оценка:** разделение на `train / val / test` (60 / 20 / 20), сравнение с `DummyRegressor` / `DummyClassifier`.

## Как запустить

```bash
pip install -r requirements.txt
```

В Google Colab достаточно открыть нужный `.ipynb` и нажать **Среда выполнения -> Выполнить все**.

## Коммиты
Все коммиты в репозитории пишутся на английском языке (All commits are written in English).
