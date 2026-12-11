# Практика 1. Классическое машинное обучение (Scikit-Learn)

- **Дисциплина:** Методы машинного обучения (ММО)
- **ВУЗ:** АНО ВО «РосНОУ», кафедра ИСИиК
- **Преподаватель:** Марков Артём Алексеевич
- **Студент:** Галимский Дмитрий Евгеньевич, группа 423м

## Состав работ и результаты на `test`

| Ноутбук | Модель и метод | Датасет (Kaggle) | Baseline (`Dummy`) | Итоговая модель (`test`) |
|---|---|---|---|---|
| [1_Линейная_регрессия_LoL.ipynb](1_Линейная_регрессия_LoL.ipynb) | `OLS` / `Ridge` / `Poly(2)+Ridge` (`GridSearchCV`) | [League of Legends 10 min](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min) | MAE 1192.43, R2 0.0000 | **MAE 283.54 gold**, RMSE 363.51, **R2 0.9417**, MAPE 1.71% |
| [2_Логистическая_регрессия_CSGO.ipynb](2_Логистическая_регрессия_CSGO.ipynb) | `LogisticRegression` (`GridSearchCV`) + `ColumnTransformer` | [CS:GO Round Winner](https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification) | Acc 0.5107, AUC 0.5000 | **Acc 0.7647**, F1 0.7595, **ROC-AUC 0.8570** |
| [3_Дерево_решений_Pokemon.ipynb](3_Дерево_решений_Pokemon.ipynb) | `DecisionTreeClassifier` (ручной перебор `max_depth=1..10`, `plot_tree`) | [Pokemon with stats](https://www.kaggle.com/datasets/abcsds/pokemon) | Acc 0.9187, Macro F1 0.4788 | **Acc 0.9250**, F1(1) 0.4545, **Macro F1 0.7071**, AUC 0.6766 |
| [4_Случайный_лес_Chess.ipynb](4_Случайный_лес_Chess.ipynb) | `RandomForestClassifier` (`RandomizedSearchCV`, сравнение `class_weight`) | [Chess Game Dataset (Lichess)](https://www.kaggle.com/datasets/datasnaek/chess) | Acc 0.4995, Macro F1 0.2221 | **Acc 0.6140**, **Macro F1 0.4160**, Weighted F1 0.5967 |

## Методология
- Все преобразования (`StandardScaler`, `OneHotEncoder`) объединены в `Pipeline`/`ColumnTransformer` и обучаются строго на `train`.
- В каждом ноутбуке проведены проверка пропусков, точных и неявных дубликатов, диагностика выбросов по IQR, EDA с полной матрицей корреляций без маски и однократный замер на отложенном `test`.

## Запуск
```bash
pip install -r requirements.txt
```
Откройте нужный `.ipynb` локально или в Google Colab. Датасеты загружаются автоматически через `kagglehub`.

## Лицензия
Проект распространяется под лицензией [MIT](LICENSE).
