# Практика 2. Базовые архитектуры нейронных сетей (PyTorch)

- **Дисциплина:** Методы машинного обучения (ММО)
- **ВУЗ:** АНО ВО «РосНОУ», кафедра ИСИиК
- **Преподаватель:** Марков Артём Алексеевич
- **Студент:** Галимский Дмитрий Евгеньевич, группа 423м

## Состав работ и результаты на `test`

| Ноутбук | Архитектура | Датасет | Baseline | Итоговая модель (`test`) |
|---|---|---|---|---|
| [1_Полносвязная_нейронная_сеть_Penguins.ipynb](1_Полносвязная_нейронная_сеть_Penguins.ipynb) | `MLP` (`Linear+BN+ReLU+Dropout`, `drop_last=True`) | [Palmer Penguins](https://github.com/mwaskom/seaborn-data) (`seaborn`) | `DummyClassifier`: Acc 0.4348, Macro F1 0.2020 | **Acc 0.9855**, **Macro F1 0.9829**, Weighted F1 0.9856 |
| [2_Сверточная_нейронная_сеть_MNIST.ipynb](2_Сверточная_нейронная_сеть_MNIST.ipynb) | `CNN` (3 блока `Conv2d+BN+ReLU+Pool`, `drop_last=True`) | [MNIST](https://yann.lecun.com/exdb/mnist/) (`torchvision`) | `DummyClassifier`: Acc 0.1135, Macro F1 0.0204 | **Acc 0.9719**, **Macro F1 0.9718**, 281 ошибка / 10 000 |
| [3_Рекуррентная_нейронная_сеть_Airline_LSTM.ipynb](3_Рекуррентная_нейронная_сеть_Airline_LSTM.ipynb) | `LSTM` + `Linear`, `clip_grad_norm_`, `diff(log1p)+MinMaxScaler` | [Airline Passengers](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv) | `Seasonal Naive (y[t-12])`: MAE 47.58, RMSE 49.99, MAPE 10.52% | **MAE 17.08**, **RMSE 21.23**, **MAPE 3.74%** |

## Ключевые улучшения
- Во всех моделях предобработка (`ColumnTransformer`, расчёт статистик нормализации, `MinMaxScaler`) выполняется строго после разбиения на выборке `train`.
- В `train_loader` для табличной `MLP` и свёрточной `CNN` установлен параметр `drop_last=True` для исключения сбоев `BatchNorm` на единичном батче.
- Для временного ряда `Airline Passengers` проведён хронологический сплит без перемешивания, сравнение исходной шкалы, `log1p` и стационарных лог-разностей `diff(log1p)` против наивного и сезонного наивного прогнозов.

## Запуск
```bash
pip install -r requirements.txt
```
Откройте нужный `.ipynb` локально или в Google Colab. Данные загружаются автоматически.

## Лицензия
Проект распространяется под лицензией [MIT](LICENSE).
