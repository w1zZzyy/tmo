# Лабораторная работа №3
## Подготовка обучающей и тестовой выборки, кросс-валидация и подбор гиперпараметров KNN

### Цель работы
Изучить подготовку данных, разделение на обучающую и тестовую выборки, а также подбор гиперпараметров метода ближайших соседей с использованием кросс-валидации.

### Датасет
Использован датасет `Teen_Mental_Health_Dataset.csv` (1200 строк, 13 признаков).

- Целевая переменная: `depression_label` (бинарная классификация: 0/1)
- Распределение классов: `0 = 1169`, `1 = 31` (выраженный дисбаланс классов)
- Пропуски: отсутствуют

---

### Текст программы
Полная версия находится в `Lab3.ipynb`. Ниже приведены ключевые фрагменты.

#### 1) Загрузка данных и подготовка признаков

```python
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RANDOM_STATE = 42

df = pd.read_csv("Teen_Mental_Health_Dataset.csv")
X = df.drop(columns=["depression_label"])
y = df["depression_label"]

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols)
])
```

#### 2) Разделение выборки (`train_test_split`)

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)
```

Размеры выборок:
- обучающая: `(960, 12)`
- тестовая: `(240, 12)`

#### 3) Базовая модель KNN (произвольный K)

```python
base_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", KNeighborsClassifier(n_neighbors=5))
])

base_model.fit(X_train, y_train)
base_pred = base_model.predict(X_test)
base_prob = base_model.predict_proba(X_test)[:, 1]
```

#### 4) Подбор K через `GridSearchCV` и `RandomizedSearchCV`

```python
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV,
    StratifiedKFold, RepeatedStratifiedKFold
)

param_grid = {
    "model__n_neighbors": list(range(1, 51, 2)),
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2]
}

# Стратегия CV №1
cv_grid = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grid_search = GridSearchCV(
    Pipeline([("preprocessor", preprocessor), ("model", KNeighborsClassifier())]),
    param_grid=param_grid,
    scoring="f1",
    cv=cv_grid,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
best_grid_model = grid_search.best_estimator_

param_dist = {
    "model__n_neighbors": list(range(1, 101)),
    "model__weights": ["uniform", "distance"],
    "model__p": [1, 2]
}

# Стратегия CV №2
cv_random = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)

random_search = RandomizedSearchCV(
    Pipeline([("preprocessor", preprocessor), ("model", KNeighborsClassifier())]),
    param_distributions=param_dist,
    n_iter=40,
    scoring="f1",
    cv=cv_random,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

random_search.fit(X_train, y_train)
best_random_model = random_search.best_estimator_
```

---

### Результаты

Лучшие параметры:
- `GridSearchCV`: `n_neighbors=1`, `weights='uniform'`, `p=2`, `CV F1 = 0.1208`
- `RandomizedSearchCV`: `n_neighbors=1`, `weights='uniform'`, `p=1`, `CV F1 = 0.1859`

Метрики на тестовой выборке:

| Модель | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| KNN (базовая, K=5) | 0.9750 | 0.0000 | 0.0000 | 0.0000 | 0.7236 |
| KNN (после GridSearchCV) | 0.9750 | 0.5000 | 0.3333 | 0.4000 | 0.6624 |
| KNN (после RandomizedSearchCV) | 0.9708 | 0.4000 | 0.3333 | 0.3636 | 0.6603 |

---

### Сравнение исходной и оптимальной моделей

1. Базовая модель с `K=5` показывает высокую accuracy, но полностью игнорирует миноритарный класс (`F1 = 0`).
2. После подбора гиперпараметров удалось повысить качество распознавания класса `1`.
3. Лучшая модель по тестовому `F1-score` получена через `GridSearchCV` (`F1 = 0.4000`).
4. Небольшое снижение `accuracy` у оптимизированных моделей связано с сильным дисбалансом классов и является ожидаемым.

---

### Вывод
В работе выполнены все этапы задания:
- выбран и подготовлен датасет для задачи классификации;
- выполнено разделение на обучающую и тестовую выборки методом `train_test_split`;
- обучена базовая модель KNN;
- проведен подбор гиперпараметров через `GridSearchCV` и `RandomizedSearchCV`;
- использованы две стратегии кросс-валидации: `StratifiedKFold` и `RepeatedStratifiedKFold`;
- выполнено сравнение качества исходной и оптимальной моделей.

Подбор гиперпараметров улучшил качество классификации редкого класса (по `F1-score`), что в данной задаче важнее простой точности `accuracy`.