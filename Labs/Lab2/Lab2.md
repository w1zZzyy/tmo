# Лабораторная работа №2
## Обработка пропусков в данных, кодирование категориальных признаков, масштабирование данных

### Титульный лист

**Дисциплина:** Машинное обучение  
**Тема:** Предварительная обработка данных  
**Лабораторная работа:** №2  
**Выполнил(а):** _ФИО студента_  
**Группа:** _Номер группы_  
**Проверил(а):** _ФИО преподавателя_  
**Город:** _Ваш город_  
**Год:** 2026

---

### Описание задания

**Цель лабораторной работы:** изучение способов предварительной обработки данных для дальнейшего формирования моделей.

**Задачи:**
1. Выполнить обработку пропусков в данных.
2. Выполнить кодирование категориальных признаков.
3. Выполнить масштабирование числовых признаков.

**Использованный датасет:** `Amazon Sales Analysis.csv` (50 000 строк, 14 признаков).  
В исходном датасете пропуски отсутствуют, поэтому для демонстрации методов в рабочей копии данных были искусственно внесены пропуски.

---

### Текст программы

Полная версия программы находится в ноутбуке `Lab2.ipynb`. Ниже приведены ключевые фрагменты.

#### 1) Загрузка данных

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

df = pd.read_csv("Amazon Sales Analysis.csv")
print(df.shape)
```

#### 2) Искусственное внесение пропусков

```python
df_work = df.copy()
num_cols_for_missing = ["price", "rating", "review_count"]
cat_cols_for_missing = ["product_category", "customer_region", "payment_method"]

rng = np.random.default_rng(RANDOM_STATE)

for col in num_cols_for_missing:
    idx = rng.choice(df_work.index, size=int(len(df_work) * 0.05), replace=False)
    df_work.loc[idx, col] = np.nan

for col in cat_cols_for_missing:
    idx = rng.choice(df_work.index, size=int(len(df_work) * 0.03), replace=False)
    df_work.loc[idx, col] = np.nan
```

#### 3) Обработка пропусков

```python
for col in num_cols_for_missing:
    df_work[col] = df_work[col].fillna(df_work[col].median())

for col in cat_cols_for_missing:
    df_work[col] = df_work[col].fillna("Unknown")

print(df_work.isna().sum().sum())  # 0
```

#### 4) Кодирование категориальных признаков

```python
categorical_cols_all = df_work.select_dtypes(include="object").columns.tolist()
encoded_df = pd.get_dummies(df_work, columns=categorical_cols_all, drop_first=False)

print("До кодирования:", df_work.shape)
print("После кодирования:", encoded_df.shape)
```

#### 5) Масштабирование данных

```python
cols_to_scale = [
    "price", "discount_percent", "quantity_sold", "rating",
    "review_count", "discounted_price", "total_revenue", "profit"
]

standard_scaled = encoded_df.copy()
minmax_scaled = encoded_df.copy()

for col in cols_to_scale:
    mean = encoded_df[col].mean()
    std = encoded_df[col].std(ddof=0)
    min_val = encoded_df[col].min()
    max_val = encoded_df[col].max()

    standard_scaled[col] = (encoded_df[col] - mean) / std if std != 0 else 0.0
    minmax_scaled[col] = (encoded_df[col] - min_val) / (max_val - min_val) if max_val != min_val else 0.0
```

---

### Экранные формы с примерами выполнения программы

В ноутбуке `Lab2.ipynb` представлены результаты выполнения ячеек, в том числе:
- размер и структура исходного датасета;
- количество пропусков до и после обработки;
- изменение размерности после one-hot кодирования;
- сводная таблица сравнения масштабирования;
- гистограммы признака `price` до и после масштабирования.

При оформлении отчета в PDF/Word рекомендуется вставить скриншоты соответствующих ячеек ноутбука в этом же порядке.

---

### Вывод

В ходе лабораторной работы выполнены все требуемые этапы предварительной обработки данных:
1. Обработаны пропуски (числовые признаки — медианой, категориальные — значением `Unknown`).
2. Выполнено кодирование категориальных признаков методом one-hot encoding.
3. Выполнено масштабирование числовых признаков методами standard scaling и min-max scaling.

Полученные данные готовы к последующему этапу построения и обучения моделей машинного обучения.
