# Categorical Feature Engineering: One-Hot Encoding in Machine Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Preprocessing-purple)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-OneHotEncoder-orange)
![Domain](https://img.shields.io/badge/Domain-Feature%20Engineering-green)
![Status](https://img.shields.io/badge/Project-Learning%20Project-lightgrey)

A practical implementation of **One-Hot Encoding (OHE)** using Pandas and Scikit-learn. This project explores how to convert categorical variables into numerical features, reduce redundant dummy variables, and manage high-cardinality categories using a real-world used-car dataset.

## Overview

Machine learning algorithms generally require numerical inputs. However, real-world datasets often contain categorical information such as vehicle brands, fuel types, and ownership categories.

One-Hot Encoding converts these categorical values into binary columns containing `0` and `1`. This allows machine learning algorithms to work with nominal categorical features without introducing an artificial numerical ranking between categories.

This repository demonstrates different approaches to One-Hot Encoding using a used-car dataset and highlights practical considerations such as the Dummy Variable Trap and high-cardinality categorical features.

## Dataset

The project uses `cars.csv`, which contains information about used cars.

The dataset includes 8,128 records and the following features:

| Feature | Type | Description |
|---|---|---|
| `brand` | Categorical | Manufacturer or brand of the car |
| `km_driven` | Numerical | Distance driven by the vehicle |
| `fuel` | Categorical | Fuel type, such as Petrol, Diesel, CNG, and LPG |
| `owner` | Categorical | Previous ownership category |
| `selling_price` | Numerical | Selling price of the car |

The notebook examines the categorical columns and their frequency distributions before applying encoding techniques.

## Concepts and Implementation

### 1. Understanding categorical variables

Categorical variables represent groups or labels rather than continuous numerical quantities.

For example:
- `fuel`: Petrol, Diesel, CNG, LPG
- `owner`: First Owner, Second Owner, Third Owner, and other categories
- `brand`: Maruti, Hyundai, Honda, Tata, and others

These categories do not necessarily have a meaningful numerical order. Assigning arbitrary integers can introduce an unintended relationship between them.

One-Hot Encoding provides an alternative by creating separate binary columns for individual categories.

### 2. One-Hot Encoding using Pandas

The notebook first demonstrates One-Hot Encoding with `pandas.get_dummies()`.

```python
import pandas as pd

encoded_df = pd.get_dummies(
    df,
    columns=['fuel', 'owner'],
    dtype=int
)
```

Each category becomes a separate column:
- `fuel_Diesel`
- `fuel_Petrol`
- `fuel_CNG`
- `fuel_LPG`
- `owner_First Owner`
- `owner_Second Owner`

A value of `1` indicates that a record belongs to a particular category, while `0` indicates otherwise.

This approach is useful for quick data exploration and understanding how categorical variables are transformed.

### 3. Handling the Dummy Variable Trap: (k-1) Encoding

When all categories of a feature are represented by separate dummy columns, the resulting columns can have a perfect linear dependency.

For a categorical variable with \(k\) categories:

\[
D_1 + D_2 + \cdots + D_k = 1
\]

This can create perfect multicollinearity in models that include an intercept, particularly certain linear models.

A common solution is **(k-1) encoding**, where one category is dropped.

With Pandas:

```python
pd.get_dummies(
    df,
    columns=['fuel', 'owner'],
    drop_first=True,
    dtype=int
)
```

The omitted category acts as the reference category. Its information can be inferred when all remaining dummy columns for that feature are zero.

### 4. One-Hot Encoding using Scikit-learn

The notebook also demonstrates the Scikit-learn implementation of One-Hot Encoding.

```python
import numpy as np
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(
    drop='first',
    sparse_output=False,
    dtype=np.int32
)

X_train_new = ohe.fit_transform(
    X_train[['fuel', 'owner']]
)

X_test_new = ohe.transform(
    X_test[['fuel', 'owner']]
)
```

Important parameters:

| Parameter | Purpose |
|---|---|
| `drop='first'` | Drops the first category to create a reduced dummy representation |
| `sparse_output=False` | Returns a dense array instead of a sparse matrix |
| `dtype=np.int32` | Stores encoded values as integers |

The notebook fits the encoder on the training data and applies the learned transformation to the test data. This helps maintain consistent category mapping between both datasets.

### 5. Combining encoded and numerical features

After encoding the categorical columns, the notebook demonstrates how to combine the resulting array with the remaining features.

```python
X_train_final = np.hstack((
    X_train[['brand', 'km_driven']].values,
    X_train_new
))
```

This illustrates how the encoded categorical features can be combined with other columns to form a transformed feature matrix.

### 6. Handling High-Cardinality Features with Top Categories

One-Hot Encoding can increase the number of columns significantly when a feature contains many unique categories.

For example, the `brand` column contains 32 distinct categories. Creating a separate column for every brand may produce unnecessary dimensions for less frequent brands.

The notebook demonstrates a frequency-based approach:

1. Calculate the frequency of each brand.
2. Set a frequency threshold of 100.
3. Identify brands with 100 or fewer occurrences.
4. Group these less frequent brands into a common category.
5. Apply One-Hot Encoding to the resulting categories.

Example:

```python
counts = df['brand'].value_counts()

threshold = 100

repl = counts[counts <= threshold].index

df['brand'] = df['brand'].replace(
    repl,
    'uncommon'
)

brand_encoded = pd.get_dummies(
    df['brand'],
    dtype=int
)
```

This approach reduces the number of generated columns while retaining the more frequent categories individually.

The threshold is a configurable choice and should be selected according to the dataset and problem requirements.

## Techniques Covered

| Technique | Library | Purpose |
|---|---|---|
| Standard One-Hot Encoding | Pandas | Convert categories into binary columns |
| (k-1) One-Hot Encoding | Pandas | Drop one category to reduce redundant dummy variables |
| One-Hot Encoding | Scikit-learn | Transform categorical features using an encoder |
| Train-Test Split | Scikit-learn | Separate training and testing data |
| Top-Category Handling | Pandas | Group infrequent categories to control feature expansion |

## Technologies Used

- **Python 3.9+** – Programming language
- **Pandas** – Data manipulation and categorical encoding
- **NumPy** – Numerical operations and array manipulation
- **Scikit-learn** – Train-test splitting and OneHotEncoder
- **Jupyter Notebook** – Interactive development environment

## Repository Structure

```text
One-Hot-Encoding-in-Machine-Learning/
│
├── One-Hot-Encoder.ipynb
├── cars.csv
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/mani787060/One-Hot-Encoding-in-Machine-Learning.git

cd One-Hot-Encoding-in-Machine-Learning
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `One-Hot-Encoder.ipynb` and execute the cells sequentially.

Make sure `cars.csv` is available in the same directory as the notebook.

## Key Learning Outcomes

Through this project, you can understand:

- Why categorical variables need to be encoded for many machine learning algorithms.
- How One-Hot Encoding works with Pandas and Scikit-learn.
- Why arbitrary numerical labels can be unsuitable for nominal categorical features.
- What the Dummy Variable Trap is and how (k-1) encoding addresses it.
- How to use `OneHotEncoder` with training and testing datasets.
- How to combine encoded features with other numerical or categorical columns.
- Why high-cardinality features can increase dimensionality.
- How frequency-based grouping can reduce unnecessary feature expansion.

## Important Practical Considerations

- Use One-Hot Encoding primarily for nominal categorical variables.
- Consider the number of unique categories before applying OHE.
- Use `drop='first'` when a reduced dummy representation is appropriate, particularly for linear models with an intercept.
- Fit the encoder on training data and use the same fitted encoder to transform test or future data.
- In production workflows, consider `handle_unknown='ignore'` to handle previously unseen categories.
- Avoid grouping rare categories without considering whether they carry useful information.

## Possible Improvements

Some useful extensions to explore:

- Build a reusable preprocessing pipeline using Scikit-learn's `ColumnTransformer`.
- Compare different frequency thresholds for rare-category grouping.
- Explore `min_frequency` and `max_categories` in Scikit-learn's `OneHotEncoder`.
- Compare model performance before and after different encoding strategies.
- Add proper handling of missing and previously unseen categories.

## Conclusion

One-Hot Encoding is an important feature-engineering technique for preparing categorical data for machine learning.

This project provides a practical comparison of Pandas and Scikit-learn implementations while exploring reduced dummy encoding and frequency-based category grouping.

The goal is to understand not only how to encode categorical variables, but also how to make encoding decisions that keep machine learning datasets meaningful and manageable.

---

**Author:** [Mani Ratan](https://github.com/mani787060)

**GitHub Repository:** [One-Hot-Encoding-in-Machine-Learning](https://github.com/mani787060/One-Hot-Encoding-in-Machine-Learning)
