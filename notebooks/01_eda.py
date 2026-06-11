# %% [markdown]
# # Heart Disease Risk Prediction - Phase 1: EDA
#
# Goal: Understand the dataset before doing anything else.
# Run each cell (marked with # %%) one at a time in VSCode/Jupyter.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# %% [markdown]
# ## 1. Load the data
# Download the UCI Heart Disease dataset (Cleveland, 303 rows) and place it
# at ../data/heart.csv
#
# Common column names if your CSV doesn't have headers:
# age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target

# %%
columns = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach',
           'exang','oldpeak','slope','ca','thal','target']

# df = pd.read_csv('../data/heart.csv', names=columns, na_values='?')
# If your CSV already has a header row, instead use:
df = pd.read_csv('data/heart.csv', na_values='?')
# Check the raw target distribution before any transformation
print(df['target'].unique())
print(df['target'].value_counts())
# If your CSV already has a header row, instead use:
# df = pd.read_csv('../data/heart.csv', na_values='?')

df.head()

# %% [markdown]
# ## 2. Basic shape and types

# %%
print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())

# %% [markdown]
# ## 3. Target variable
# Note: in the raw UCI dataset, target ranges 0-4 (severity).
# For binary classification, convert >0 to 1.

# %%
df['target'] = (df['target'] > 0).astype(int)
print(df['target'].value_counts())
print(df['target'].value_counts(normalize=True))

sns.countplot(x='target', data=df)
plt.title('Class Balance: Heart Disease (1) vs No Disease (0)')
plt.show()

# %% [markdown]
# ## 4. Summary statistics

# %%
df.describe()

# %% [markdown]
# ## 5. Distributions of numeric features

# %%
numeric_cols = ['age','trestbps','chol','thalach','oldpeak']

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    sns.histplot(df[col].dropna(), kde=True, ax=axes[i])
    axes[i].set_title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Numeric features vs target

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    sns.boxplot(x='target', y=col, data=df, ax=axes[i])
    axes[i].set_title(f'{col} by Heart Disease status')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Correlation heatmap

# %%
plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.show()
print("Patients with chol = 0:", (df['chol'] == 0).sum())
print("Patients with trestbps = 0:", (df['trestbps'] == 0).sum())

# %% [markdown]
# ## 8. Your observations
#
# After running the above, write down 3-4 things you notice:
# - Is the dataset balanced or imbalanced? How might that affect modeling?
# - Which features seem most correlated with target?
# - Any features with notable missing values? (likely 'ca' and 'thal')
# - Any surprising patterns in the boxplots?
#
# Write these as comments below or in your README - this becomes useful
# content for your project writeup later.

# %%
# YOUR NOTES HERE:
# 1. Dataset is well-balanced (~49% target=0, ~51% target=1) - 
#    accuracy is a reliable metric, no class imbalance handling needed.
#
# 2. No invalid zero values found in chol or trestbps - data looks clean
#    on this front, no missing-value imputation needed for these columns.
#
# 3. oldpeak is heavily right-skewed (large spike at 0) - may consider
#    a transformation (e.g. log) if it affects model performance later.
#
# 4. IMPORTANT: Boxplot patterns (age, thalach, oldpeak) by target group
#    are inconsistent with standard clinical expectations under the 
#    assumption that target=1 means "disease present". Patterns are more
#    consistent if target=1 actually means "no disease" (opposite of the
#    typical UCI convention). This appears to be a labeling inconsistency
#    in this particular dataset version (johnsmith88/heart-disease-dataset).
#    Decision: will treat target=1 as "no disease" and target=0 as "disease"
#    based on this evidence, and document this clearly in the README.
#
# 5. thalach and oldpeak appear to be the strongest discriminators between
#    groups based on boxplots - expect these to be important features
#    in modeling (to be confirmed via correlation heatmap and feature
#    importance later).
