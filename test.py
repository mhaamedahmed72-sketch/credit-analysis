


import pandas as pd
import numpy as np

df = pd.read_csv(
    r"C:\Users\My Pc\Desktop\credit analysis\loans.csv"
)

print(df.head(10))

df.info()

df["product_type"]

df[df.isnull().any  (axis=1)]
df[df.isnull().any  (axis=0)]

df.dropna(axis=0, how='any', inplace=True)

df.loc[:, df.isnull().any(axis=0)]



import pandas as pd
import numpy as np

df = pd.read_csv(
    r"C:\Users\My Pc\Desktop\credit analysis\loans.csv"
)

# Display first 10 rows
print(df.head(10))

# Dataset information
df.info()

# Missing values per column
print(df.isnull().sum())

# Display columns containing missing values
print(df.loc[:, df.isnull().any(axis=0)])

# Display rows containing missing values
print(df[df.isnull().any(axis=1)])