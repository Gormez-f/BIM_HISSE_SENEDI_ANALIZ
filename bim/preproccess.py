import pandas as pd

df = pd.read_csv('data.csv')

df['Hacim'] = df['Hacim'].str.replace('.','')

for column in df.columns:
    if df[column].dtype == 'object':
        df[column] = pd.to_numeric(df[column].str.replace(',','.'), errors='coerce')

df.to_csv('data_converted.csv', index=False)

print(df.dtypes)