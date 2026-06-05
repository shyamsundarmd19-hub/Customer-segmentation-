from sklearn.cluster import KMeans
import pandas as pd

df = pd.read_csv('customer_data.csv')
X = df[['AnnualIncome','SpendingScore']]
model = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = model.fit_predict(X)
print(df.head())
