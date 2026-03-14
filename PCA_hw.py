import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = pd.read_csv('weather.csv')
features = ['Temperature', 'Apparent_Temperature', 'Humidity', 
            'Wind_Speed', 'Wind_Bearing', 'Visibility', 'Pressure']

x = data.loc[:, features].values

x_scaled = StandardScaler().fit_transform(x)

pca = PCA(n_components=2)
principalComponents = pca.fit_transform(x_scaled)

pca_df = pd.DataFrame(data=principalComponents, 
                      columns=['Principal Component 1', 'Principal Component 2'])

pca_df['Precip_Type'] = data['Precip_Type']

print(f"Explained Variance Ratio: {pca.explained_variance_ratio_}")
print(pca_df.head())
