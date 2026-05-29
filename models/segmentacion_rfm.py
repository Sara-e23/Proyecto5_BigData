import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 1. CARGA DE DATOS (Asegúrate de tener el archivo clientes_rfm.csv en la misma carpeta)
df = pd.read_csv('../data/clientes_rfm.csv')

# 2. PREPROCESAMIENTO
# Usamos RobustScaler porque es mejor que StandardScaler cuando hay clientes VIP con gastos extremos
scaler = RobustScaler()
X_scaled = scaler.fit_transform(df[['recencia', 'frecuencia', 'monto']])

# 3. PRUEBAS Y VALIDACIÓN (Método del Codo y Silueta)
inercias = []
siluetas = []
rango_k = range(2, 8)

for k in rango_k:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    inercias.append(km.inertia_)
    siluetas.append(silhouette_score(X_scaled, km.labels_))

# 4. ENTRENAMIENTO DEL MODELO FINAL (Elegimos K=4 basado en la teoría RFM)
modelo_final = KMeans(n_clusters=4, n_init=10, random_state=42)
df['segmento'] = modelo_final.fit_predict(X_scaled)

# 5. PERFILADO DE CLÚSTERES (Medias por segmento)
perfiles = df.groupby('segmento')[['recencia', 'frecuencia', 'monto']].mean().round(2)
print("--- Perfiles de los Clústeres ---")
print(perfiles)

# 6. GRÁFICA 1: Reducción Dimensional (PCA) para visualizar los grupos en 2D
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 5))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df['segmento'], cmap='viridis', s=100)
plt.title('Visualización de Clústeres con PCA (2D)')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.colorbar(scatter, label='Segmento (0-3)')
plt.savefig('pca_clusters.png') # Guarda la imagen para tu documento
plt.show()

# 7. GRÁFICA 2: El Codo (Opcional para el reporte)
plt.figure(figsize=(6, 4))
plt.plot(rango_k, inercias, marker='o')
plt.title('Método del Codo')
plt.xlabel('Número de clústeres (K)')
plt.ylabel('Inercia')
plt.show()