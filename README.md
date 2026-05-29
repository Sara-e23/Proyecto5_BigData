# Proyecto de Segmentación de Clientes (Modelo RFM) 🛍️

## Descripción del Proyecto
Este proyecto implementa un modelo de Machine Learning no supervisado utilizando el algoritmo **K-Means**. El objetivo principal es agrupar a los clientes de un entorno retail basándose en su comportamiento de compra, analizando tres variables fundamentales:
* **Recencia (R):** Días desde la última compra.
* **Frecuencia (F):** Número total de compras.
* **Monto (M):** Gasto total histórico.

## Estructura del Repositorio
* `/data/`: Contiene el archivo `clientes_rfm.csv` con los registros simulados.
* `/models/`: Contiene el script de Python (`segmentacion_rfm.py`) con el preprocesamiento, entrenamiento y validación.
* `/results/`: Almacena las gráficas generadas por el modelo (PCA y Método del Codo).

## Instrucciones de Uso
1. Clona este repositorio en tu máquina local.
2. Asegúrate de tener instaladas las librerías necesarias (`pandas`, `numpy`, `matplotlib`, `scikit-learn`).
3. Ejecuta el script `segmentacion_rfm.py` ubicado en la carpeta `/models/`.
4. El script leerá automáticamente los datos de la carpeta `/data/` y guardará las gráficas resultantes en la carpeta `/results/`.

## Resultados y Conclusiones
El algoritmo identificó un valor óptimo de **K=4** clústeres. Los perfiles identificados permiten aplicar estrategias de marketing personalizado:
1. **VIP / Champions:** Compras recientes, frecuentes y de alto valor.
2. **Prometedores:** Compras recientes pero con frecuencia y monto moderados.
3. **En Riesgo:** Buena frecuencia histórica, pero sin compras recientes.
4. **Inactivos:** Baja frecuencia, bajo monto y mucho tiempo sin comprar.