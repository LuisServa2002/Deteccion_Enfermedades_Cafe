# Página web de prueba

`app.py` abre una página donde se sube la foto de una hoja de café. Muestra la predicción de los dos modelos de la tesis
(CNN base e híbrido, semilla 3) con su mapa de calor. `preprocesamiento.py` hace el mismo recorte y fondo gris de los
notebooks 03 y 03b. Se comprobó con 30 fotos del entrenamiento: la imagen que produce difiere en promedio menos de 1 nivel
de color (de 255) de las guardadas en `datos/procesadas_fondo/`.

## En Google Colab (recomendado)
Usar `notebooks/07_pagina_web.ipynb` (allí están los pasos).

## En la PC
1. Instalar lo necesario (si ya funciona `torch` en la PC, basta con Gradio):
   `pip install gradio`
2. Descargar de Drive `resultados/modelos_v2/cnn_base_s3.pt` y `hibrido_s3.pt` y guardarlos en
   `tesis-cafe/resultados/modelos_v2/` (o en `tesis-cafe/app/modelos/`).
3. Desde la carpeta `tesis-cafe/app/`:
   `python app.py`
   y abrir http://127.0.0.1:7860 en el navegador.
