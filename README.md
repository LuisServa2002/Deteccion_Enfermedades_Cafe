# Detección automática de enfermedades foliares del café mediante modelos de Deep Learning

- **Autor:** Luis Andre Trujillo Serva
- **Asesor:** Manuel Alejandro Quispe Torres

El trabajo compara dos modelos que clasifican hojas de café en cuatro categorías: **sana, roya, ojo de gallo y cercospora**.

| Modelo | Descripción |
|---|---|
| **CNN base** | ResNet50 preentrenada en ImageNet, con promedio global y una capa lineal. |
| **Híbrido CNN + Transformer** | La misma ResNet50; su mapa de 7 × 7 se convierte en 49 tokens que pasan por 2 capas de Transformer. |

Ambos se entrenaron con los mismos datos y la misma configuración, con 5 semillas, y se compararon con la prueba de McNemar y un bootstrap pareado.

## Resultados principales (conjunto de prueba, 364 imágenes)

| Modelo | F1-macro (media ± d.e., 5 semillas) | Exactitud |
|---|---|---|
| CNN base (ResNet50) | 0,960 ± 0,005 | 0,980 ± 0,003 |
| Híbrido CNN + Transformer | 0,942 ± 0,019 | 0,969 ± 0,010 |

La diferencia entre los modelos no es concluyente: el intervalo de confianza al 95 % de la diferencia es [−0,004; 0,042]. La clase más difícil fue la cercospora, que se confunde sobre todo con la roya.

---

## Estructura del proyecto

```
Deteccion_Enfermedades_Cafe/
├── README.md
├── notebooks/                      (versiones finales, con sus salidas)
│   ├── 00_descargar_bracol.ipynb   Descarga del dataset BRACOL
│   ├── 01_inventario.ipynb         Inventario de imágenes por dataset y clase
│   ├── 02_duplicados.ipynb         Imágenes dañadas, duplicados exactos (MD5) y grupos
│   ├── 03_preparacion.ipynb        Recorte de la hoja, 224 × 224 y división 70/15/15
│   ├── 03b_fondo_uniforme.ipynb    Reemplazo del fondo por un gris uniforme
│   ├── 04_sesgo_origen.ipynb       Medición del sesgo de origen (Saposoa vs. BRACOL)
│   ├── 05_entrenamiento.ipynb      Entrenamiento de ambos modelos (Google Colab, GPU)
│   ├── 06_evaluacion.ipynb         Métricas, McNemar, bootstrap y mapas de calor
│   ├── 07_pagina_web.ipynb         Abre el prototipo web en Google Colab
│   └── modelos.py                  Definición de la CNN base y del modelo híbrido
├── app/
│   ├── app.py                      Prototipo web con Gradio
│   ├── preprocesamiento.py         Mismo recorte y fondo gris de los notebooks 03 y 03b
│   ├── ejemplos/                   Fotos de ejemplo del conjunto de prueba
│   └── LEEME.md                    Cómo abrir la página
├── datos/
│   └── tablas/
│       ├── inventario.csv          Cada imagen con su dataset, clase, tamaño y formato
│       ├── grupos.csv              Grupos de duplicados e imágenes excluidas
│       └── division.csv            Conjunto asignado a cada imagen (entrenamiento, validación o prueba)
└── resultados/
    ├── tablas/                     Tablas de la tesis (cantidades, división, sesgo de origen)
    ├── figuras/                    Figuras de la tesis
    ├── entrenamiento_v2/           Historial por época de cada entrenamiento
    ├── predicciones_v2/            Probabilidades de validación y prueba por modelo y semilla
    └── evaluacion_v2/              Resultados oficiales en prueba (notebook 06)
```

### Qué no está en el repositorio

| Contenido | Motivo | Cómo obtenerlo |
|---|---|---|
| Imágenes originales (`datos/Saposoa/`, `datos/BRACOL/`) | Pesan mucho y ya están publicadas por sus autores | Descargarlas de sus fuentes (ver "Datos") |
| Imágenes procesadas (`datos/procesadas/`, `datos/procesadas_fondo/`) | Se regeneran a partir de las originales | Ejecutar los notebooks 03 y 03b |
| Pesos entrenados (`resultados/modelos_v2/*.pt`, ~94 y ~100 MB) | Superan o rozan el límite de 100 MB por archivo de GitHub | Descargarlos de las *Releases* del repositorio o entrenar con el notebook 05 |

Con `datos/tablas/division.csv` se reproduce la misma división de los datos, y con `resultados/predicciones_v2/` se puede rehacer toda la evaluación del notebook 06 sin GPU ni pesos entrenados.

## Flujo de trabajo

Los notebooks se ejecutan en orden. Cada uno lee lo que generó el anterior:

1. **01 a 03:** inventario, limpieza y preparación de las imágenes. La división se guarda en `division.csv` y es la misma para los dos modelos.
2. **03b y 04:** se pone el fondo gris y se mide si el dataset de origen sigue siendo reconocible.
3. **05:** entrenamiento de los dos modelos con las semillas 0 a 4. Necesita GPU; se usó Google Colab con una Tesla T4.
4. **06:** evaluación en el conjunto de prueba, que se usa una sola vez.
5. **07 y `app/`:** prototipo web que muestra la predicción y el mapa de calor de ambos modelos.

Las semillas están fijadas en el código para que los resultados se puedan repetir: 42 para la división de los datos y el bootstrap, y 0 a 4 para los entrenamientos.

## Datos

Las imágenes no se incluyen en el repositorio. Hay que descargarlas de sus fuentes originales y colocarlas en `datos/Saposoa/` (carpetas `Sanas`, `Roya` y `Ojo_Gallo`) y en `datos/BRACOL/leaf/` (carpeta `images` y archivo `dataset.csv`):

| Dataset | Clases usadas | Referencia |
|---|---|---|
| **Saposoa** (Perú) | sana, roya, ojo de gallo | Santa-María, J. C. y Rodríguez, C. (2026). *Revista Científica de Sistemas e Informática*, 6(1), e1349. https://doi.org/10.51252/rcsi.v6i1.1349 |
| **BRACOL** (Brasil) | sana, roya, cercospora | Esgario, J. G. M., Krohling, R. A. y Ventura, J. A. (2020). *Computers and Electronics in Agriculture*, 169, 105162. https://doi.org/10.1016/j.compag.2019.105162 |

## Requisitos

- Python 3.10 o superior
- PyTorch y torchvision
- NumPy, pandas, SciPy, scikit-learn, Pillow y Matplotlib
- Gradio, para el prototipo web

```bash
pip install torch torchvision numpy pandas scipy scikit-learn pillow matplotlib gradio
```

## Prototipo web

Primero hay que descargar los pesos `cnn_base_s3.pt` y `hibrido_s3.pt` y guardarlos en `resultados/modelos_v2/`. Después:

```bash
cd app
python app.py              # abre http://127.0.0.1:7860
python app.py --compartir  # crea un enlace público temporal (útil en Colab)
```

El prototipo es demostrativo: funciona con fotos de una hoja sobre fondo claro, como las de los datasets, y no fue validado con fotos de campo.
