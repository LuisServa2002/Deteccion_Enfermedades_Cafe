"""Página web de prueba (etapa 8): se sube la foto de una hoja de café y se muestra la predicción de los dos
modelos de la tesis (CNN base y modelo híbrido) con su mapa de calor.

Uso:
    python app.py               -> abre la página en http://127.0.0.1:7860 (en la misma computadora)
    python app.py --compartir   -> además crea un enlace público temporal (para Google Colab)

Necesita, en esta carpeta o en la carpeta del proyecto:
    - modelos.py                         (notebooks/modelos.py)
    - cnn_base_s3.pt y hibrido_s3.pt     (resultados/modelos_v2/, o una carpeta app/modelos/)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torchvision import transforms as T
import matplotlib
matplotlib.use('Agg')
from matplotlib import colormaps
import gradio as gr

AQUI = Path(__file__).resolve().parent
PROYECTO = AQUI.parent
sys.path.insert(0, str(AQUI))
from preprocesamiento import preparar_foto

SEMILLA = 3            # la semilla con el F1 de validación mediano en los dos modelos (notebook 06)
VERSION = 'v2'
NOMBRES_CLASE = {'sana': 'Sana', 'roya': 'Roya', 'ojo_de_gallo': 'Ojo de gallo', 'cercospora': 'Cercospora'}
NOMBRES_MODELO = {'cnn_base': 'CNN base (ResNet50)', 'hibrido': 'Híbrido (CNN + Transformer)'}


def buscar(nombre, primero=()):
    """Busca un archivo: primero en las rutas indicadas y luego en cualquier subcarpeta del proyecto."""
    for ruta in primero:
        if ruta.exists():
            return ruta
    for raiz in (AQUI, PROYECTO):
        encontrados = sorted(raiz.rglob(nombre), key=lambda p: len(p.parts))
        if encontrados:
            return encontrados[0]
    raise FileNotFoundError(f'No encuentro "{nombre}" en {AQUI} ni en {PROYECTO}. Revisa las instrucciones al inicio de app.py.')


# ---- Cargar los dos modelos (en CPU basta: es una imagen a la vez) ----
sys.path.insert(0, str(buscar('modelos.py', [AQUI / 'modelos.py', PROYECTO / 'notebooks' / 'modelos.py']).parent))
import modelos as M

EQUIPO = 'cuda' if torch.cuda.is_available() else 'cpu'
MODELOS = {}
for nombre in ['cnn_base', 'hibrido']:
    archivo = f'{nombre}_s{SEMILLA}.pt'
    ruta = buscar(archivo, [AQUI / 'modelos' / archivo, PROYECTO / 'resultados' / f'modelos_{VERSION}' / archivo])
    modelo = M.crear_modelo(nombre, preentrenado=False)
    modelo.load_state_dict(torch.load(ruta, map_location='cpu'))
    MODELOS[nombre] = modelo.to(EQUIPO).eval()
    print(f'Modelo cargado: {ruta}')

NORMALIZAR = T.Compose([T.ToTensor(), T.Normalize(M.MEDIA_IMAGENET, M.DESV_IMAGENET)])


# ---- Mapas de calor (los mismos del notebook 06) ----
def ampliar(mapa7):
    m = F.interpolate(mapa7[None, None], size=(224, 224), mode='bilinear', align_corners=False)[0, 0]
    m = m - m.min()
    return (m / (m.max() + 1e-8)).cpu().numpy()


def grad_cam(modelo, x):
    """Grad-CAM sobre la última capa de la ResNet50, para la clase predicha."""
    guardado = {}
    gancho = modelo.extractor.register_forward_hook(lambda mod, ent, sal: guardado.__setitem__('mapa', sal))
    logits = modelo(x)
    gancho.remove()
    clase = logits.argmax(1).item()
    grad = torch.autograd.grad(logits[0, clase], guardado['mapa'])[0]
    pesos = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((pesos * guardado['mapa']).sum(1))[0].detach()
    return ampliar(cam), torch.softmax(logits, 1)[0].detach().cpu().numpy()


@torch.no_grad()
def mapa_atencion(modelo, x):
    """Atención acumulada de las 2 capas del Transformer: cuánto mira el token CLS a cada una de las 49 zonas."""
    logits = modelo(x)
    identidad = torch.eye(50, device=x.device)
    acumulada = identidad
    for bloque in modelo.bloques:
        a = 0.5 * bloque.ultima_atencion[0].float() + 0.5 * identidad
        a = a / a.sum(-1, keepdim=True)
        acumulada = a @ acumulada
    return ampliar(acumulada[0, 1:].reshape(7, 7)), torch.softmax(logits, 1)[0].cpu().numpy()


def superponer(img, mapa, tam=336):
    color = colormaps['jet'](mapa)[..., :3] * 255
    mezcla = 0.55 * np.asarray(img, dtype=float) + 0.45 * color
    return Image.fromarray(mezcla.clip(0, 255).astype(np.uint8)).resize((tam, tam), Image.BILINEAR)


# ---- Lo que hace la página al presionar "Analizar" ----
def analizar(foto, ya_preparada):
    if foto is None:
        raise gr.Error('Primero sube una foto de una hoja.')
    foto = ImageOps.exif_transpose(foto)          # fotos de celular: respetar la orientación con que se tomaron
    if ya_preparada:
        img, avisos = foto.convert('RGB').resize((224, 224), Image.LANCZOS), []
    else:
        img, avisos = preparar_foto(foto)
    x = NORMALIZAR(img)[None].to(EQUIPO)
    cam, p_cnn = grad_cam(MODELOS['cnn_base'], x)
    ate, p_hib = mapa_atencion(MODELOS['hibrido'], x)

    etiquetas = lambda p: {NOMBRES_CLASE[c]: float(p[i]) for i, c in enumerate(M.CLASES)}
    pred = {n: (NOMBRES_CLASE[M.CLASES[p.argmax()]], p.max()) for n, p in [('cnn_base', p_cnn), ('hibrido', p_hib)]}
    lineas = [f'- **{NOMBRES_MODELO[n]}:** {c} ({100 * conf:.0f} %)' for n, (c, conf) in pred.items()]
    if pred['cnn_base'][0] == pred['hibrido'][0]:
        lineas.append('\nLos dos modelos coinciden.')
    else:
        lineas.append('\n⚠️ Los modelos no coinciden: el resultado es dudoso.')
    if min(conf for _, conf in pred.values()) < 0.6:
        lineas.append('⚠️ Confianza baja en al menos un modelo.')
    for aviso in avisos:
        lineas.append(f'⚠️ {aviso} Usa la foto de una sola hoja, centrada y sobre un fondo liso.')
    return (img.resize((336, 336), Image.LANCZOS), '\n'.join(lineas),
            etiquetas(p_cnn), superponer(img, cam), etiquetas(p_hib), superponer(img, ate))


DESCRIPCION = """# Detección de enfermedades foliares del café
Sube la foto de **una hoja de café**, de preferencia **horizontal, centrada y sobre un fondo liso y claro** (como en los datos de entrenamiento). La página la recorta, pone el fondo gris
—igual que con los datos de la tesis— y muestra la predicción de los dos modelos con su **mapa de calor**.

**Clases:** sana, roya, ojo de gallo y cercospora.

*Página de prueba de la tesis. Los modelos solo conocen estas 4 clases y fotos parecidas a las de Saposoa y BRACOL:
con otras plagas, otras plantas o fotos muy distintas igual responderán una de las 4 clases. El mapa de calor es
aproximado: muestra en qué zonas se fijó el modelo, no marca las lesiones con exactitud.*"""

with gr.Blocks(title='Enfermedades foliares del café') as pagina:
    gr.Markdown(DESCRIPCION)
    with gr.Row():
        with gr.Column():
            foto = gr.Image(type='pil', label='Foto de la hoja')
            ya_preparada = gr.Checkbox(label='La foto ya está recortada y con fondo gris (imágenes de procesadas_fondo/)', value=False)
            boton = gr.Button('Analizar', variant='primary')
        with gr.Column():
            preparada = gr.Image(label='Imagen que ven los modelos (224 × 224, fondo gris)', interactive=False)
            resumen = gr.Markdown()
    with gr.Row():
        with gr.Column():
            gr.Markdown(f'### {NOMBRES_MODELO["cnn_base"]}')
            prob_cnn = gr.Label(num_top_classes=4, label='Probabilidades')
            mapa_cnn = gr.Image(label='Mapa de calor (Grad-CAM)', interactive=False)
        with gr.Column():
            gr.Markdown(f'### {NOMBRES_MODELO["hibrido"]}')
            prob_hib = gr.Label(num_top_classes=4, label='Probabilidades')
            mapa_hib = gr.Image(label='Mapa de calor (atención del Transformer)', interactive=False)
    ejemplos = sorted(str(p) for p in (AQUI / 'ejemplos').glob('*.jpg')) if (AQUI / 'ejemplos').exists() else []
    if ejemplos:
        gr.Examples(examples=[[e, False] for e in ejemplos], inputs=[foto, ya_preparada],
                    label='Ejemplos (fotos originales del conjunto de prueba)')
    boton.click(analizar, inputs=[foto, ya_preparada],
                outputs=[preparada, resumen, prob_cnn, mapa_cnn, prob_hib, mapa_hib])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--compartir', action='store_true', help='crear un enlace público temporal (Colab)')
    args = parser.parse_args()
    pagina.launch(share=args.compartir)
