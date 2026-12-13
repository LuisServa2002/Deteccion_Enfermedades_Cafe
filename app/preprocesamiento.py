"""Preprocesamiento de una foto nueva, igual al que se usó con los datos de la tesis:
1. recorte cuadrado alrededor de la hoja y ajuste a 224 x 224 (notebook 03);
2. fondo gris uniforme (notebook 03b, versión 2).
Las funciones están copiadas de esos notebooks sin cambios; solo se agrega `preparar_foto`,
que recibe una imagen ya abierta (la que sube el usuario) en lugar de una ruta."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TAMANO = 224          # tamaño final de las imágenes (entrada de ResNet50)
MARGEN = 0.10         # margen alrededor de la hoja (10 % de su tamaño)


# ----------------------------------------------------------------------------------------------
# Notebook 03: recorte
# ----------------------------------------------------------------------------------------------
def mascara_hoja(rgb):
    """True en los píxeles que parecen hoja: tono entre amarillo y verde, y color más intenso que el fondo."""
    hsv = np.asarray(Image.fromarray(rgb).convert('HSV'), dtype=float)
    tono, sat = hsv[..., 0] * 360 / 255, hsv[..., 1]
    tono_hoja = (tono > 25) & (tono < 170)
    borde = np.zeros(sat.shape, bool)
    borde[:6] = borde[-6:] = True; borde[:, :6] = borde[:, -6:] = True
    fondo = sat[borde & tono_hoja]
    umbral = max(50, np.percentile(fondo, 95) + 10) if len(fondo) > 0.2 * borde.sum() else 50
    return tono_hoja & (sat > umbral)


def caja_hoja(mascara):
    """Rectángulo que contiene la hoja. Usa percentiles para ignorar puntos sueltos del fondo."""
    filas, cols = np.nonzero(mascara)
    if len(filas) < 0.02 * mascara.size:            # casi no se encontró hoja
        return None
    y0, y1 = np.percentile(filas, [0.5, 99.5])
    x0, x1 = np.percentile(cols, [0.5, 99.5])
    return x0, y0, x1, y1


def reducir_como_draft(img, minimo=800):
    """En el notebook 03 las fotos se abrían con im.draft('RGB', (800, 800)), que reduce el JPEG a la mitad,
    la cuarta o la octava parte mientras siga midiendo al menos 800 píxeles. Aquí se hace lo mismo con la
    imagen ya abierta, para que la foto llegue al recorte con un tamaño parecido."""
    factor = 1
    while factor < 8 and min(img.size) / (factor * 2) >= minimo:
        factor *= 2
    return img.reduce(factor) if factor > 1 else img


def recortar(img):
    rgb = np.asarray(reducir_como_draft(img.convert('RGB')))
    alto, ancho = rgb.shape[:2]
    pequena = np.asarray(Image.fromarray(rgb).resize((256, int(256 * alto / ancho))))
    caja = caja_hoja(mascara_hoja(pequena))
    escala = ancho / 256
    if caja is None:                                 # recorte de respaldo: cuadrado central
        lado = min(alto, ancho); cx, cy = ancho / 2, alto / 2; dudoso = True
    else:
        x0, y0, x1, y1 = [v * escala for v in caja]
        lado = max(x1 - x0, y1 - y0) * (1 + 2 * MARGEN)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        dudoso = (x1 - x0) * (y1 - y0) > 0.9 * alto * ancho   # la "hoja" ocupa casi toda la foto
    lado = int(round(lado)); izq = int(round(cx - lado / 2)); arr = int(round(cy - lado / 2))
    sup, inf = max(0, -arr), max(0, arr + lado - alto)
    izqp, der = max(0, -izq), max(0, izq + lado - ancho)
    ampliada = np.pad(rgb, ((sup, inf), (izqp, der), (0, 0)), mode='edge')
    cuadro = ampliada[arr + sup: arr + sup + lado, izq + izqp: izq + izqp + lado]
    final = Image.fromarray(cuadro).resize((TAMANO, TAMANO), Image.LANCZOS)
    return final, dudoso


# ----------------------------------------------------------------------------------------------
# Notebook 03b (versión 2): fondo gris uniforme
# ----------------------------------------------------------------------------------------------
GRIS = np.array([124, 116, 104], dtype=float)
RES = 112


def _dilatar(m, n=1):
    for _ in range(n):
        p = np.pad(m, 1)
        m = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return m


def _erosionar(m, n=1):
    return ~_dilatar(~m, n)


def _crecer(semilla, permitido):
    actual = semilla & permitido
    while True:
        nuevo = _dilatar(actual) & permitido
        if (nuevo == actual).all():
            return actual
        actual = nuevo


def _envolvente_convexa(m):
    ys, xs = np.nonzero(m)
    puntos = sorted(set(zip(xs.tolist(), ys.tolist())))
    if len(puntos) < 3:
        return m
    def giro(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    inf, sup = [], []
    for p in puntos:
        while len(inf) >= 2 and giro(inf[-2], inf[-1], p) <= 0: inf.pop()
        inf.append(p)
    for p in reversed(puntos):
        while len(sup) >= 2 and giro(sup[-2], sup[-1], p) <= 0: sup.pop()
        sup.append(p)
    lienzo = Image.new('L', (m.shape[1], m.shape[0]), 0)
    ImageDraw.Draw(lienzo).polygon(inf[:-1] + sup[:-1], fill=1)
    return np.asarray(lienzo, dtype=bool)


def mascara_hoja_completa(rgb):
    peq = np.asarray(Image.fromarray(rgb).resize((RES, RES), Image.BILINEAR)).astype(float)
    hsv = np.asarray(Image.fromarray(peq.astype(np.uint8)).convert('HSV'), dtype=float)
    tono, sat = hsv[..., 0] * 360 / 255, hsv[..., 1]
    borde = np.zeros(sat.shape, bool)
    borde[:3] = borde[-3:] = True; borde[:, :3] = borde[:, -3:] = True
    tono_hoja = (tono > 45) & (tono < 170)
    fondo_borde = sat[borde & tono_hoja]
    umbral = max(50, np.percentile(fondo_borde, 95) + 10) if len(fondo_borde) > 0.2 * borde.sum() else 50
    m = tono_hoja & (sat > umbral)
    m = _dilatar(_erosionar(m, 1), 1)
    c = RES // 2; centro = np.zeros_like(m); centro[c - 15:c + 15, c - 15:c + 15] = True
    m = _crecer(centro & m, m)
    if m.sum() < 0.03 * m.size:
        return m
    envolvente = _envolvente_convexa(m)
    color_fondo = np.median(peq[borde], axis=0)
    parecido_fondo = np.sqrt(((peq - color_fondo) ** 2).sum(-1)) < 45
    valor = hsv[..., 2]
    parecido_fondo |= (valor > 150) & (sat < 40) & ~tono_hoja
    hoja = m | (envolvente & ~parecido_fondo)
    hoja = ~_crecer(borde & ~hoja, ~hoja)
    return _dilatar(_erosionar(hoja, 1), 1)


def fondo_uniforme(img):
    rgb = np.asarray(img.convert('RGB'))
    m = mascara_hoja_completa(rgb)
    if m.mean() < 0.05:
        return img.copy(), False
    alfa = Image.fromarray((m * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    alfa = np.asarray(alfa.filter(ImageFilter.GaussianBlur(1.0)), dtype=float)[..., None] / 255
    alfa = np.clip((alfa - 0.5) * 2, 0, 1)
    salida = alfa * rgb + (1 - alfa) * GRIS
    return Image.fromarray(salida.round().astype(np.uint8)), True


# ----------------------------------------------------------------------------------------------
# Para la página web
# ----------------------------------------------------------------------------------------------
def preparar_foto(img):
    """Foto original -> imagen de 224 x 224 con fondo gris, más avisos si algo no salió bien."""
    avisos = []
    recorte, dudoso = recortar(img)
    if dudoso:
        avisos.append('No se encontró bien la hoja para recortarla.')
    final, hoja_encontrada = fondo_uniforme(recorte)
    if not hoja_encontrada:
        avisos.append('No se pudo separar la hoja del fondo.')
    return final, avisos
