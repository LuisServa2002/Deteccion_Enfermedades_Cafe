"""Modelos de la tesis: CNN base (ResNet50) y modelo híbrido CNN + Transformer.

Este archivo lo usan los notebooks 05 (entrenamiento) y 06 (evaluación) y la página web.
"""
import torch
from torch import nn
import torchvision

CLASES = ['sana', 'roya', 'ojo_de_gallo', 'cercospora']
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESV_IMAGENET = [0.229, 0.224, 0.225]
GRIS_FONDO = (124, 116, 104)          # color del fondo uniforme (notebook 03b) = promedio de ImageNet


def _resnet50(preentrenado=True):
    pesos = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if preentrenado else None
    return torchvision.models.resnet50(weights=pesos)


class CNNBase(nn.Module):
    """Modelo base: ResNet50 preentrenada en ImageNet con una nueva capa final de 4 salidas."""

    def __init__(self, num_clases=4, preentrenado=True):
        super().__init__()
        red = _resnet50(preentrenado)
        self.extractor = nn.Sequential(*list(red.children())[:-2])     # hasta el mapa de 7 x 7 x 2048
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.clasificador = nn.Linear(2048, num_clases)

    def forward(self, x):
        mapa = self.extractor(x)                                       # (B, 2048, 7, 7)
        return self.clasificador(self.pool(mapa).flatten(1))           # (B, 4)

    def partes_nuevas(self):
        return [self.clasificador]


class BloqueTransformer(nn.Module):
    """Una capa del codificador Transformer (atención + red pequeña), con normalización previa.
    Guarda los pesos de atención de la última pasada (se usan para los mapas de atención del notebook 06)."""

    def __init__(self, dim=256, cabezas=4, dim_oculta=512, dropout=0.1):
        super().__init__()
        self.norma1 = nn.LayerNorm(dim)
        self.atencion = nn.MultiheadAttention(dim, cabezas, dropout=dropout, batch_first=True)
        self.norma2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim_oculta), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(dim_oculta, dim), nn.Dropout(dropout))
        self.ultima_atencion = None

    def forward(self, x):
        h = self.norma1(x)
        salida, pesos = self.atencion(h, h, h, need_weights=True, average_attn_weights=True)
        self.ultima_atencion = pesos.detach()                          # (B, 50, 50)
        x = x + salida
        return x + self.mlp(self.norma2(x))


class Hibrido(nn.Module):
    """Modelo híbrido (sección 3.3 de la tesis):
    1. ResNet50 sin su capa final -> mapa de 7 x 7 posiciones con 2048 características.
    2. Cada posición se reduce a 256 valores (convolución 1 x 1) -> 49 tokens.
    3. Se agrega un token de clasificación (CLS) y una codificación de posición aprendida.
    4. Codificador Transformer de 2 capas con 4 cabezas de atención.
    5. La salida del token CLS pasa a una capa con 4 salidas."""

    def __init__(self, num_clases=4, dim=256, capas=2, cabezas=4, preentrenado=True):
        super().__init__()
        red = _resnet50(preentrenado)
        self.extractor = nn.Sequential(*list(red.children())[:-2])
        self.proyeccion = nn.Conv2d(2048, dim, kernel_size=1)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.posicion = nn.Parameter(torch.zeros(1, 1 + 7 * 7, dim))
        nn.init.trunc_normal_(self.posicion, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.bloques = nn.ModuleList([BloqueTransformer(dim, cabezas) for _ in range(capas)])
        self.norma = nn.LayerNorm(dim)
        self.clasificador = nn.Linear(dim, num_clases)

    def forward(self, x):
        mapa = self.proyeccion(self.extractor(x))                      # (B, 256, 7, 7)
        tokens = mapa.flatten(2).transpose(1, 2)                       # (B, 49, 256)
        cls = self.cls.expand(tokens.shape[0], -1, -1)
        z = torch.cat([cls, tokens], dim=1) + self.posicion            # (B, 50, 256)
        for bloque in self.bloques:
            z = bloque(z)
        return self.clasificador(self.norma(z[:, 0]))                  # salida del token CLS

    def partes_nuevas(self):
        return [self.proyeccion, self.bloques, self.norma, self.clasificador]


def crear_modelo(nombre, num_clases=4, preentrenado=True):
    if nombre == 'cnn_base':
        return CNNBase(num_clases, preentrenado)
    if nombre == 'hibrido':
        return Hibrido(num_clases, preentrenado=preentrenado)
    raise ValueError(f'Modelo desconocido: {nombre}')


def grupos_parametros(modelo, lr_extractor, lr_nuevas, decaimiento):
    """El extractor ResNet50 (ya preentrenado) aprende más despacio que las capas nuevas."""
    nuevas = {id(p) for parte in modelo.partes_nuevas() for p in parte.parameters()}
    if isinstance(modelo, Hibrido):
        nuevas |= {id(modelo.cls), id(modelo.posicion)}
    extractor = [p for p in modelo.parameters() if id(p) not in nuevas]
    resto = [p for p in modelo.parameters() if id(p) in nuevas]
    return [dict(params=extractor, lr=lr_extractor, weight_decay=decaimiento),
            dict(params=resto, lr=lr_nuevas, weight_decay=decaimiento)]
