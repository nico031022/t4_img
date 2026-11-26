import numpy as np
import cv2

from src.comun import cargar_hdr
from src.comun import luminancia


# imagenes de la P2 (el enunciado pide al menos 2 en color)
# cathedral: vitrales con colores intensos y una lampara saturada
# belgium: puertas y ventanas con mucha diferencia de iluminacion entre adentro y afuera
LISTA_IMAGENES_P2 = [
    ("cathedral", "images/profesor/cathedral.tif"),
    ("belgium", "images/profesor/belgium.tif"),
]

# zonas para los recortes ampliados: (fila_inicio, fila_fin, col_inicio, col_fin)
# "color" = colores intensos, "transicion" = cambio fuerte de iluminacion (ver test_p2_imagenes)
ZONAS_P2 = {
    "cathedral": {
        "color": (640, 800, 240, 400),         # figuras del vitral de abajo a la izquierda
        "transicion": (96, 256, 320, 480),     # mitad de abajo de la lampara y su marco oscuro
    },
    "belgium": {
        "color": (176, 336, 608, 768),         # letrero con franja roja y verde
        "transicion": (192, 352, 320, 480),    # borde entre la pared y la puerta con el exterior
    },
}

# gamma para mostrar una imagen lineal (a_pantalla de la capsula)
GAMMA_PANTALLA = 2.2

# parametros de la capsula de HDR, fijos en toda la P2
# filtro homomorfico (homomorfico_hdr de la capsula)
HOMO_GAMMA_H = 1.5
HOMO_GAMMA_L = 0.25
HOMO_D0 = 40
HOMO_C = 1.0
HOMO_EPS = 1e-6
HOMO_P_BAJO = 0.5     # reescalar de la salida, igual que la capsula
HOMO_P_ALTO = 99

# metodo de Durand (durand de la capsula)
DURAND_SIGMA_S_RELATIVO = 0.02    # sigma_s = 2 % del lado mayor de la imagen
DURAND_SIGMA_R = 0.4              # en log10(Y)
DURAND_CONTRASTE = 30             # la capa base queda con un rango de 30 : 1
DURAND_EPS = 1e-12


def cargar_entrada_p2(ruta):

    E = cargar_hdr(ruta)

    Y = luminancia(E)

    # se divide todo por max(Y): cathedral llega a 5616 y belgium a 0.65,
    # asi las dos quedan con Y en (0, 1] y los eps de los metodos valen lo mismo en ambas
    max_Y = np.max(Y)

    E = E / max_Y
    Y = Y / max_Y

    return E, Y


def a_pantalla(x):

    # correccion gamma para mostrar una imagen lineal en [0, 1]
    pantalla = np.clip(x, 0, 1)**(1 / GAMMA_PANTALLA)

    return pantalla


def reescalar(
    g,
    p_bajo,
    p_alto,
):

    # lleva los percentiles p_bajo y p_alto a 0 y 1 y recorta (reescalar de la capsula)
    bajo = np.percentile(g, p_bajo)
    alto = np.percentile(g, p_alto)

    g_nueva = np.clip((g - bajo) / (alto - bajo), 0, 1)

    return g_nueva


def H_homomorfico(
    alto,
    ancho,
):

    # H(u, v) = (gamma_H - gamma_L) * (1 - exp(-c D^2 / D0^2)) + gamma_L (clase 20)
    v, u = np.mgrid[0:alto, 0:ancho]

    # distancia al centro del espectro centrado
    D2 = (u - ancho / 2)**2 + (v - alto / 2)**2

    H = (HOMO_GAMMA_H - HOMO_GAMMA_L) * (1 - np.exp(-HOMO_C * D2 / HOMO_D0**2)) + HOMO_GAMMA_L

    return H


def filtro_homomorfico(f):

    alto = f.shape[0]
    ancho = f.shape[1]

    # 1. log (eps para no tener log(0))
    z = np.log(f + HOMO_EPS)

    # 2. padding por reflejo hasta el doble de tamano (como la capsula)
    z_pad = np.pad(z, ((0, alto), (0, ancho)), mode="symmetric")

    # 3. DFT centrada, multiplicar por H y volver
    H = H_homomorfico(z_pad.shape[0], z_pad.shape[1])
    S = H * np.fft.fftshift(np.fft.fft2(z_pad))
    s = np.fft.ifft2(np.fft.ifftshift(S)).real[:alto, :ancho]

    # 4. exp para volver del dominio log
    g = np.exp(s)

    return g


def homomorfico_luminancia(Y):

    # el filtro deja la salida en otra escala (H(0, 0) = gamma_L),
    # asi que se reescala a [0, 1] con los mismos percentiles de la capsula
    g = filtro_homomorfico(Y)

    Y_nueva = reescalar(g, HOMO_P_BAJO, HOMO_P_ALTO)

    return Y_nueva


def durand_luminancia(Y):

    # 1. log10 de la luminancia (cv2.bilateralFilter necesita float32)
    log_Y = np.log10(Y + DURAND_EPS).astype(np.float32)

    # 2. capa base con el filtro bilateral y capa de detalle
    sigma_s = DURAND_SIGMA_S_RELATIVO * max(Y.shape)

    base = cv2.bilateralFilter(
        log_Y,
        d=-1,
        sigmaColor=DURAND_SIGMA_R,
        sigmaSpace=sigma_s,
    )

    base = base.astype(np.float64)
    detalle = log_Y.astype(np.float64) - base

    # 3. comprimir solo la base para que quede con un rango de DURAND_CONTRASTE : 1
    #    y conservar el detalle; el maximo de la base queda en 0 (Y' = 10^detalle ahi)
    k = np.log10(DURAND_CONTRASTE) / (np.max(base) - np.min(base))

    Y_nueva = 10**(k * (base - np.max(base)) + detalle)

    return Y_nueva, base, detalle, k
