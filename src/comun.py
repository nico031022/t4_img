import numpy as np
import cv2


def cargar_hdr(ruta):

    # cv2 lee .hdr y .tif en float32 sin cambiar los valores (radiancia lineal)
    imagen = cv2.imread(
        str(ruta),
        cv2.IMREAD_UNCHANGED,
    )

    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")

    # algunos tif traen un cuarto canal (alfa), solo se usan los tres de color
    imagen = imagen[:, :, :3]

    # opencv entrega BGR, se pasa a RGB
    imagen = imagen[:, :, ::-1]

    imagen = imagen.astype(np.float64)

    return imagen


def luminancia(imagen_rgb):

    R = imagen_rgb[:, :, 0]
    G = imagen_rgb[:, :, 1]
    B = imagen_rgb[:, :, 2]

    # fila Y de la matriz RGB -> XYZ de la clase 4 (la misma que usa la capsula de HDR)
    Y = 0.177 * R + 0.813 * G + 0.011 * B

    return Y


def compresion_log_global(
    Y,
    p_bajo,
    p_alto,
    eps,
):

    # compresion logaritmica: algoritmo global de la clase 20 (compresion_log de la capsula)
    # eps evita log(0): algunos archivos tienen pixeles en 0 (por ejemplo belgium.hdr)
    log_Y = np.log(Y + eps)

    # se normaliza con percentiles y no con min y max,
    # asi unos pocos pixeles extremos no definen toda la escala
    log_bajo = np.percentile(log_Y, p_bajo)
    log_alto = np.percentile(log_Y, p_alto)

    L = (log_Y - log_bajo) / (log_alto - log_bajo)

    # dejar la imagen en [0, 1]
    L = np.clip(L, 0, 1)

    return L


def calcular_rmse(
    a,
    b,
):

    rmse = np.sqrt(np.mean((a - b)**2))

    return rmse
