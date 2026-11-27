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


# para el cambio de tono solo se usan pixeles con S > UMBRAL_S_TONO en las dos imagenes:
# en un pixel casi gris el tono casi no esta definido (clase 4: si delta = 0, H = 0 por convencion)
# y cambia mucho con muy poco ruido (ver test_p2_medidas)
UMBRAL_S_TONO = 0.1


def rgb_a_hsv(rgb):

    # formulas de la clase 4 (RGB a HSV), con R, G y B ya en [0, 1] (sin dividir por 255)
    R = rgb[:, :, 0]
    G = rgb[:, :, 1]
    B = rgb[:, :, 2]

    c_max = np.max(rgb, axis=2)
    c_min = np.min(rgb, axis=2)
    delta = c_max - c_min

    # 1. tono H en grados; si delta = 0 queda en 0
    H = np.zeros(c_max.shape)

    con_color = delta > 0

    # se divide por 1 donde delta = 0, para no dividir por cero (esos pixeles no se usan)
    delta_seguro = np.where(con_color, delta, 1)

    max_es_R = con_color & (c_max == R)
    max_es_G = con_color & (c_max == G) & (~max_es_R)
    max_es_B = con_color & (~max_es_R) & (~max_es_G)

    H[max_es_R] = 60 * (((G - B) / delta_seguro)[max_es_R] % 6)
    H[max_es_G] = 60 * (((B - R) / delta_seguro)[max_es_G] + 2)
    H[max_es_B] = 60 * (((R - G) / delta_seguro)[max_es_B] + 4)

    # 2. saturacion S = delta / c_max (0 si c_max = 0)
    c_max_seguro = np.where(c_max > 0, c_max, 1)
    S = np.where(c_max > 0, delta / c_max_seguro, 0)

    # 3. valor V = c_max
    V = c_max

    return H, S, V


def hsv_a_rgb(
    H,
    S,
    V,
):

    # formulas de la clase 4 (HSV a RGB), con 0 <= H < 360 y S, V en [0, 1]
    C = V * S
    X = C * (1 - np.abs((H / 60) % 2 - 1))
    m = V - C

    # sector de 60 grados en que cae H (0 a 5)
    sector = np.floor(H / 60).astype(int) % 6

    R1 = np.zeros(H.shape)
    G1 = np.zeros(H.shape)
    B1 = np.zeros(H.shape)

    # (R', G', B') en cada sector, igual que la tabla de la clase
    tabla = [
        (C, X, 0 * C),
        (X, C, 0 * C),
        (0 * C, C, X),
        (0 * C, X, C),
        (X, 0 * C, C),
        (C, 0 * C, X),
    ]

    for k in range(6):

        en_sector = sector == k

        R1[en_sector] = tabla[k][0][en_sector]
        G1[en_sector] = tabla[k][1][en_sector]
        B1[en_sector] = tabla[k][2][en_sector]

    rgb = np.stack([R1 + m, G1 + m, B1 + m], axis=2)

    return rgb


def diferencia_tono(
    H1,
    H2,
):

    # el tono es un angulo: entre 350 y 10 grados hay 20 grados, no 340
    diferencia = np.abs(H1 - H2) % 360

    diferencia = np.minimum(diferencia, 360 - diferencia)

    return diferencia


def medidas_color(
    rgb_antes,
    rgb_despues,
):

    # medidas en RGB lineal: S y H solo dependen de las razones entre canales,
    # asi que se puede comparar el HDR original con la imagen procesada aunque tengan otra escala
    H_antes, S_antes, _ = rgb_a_hsv(rgb_antes)
    H_despues, S_despues, _ = rgb_a_hsv(rgb_despues)

    # el tono solo se compara donde las dos imagenes tienen color
    con_color = (S_antes > UMBRAL_S_TONO) & (S_despues > UMBRAL_S_TONO)

    cambio = diferencia_tono(H_antes, H_despues)

    medidas = {
        "S_antes": np.mean(S_antes),
        "S_despues": np.mean(S_despues),
        "cambio_tono": np.mean(cambio[con_color]),
        "pixeles_tono": 100 * np.mean(con_color),
    }

    return medidas


# eps de la razon C / (Y + eps), el mismo de recolorear en la capsula
# (Y ya esta normalizada a (0, 1] y no tiene ceros, el minimo es ~1e-6)
EPS_COLOR = 1e-12


def comprimir_luminancia(
    Y,
    metodo,
):

    # devuelve solo Y' para el metodo pedido, con los parametros fijos de la capsula
    if metodo == "homomorfico":
        Y_nueva = homomorfico_luminancia(Y)
    elif metodo == "durand":
        Y_nueva, _, _, _ = durand_luminancia(Y)
    else:
        raise ValueError(f"Metodo desconocido: {metodo}")

    return Y_nueva


def color_por_razon(
    E,
    Y,
    Y_nueva,
    beta,
):

    # C' = Y' * (C / (Y + eps))^beta para C = R, G, B (recolorear de la capsula, con s = beta)
    razon = E / (Y[:, :, None] + EPS_COLOR)

    rgb = Y_nueva[:, :, None] * razon**beta

    # lo que queda fuera de [0, 1] se recorta (igual que la capsula); se cuenta cuanto es
    fuera = (rgb < 0) | (rgb > 1)
    porcentaje_recortado = 100 * np.mean(np.any(fuera, axis=2))

    rgb = np.clip(rgb, 0, 1)

    return rgb, porcentaje_recortado


def aplicar_por_canal(
    E,
    metodo,
):

    # imagen de comparacion del enunciado: el mismo metodo, con los mismos parametros,
    # aplicado a R, G y B por separado como si cada uno fuera una luminancia.
    # cada canal pasa por la funcion completa de la capsula, incluida su normalizacion
    # (reescalar en el homomorfico, k y el maximo de la base en Durand)
    rgb = np.zeros(E.shape)

    for c in range(3):
        rgb[:, :, c] = comprimir_luminancia(E[:, :, c], metodo)

    fuera = (rgb < 0) | (rgb > 1)
    porcentaje_recortado = 100 * np.mean(np.any(fuera, axis=2))

    rgb = np.clip(rgb, 0, 1)

    return rgb, porcentaje_recortado


def ajustar_saturacion(
    rgb,
    factor,
):

    # segunda estrategia: S' = factor * S en HSV, sin tocar H ni V
    # rgb es la imagen ya reconstruida (lineal, en [0, 1])
    H, S, V = rgb_a_hsv(rgb)

    S_nueva = factor * S

    # S tiene que quedar en [0, 1]; lo que se pasa se recorta a 1 y se cuenta
    porcentaje_recortado = 100 * np.mean(S_nueva > 1)

    S_nueva = np.clip(S_nueva, 0, 1)

    # con S y V en [0, 1] las formulas de la clase dan R, G y B en [0, 1], no hay que recortar mas
    rgb_nuevo = hsv_a_rgb(H, S_nueva, V)

    return rgb_nuevo, porcentaje_recortado
