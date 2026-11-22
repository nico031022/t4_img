import numpy as np

from src.comun import cargar_hdr
from src.comun import luminancia
from src.comun import compresion_log_global


# imagen de entrada de la P1 (ver test_p1_luminancia y notas.md)
RUTA_IMAGEN_P1 = "images/profesor/memorial.hdr"

P_BAJO = 0.1          # percentil que queda en 0 despues de la compresion log
P_ALTO = 99.9         # percentil que queda en 1
EPS_RELATIVO = 1e-6   # eps = EPS_RELATIVO * max(Y)

# el enunciado pide cinco niveles / escalas de detalle mas el residual
N_ESCALAS = 5

# filtro B3-spline de la clase 19 y del enunciado
# tiene varianza 1 (sigma = 1), igual al gaussiano que sugiere la clase 19 para la piramide
H_B3 = np.array([1, 4, 6, 4, 1]) / 16


def cargar_entrada_p1():

    imagen_rgb = cargar_hdr(RUTA_IMAGEN_P1)

    Y = luminancia(imagen_rgb)

    # eps relativo a la imagen, asi no depende de la escala de radiancia del archivo
    eps = EPS_RELATIVO * np.max(Y)

    L = compresion_log_global(Y, P_BAJO, P_ALTO, eps)

    return L


def convolucion_1d(
    imagen,
    h,
    eje,
):

    # convolucion con un filtro 1D a lo largo de un eje (0 = filas, 1 = columnas)
    # h es simetrico, asi que convolucion y correlacion dan lo mismo
    radio = len(h) // 2

    # 1. padding por reflejo en el eje que se filtra, sin repetir el pixel del borde
    #    (es el mode="mirror" de ndi.convolve1d que usa la capsula)
    if eje == 0:
        imagen_pad = np.pad(imagen, ((radio, radio), (0, 0)), mode="reflect")
    else:
        imagen_pad = np.pad(imagen, ((0, 0), (radio, radio)), mode="reflect")

    alto = imagen.shape[0]
    ancho = imagen.shape[1]

    resultado = np.zeros((alto, ancho))

    # 2. sumar cada coeficiente por la imagen desplazada
    for k in range(len(h)):

        # los huecos del filtro a trous valen 0 y no aportan, se saltan
        if h[k] == 0:
            continue

        if eje == 0:
            trozo = imagen_pad[k:k + alto, :]
        else:
            trozo = imagen_pad[:, k:k + ancho]

        resultado = resultado + h[k] * trozo

    return resultado


def suavizar(
    imagen,
    h,
):

    # filtro separable: primero a lo largo de las filas y despues de las columnas
    suavizada = convolucion_1d(imagen, h, 0)
    suavizada = convolucion_1d(suavizada, h, 1)

    return suavizada


def reducir(imagen):

    # REDUCE: suavizar con B3 y quedarse con 1 de cada 2 pixeles en cada eje
    suavizada = suavizar(imagen, H_B3)

    reducida = suavizada[::2, ::2]

    return reducida


def expandir(
    imagen,
    alto_salida,
    ancho_salida,
):

    # EXPAND (la U del enunciado): agrandar al doble insertando ceros
    # y despues interpolar con el mismo filtro B3 (Burt y Adelson)
    agrandada = np.zeros((alto_salida, ancho_salida))
    agrandada[::2, ::2] = imagen

    # despues de insertar ceros solo 1 de cada 4 pixeles tiene valor,
    # por eso se multiplica por 4 (2 por eje): una imagen constante sigue constante
    interpolada = 4 * suavizar(agrandada, H_B3)

    return interpolada


def piramide_laplaciana(
    imagen,
    n_niveles,
):

    lista_detalles = []

    c_actual = imagen

    for j in range(1, n_niveles + 1):

        # 1. nivel siguiente: suavizado y reducido a la mitad
        c_siguiente = reducir(c_actual)

        # 2. aproximacion del nivel actual a partir del siguiente
        alto = c_actual.shape[0]
        ancho = c_actual.shape[1]
        aproximacion = expandir(c_siguiente, alto, ancho)

        # 3. detalle d_j = c_{j-1} - U(c_j)
        detalle = c_actual - aproximacion

        lista_detalles.append(detalle)

        c_actual = c_siguiente

    # lo que queda despues del ultimo nivel es el residual grueso
    residuo = c_actual

    return lista_detalles, residuo


def reconstruir_piramide(
    lista_detalles,
    residuo,
):

    # se parte del residuo y se sube nivel por nivel: c_{j-1} = d_j + U(c_j)
    # con la misma U que en la descomposicion
    c_actual = residuo

    for j in range(len(lista_detalles) - 1, -1, -1):

        detalle = lista_detalles[j]

        alto = detalle.shape[0]
        ancho = detalle.shape[1]
        aproximacion = expandir(c_actual, alto, ancho)

        c_actual = detalle + aproximacion

    return c_actual


def filtro_a_trous(paso):

    # B3 con paso - 1 ceros entre coeficientes (filtro "agujereado" de la clase 19)
    # paso = 1 es B3 normal, paso = 2 es [1, 0, 4, 0, 6, 0, 4, 0, 1] / 16, etc.
    largo = 4 * paso + 1

    h = np.zeros(largo)
    h[::paso] = H_B3

    return h


def starlet(
    imagen,
    n_escalas,
):

    lista_capas = []

    c_actual = imagen

    for j in range(1, n_escalas + 1):

        # en la escala j el filtro tiene 2^(j-1) - 1 huecos entre coeficientes
        paso = 2**(j - 1)
        h = filtro_a_trous(paso)

        # 1. aproximacion mas suave, del mismo tamano que la imagen
        c_siguiente = suavizar(c_actual, h)

        # 2. capa w_j = c_{j-1} - c_j
        capa = c_actual - c_siguiente

        lista_capas.append(capa)

        c_actual = c_siguiente

    residuo = c_actual

    return lista_capas, residuo


def reconstruir_starlet(
    lista_capas,
    residuo,
):

    # la suma es telescopica: c_J + w_1 + ... + w_J = c_0
    imagen = residuo.copy()

    for capa in lista_capas:
        imagen = imagen + capa

    return imagen


def umbral_duro(
    lista_capas,
    alpha,
):

    # sirve para las capas de la piramide (d_j) y de la starlet (w_j)
    # el residuo no se toca
    lista_umbral = []
    lista_porcentajes = []
    lista_T = []

    for capa in lista_capas:

        # 1. umbral relativo de la capa: T_j = alpha * max|d_j|
        T = alpha * np.max(np.abs(capa))

        # 2. umbral duro: se conservan los coeficientes con |d| > T y el resto queda en 0
        #    (los que se conservan no cambian de valor, a diferencia del umbral suave)
        mascara = np.abs(capa) > T

        capa_umbral = capa * mascara

        porcentaje = 100 * np.mean(mascara)

        lista_umbral.append(capa_umbral)
        lista_porcentajes.append(porcentaje)
        lista_T.append(T)

    return lista_umbral, lista_porcentajes, lista_T


def aplicar_ganancias(
    lista_capas,
    ganancias,
):

    # multiplica la capa j por su ganancia g_j (sirve para d_j y para w_j)
    # g_j > 1 enfatiza las estructuras de esa escala, g_j = 1 la deja igual
    if len(ganancias) != len(lista_capas):
        raise ValueError(f"Se necesitan {len(lista_capas)} ganancias, llegaron {len(ganancias)}")

    lista_nueva = []

    for j in range(len(lista_capas)):

        capa_nueva = ganancias[j] * lista_capas[j]

        lista_nueva.append(capa_nueva)

    return lista_nueva
