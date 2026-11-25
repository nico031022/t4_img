from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
import cv2

from src.comun import calcular_rmse
from src.pregunta1 import RUTA_IMAGEN_P1
from src.pregunta1 import N_ESCALAS
from src.pregunta1 import cargar_entrada_p1
from src.pregunta1 import piramide_laplaciana
from src.pregunta1 import reconstruir_piramide
from src.pregunta1 import starlet
from src.pregunta1 import reconstruir_starlet
from src.pregunta1 import filtro_a_trous
from src.pregunta1 import suavizar
from src.pregunta1 import expandir


CARPETA_SALIDA = Path("results/pregunta1/reconstruccion")

# recorte de tamano impar para revisar que expandir funciona con cualquier tamano
ALTO_IMPAR = 767
ANCHO_IMPAR = 511


def tabla_capas(
    lista_detalles,
    residuo_piramide,
    lista_capas,
    residuo_starlet,
    n_pixeles,
):

    lineas = []
    lineas.append("Capa        piramide (tamano, coeficientes)     starlet (tamano, coeficientes)")

    total_piramide = 0
    total_starlet = 0

    for j in range(len(lista_detalles)):

        d = lista_detalles[j]
        w = lista_capas[j]

        total_piramide = total_piramide + d.size
        total_starlet = total_starlet + w.size

        texto_d = f"{d.shape[0]:4d} x {d.shape[1]:4d}  {d.size:7d}"
        texto_w = f"{w.shape[0]:4d} x {w.shape[1]:4d}  {w.size:7d}"
        lineas.append(f"  j = {j + 1}     {texto_d}                  {texto_w}")

    total_piramide = total_piramide + residuo_piramide.size
    total_starlet = total_starlet + residuo_starlet.size

    texto_d = f"{residuo_piramide.shape[0]:4d} x {residuo_piramide.shape[1]:4d}  {residuo_piramide.size:7d}"
    texto_w = f"{residuo_starlet.shape[0]:4d} x {residuo_starlet.shape[1]:4d}  {residuo_starlet.size:7d}"
    lineas.append(f"  residuo   {texto_d}                  {texto_w}")

    lineas.append(f"  total     {total_piramide:18d}                  {total_starlet:18d}")
    lineas.append(f"  total / pixeles de la imagen   {total_piramide / n_pixeles:.4f}                     {total_starlet / n_pixeles:.4f}")

    return lineas


def graficar_reconstruccion(
    L,
    L_piramide,
    L_starlet,
    carpeta_salida,
):

    error_piramide = L - L_piramide
    error_starlet = L - L_starlet

    # misma escala para los dos mapas de error
    lim_error = max(np.max(np.abs(error_piramide)), np.max(np.abs(error_starlet)))

    figura, axes = plt.subplots(
        1,
        5,
        figsize=(22, 6.5),
    )

    axes[0].imshow(L, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Entrada L")

    axes[1].imshow(L_piramide, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Reconstruccion piramide")

    im = axes[2].imshow(error_piramide, cmap="coolwarm", vmin=-lim_error, vmax=lim_error)
    axes[2].set_title(f"L - piramide\nRMSE = {calcular_rmse(L, L_piramide):.2e}")
    figura.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(L_starlet, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Reconstruccion starlet")

    im = axes[4].imshow(error_starlet, cmap="coolwarm", vmin=-lim_error, vmax=lim_error)
    axes[4].set_title(f"L - starlet\nRMSE = {calcular_rmse(L, L_starlet):.2e}")
    figura.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

    for axis in axes:
        axis.axis("off")

    figura.suptitle(f"Reconstruccion sin modificar coeficientes ({N_ESCALAS} escalas de detalle + residuo, filtro B3)")

    figura.tight_layout()

    ruta_salida = carpeta_salida / "reconstruccion.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def verificar_filtros(L):

    # revisa las dos cosas en que se apoya la implementacion:
    # 1. convolucion_1d / suavizar dan lo mismo que la convolucion separable de opencv
    #    con el mismo borde (BORDER_REFLECT_101 = reflejo sin repetir el borde)
    # 2. expandir deja una imagen constante igual (por eso el factor 4)
    lineas = []
    lineas.append("Verificacion de los filtros")

    for j in range(1, N_ESCALAS + 1):

        paso = 2**(j - 1)
        h = filtro_a_trous(paso)

        propia = suavizar(L, h)
        referencia = cv2.sepFilter2D(L, cv2.CV_64F, h, h, borderType=cv2.BORDER_REFLECT_101)

        lineas.append(f"  suavizar con paso {paso:2d} vs cv2.sepFilter2D: diferencia maxima {np.max(np.abs(propia - referencia)):.2e}")

    valor = 0.3

    for alto, ancho in [(L.shape[0], L.shape[1]), (ALTO_IMPAR, ANCHO_IMPAR)]:

        # la imagen chica tiene la mitad de filas y columnas (redondeando hacia arriba)
        chica = valor * np.ones(((alto + 1) // 2, (ancho + 1) // 2))

        grande = expandir(chica, alto, ancho)

        lineas.append(f"  expandir constante {valor} a {alto} x {ancho}: diferencia maxima con {valor}: {np.max(np.abs(grande - valor)):.2e}")

    return lineas


def main():

    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True,
    )

    L = cargar_entrada_p1()

    print(f"Imagen: {RUTA_IMAGEN_P1}, tamano {L.shape}")

    # 1. descomposicion
    inicio = time.time()
    lista_detalles, residuo_piramide = piramide_laplaciana(L, N_ESCALAS)
    tiempo_piramide = time.time() - inicio

    inicio = time.time()
    lista_capas, residuo_starlet = starlet(L, N_ESCALAS)
    tiempo_starlet = time.time() - inicio

    # 2. reconstruccion sin tocar los coeficientes
    L_piramide = reconstruir_piramide(lista_detalles, residuo_piramide)
    L_starlet = reconstruir_starlet(lista_capas, residuo_starlet)

    rmse_piramide = calcular_rmse(L, L_piramide)
    rmse_starlet = calcular_rmse(L, L_starlet)

    # 3. lo mismo con un recorte de tamano impar
    L_impar = L[:ALTO_IMPAR, :ANCHO_IMPAR]

    detalles_impar, residuo_impar = piramide_laplaciana(L_impar, N_ESCALAS)
    rmse_impar = calcular_rmse(L_impar, reconstruir_piramide(detalles_impar, residuo_impar))

    tamanos_impar = [d.shape for d in detalles_impar]

    # 4. verificar la convolucion y expandir
    lineas_filtros = verificar_filtros(L)

    lineas = []
    lineas.append("Reconstruccion P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, {L.shape[0]} x {L.shape[1]}, L en [{np.min(L):.1f}, {np.max(L):.1f}]")
    lineas.append(f"  escalas de detalle: {N_ESCALAS} + residuo")
    lineas.append("  filtro: B3 = [1, 4, 6, 4, 1] / 16, bordes por reflejo")
    lineas.append("  piramide: REDUCE = B3 + 1 de cada 2, U = insertar ceros + 4 * B3")
    for j in range(1, N_ESCALAS + 1):
        h = filtro_a_trous(2**(j - 1))
        lineas.append(f"  starlet j = {j}: filtro de largo {len(h)} (16 * h = {np.round(16 * h).astype(int).tolist()})")
    lineas.append("")
    lineas.extend(tabla_capas(lista_detalles, residuo_piramide, lista_capas, residuo_starlet, L.size))
    lineas.append("")
    lineas.append("Error de reconstruccion                 piramide       starlet")
    lineas.append(f"  RMSE                                  {rmse_piramide:.3e}      {rmse_starlet:.3e}")
    lineas.append(f"  error absoluto maximo                 {np.max(np.abs(L - L_piramide)):.3e}      {np.max(np.abs(L - L_starlet)):.3e}")
    lineas.append(f"  tiempo de descomposicion              {tiempo_piramide:.3f} s       {tiempo_starlet:.3f} s")
    lineas.append(f"  epsilon de float64 (referencia)       {np.finfo(np.float64).eps:.3e}")
    lineas.append("")
    lineas.append(f"Recorte impar {ALTO_IMPAR} x {ANCHO_IMPAR} (piramide)")
    lineas.append(f"  tamanos de las capas: {tamanos_impar}, residuo {residuo_impar.shape}")
    lineas.append(f"  RMSE: {rmse_impar:.3e}")
    lineas.append("")
    lineas.extend(lineas_filtros)

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = CARPETA_SALIDA / "reconstruccion.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")

    graficar_reconstruccion(
        L,
        L_piramide,
        L_starlet,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
