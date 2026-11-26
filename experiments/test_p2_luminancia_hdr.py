from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
import cv2

from src.comun import compresion_log_global
from src.pregunta2 import LISTA_IMAGENES_P2
from src.pregunta2 import ZONAS_P2
from src.pregunta2 import HOMO_GAMMA_H
from src.pregunta2 import HOMO_GAMMA_L
from src.pregunta2 import HOMO_D0
from src.pregunta2 import HOMO_C
from src.pregunta2 import HOMO_P_BAJO
from src.pregunta2 import HOMO_P_ALTO
from src.pregunta2 import DURAND_SIGMA_S_RELATIVO
from src.pregunta2 import DURAND_SIGMA_R
from src.pregunta2 import DURAND_CONTRASTE
from src.pregunta2 import cargar_entrada_p2
from src.pregunta2 import a_pantalla
from src.pregunta2 import homomorfico_luminancia
from src.pregunta2 import filtro_homomorfico
from src.pregunta2 import durand_luminancia


CARPETA_SALIDA = Path("results/pregunta2/luminancia_hdr")

TEXTO_HOMO = f"gamma_H = {HOMO_GAMMA_H}, gamma_L = {HOMO_GAMMA_L}, D0 = {HOMO_D0}, c = {HOMO_C}"
TEXTO_DURAND = f"sigma_s = {DURAND_SIGMA_S_RELATIVO * 100:g} % del lado mayor, sigma_r = {DURAND_SIGMA_R}, contraste = {DURAND_CONTRASTE}"


def homomorfico_capsula(Y):

    # version de la capsula (IMG11_HDR) casi copiada tal cual, solo para comparar
    # (la capsula usa scipy.fft, aca np.fft que da lo mismo)
    N, M = Y.shape
    z = np.log(Y + 1e-6)
    z_pad = np.pad(z, ((0, N), (0, M)), mode="symmetric")
    P, Q = z_pad.shape
    v, u = np.mgrid[0:P, 0:Q]
    D2 = (u - Q / 2)**2 + (v - P / 2)**2
    H = (1.5 - 0.25) * (1 - np.exp(-1.0 * D2 / 40**2)) + 0.25
    S = H * np.fft.fftshift(np.fft.fft2(z_pad))
    s = np.fft.ifft2(np.fft.ifftshift(S)).real[:N, :M]
    g = np.exp(s)
    lo, hi = np.percentile(g, [0.5, 99])
    return np.clip((g - lo) / (hi - lo), 0.0, 1.0)


def durand_capsula(Y):

    # version de la capsula (durand), sin el color
    logY = np.log10(Y + 1e-12).astype(np.float32)
    sigma_s = 0.02 * max(Y.shape)
    base = cv2.bilateralFilter(logY, d=-1, sigmaColor=0.4, sigmaSpace=sigma_s)
    detalle = logY - base
    k = np.log10(30) / (base.max() - base.min())
    return 10**(k * (base - base.max()) + detalle)


def decadas(
    x,
    p_bajo,
    p_alto,
):

    # cuantas decadas hay entre dos percentiles (se ignoran los valores <= 0)
    positivos = x[x > 0]

    bajo = np.percentile(positivos, p_bajo)
    alto = np.percentile(positivos, p_alto)

    return np.log10(alto / bajo)


def procesar_imagen(
    nombre,
    ruta,
):

    E, Y = cargar_entrada_p2(ruta)

    inicio = time.time()
    Y_homo = homomorfico_luminancia(Y)
    tiempo_homo = time.time() - inicio

    # salida del filtro antes de reescalar: reescalar resta el percentil 0.5,
    # entonces cerca del negro Y' queda casi en 0 y las decadas de Y' se inflan;
    # para medir cuanto comprime el filtro se usa g = exp(s)
    g_homo = filtro_homomorfico(Y)

    inicio = time.time()
    Y_durand, base, detalle, k = durand_luminancia(Y)
    tiempo_durand = time.time() - inicio

    # revisar que la implementacion de src/pregunta2.py da lo mismo que la capsula
    dif_homo = np.max(np.abs(Y_homo - homomorfico_capsula(Y)))
    dif_durand = np.max(np.abs(Y_durand - durand_capsula(Y)))

    lineas = []
    lineas.append(f"{nombre}: {Y.shape[0]} x {Y.shape[1]}")
    lineas.append(f"  diferencia maxima con la version de la capsula: homomorfico {dif_homo:.1e}, Durand {dif_durand:.1e}")
    lineas.append(f"  decadas entre los percentiles 1 y 99: Y {decadas(Y, 1, 99):.2f}   homomorfico g {decadas(g_homo, 1, 99):.2f} (Y' reescalada {decadas(Y_homo, 1, 99):.2f})   Durand {decadas(Y_durand, 1, 99):.2f}")
    lineas.append(f"  homomorfico ({tiempo_homo:.1f} s): salida reescalada con p{HOMO_P_BAJO} y p{HOMO_P_ALTO} -> en 0: {100 * np.mean(Y_homo == 0):.2f} %, en 1: {100 * np.mean(Y_homo == 1):.2f} %")
    lineas.append(f"  Durand ({tiempo_durand:.1f} s): k = {k:.3f}, rango de la base {np.max(base) - np.min(base):.2f} decadas -> {np.log10(DURAND_CONTRASTE):.2f}, std del detalle {np.std(detalle):.3f} (log10)")
    lineas.append(f"    Y' entre {np.min(Y_durand):.2e} y {np.max(Y_durand):.3f}, pixeles con Y' > 1 (se recortan al mostrar): {100 * np.mean(Y_durand > 1):.2f} %")

    for zona, (f0, f1, c0, c1) in ZONAS_P2[nombre].items():
        texto_Y = f"{np.log10(np.max(Y[f0:f1, c0:c1]) / np.min(Y[f0:f1, c0:c1])):.2f}"
        texto_h = f"g {decadas(g_homo[f0:f1, c0:c1], 1, 99):.2f} (Y' {decadas(Y_homo[f0:f1, c0:c1], 1, 99):.2f})"
        texto_d = f"{decadas(Y_durand[f0:f1, c0:c1], 1, 99):.2f}"
        texto_Y99 = f"{decadas(Y[f0:f1, c0:c1], 1, 99):.2f}"
        lineas.append(f"  zona {zona}: decadas p1-p99 Y {texto_Y99} (max/min {texto_Y})   homomorfico {texto_h}   Durand {texto_d}")

    resultado = {
        "nombre": nombre,
        "Y": Y,
        "Y_homo": Y_homo,
        "Y_durand": Y_durand,
        "base": base,
        "detalle": detalle,
    }

    return resultado, lineas


def graficar_completas(
    resultados,
    carpeta_salida,
):

    n = len(resultados)

    figura, axes = plt.subplots(
        n,
        5,
        figsize=(25, 5.6 * n),
    )

    for k in range(n):

        r = resultados[k]

        axes[k, 0].imshow(compresion_log_global(r["Y"], 0.1, 99.9, 1e-6), cmap="gray", vmin=0, vmax=1)
        axes[k, 0].set_title(f"{r['nombre']}: Y (log global, solo para ver)")

        axes[k, 1].imshow(a_pantalla(r["Y_homo"]), cmap="gray", vmin=0, vmax=1)
        axes[k, 1].set_title("Y' homomorfico (gamma 2.2)")

        axes[k, 2].imshow(a_pantalla(r["Y_durand"]), cmap="gray", vmin=0, vmax=1)
        axes[k, 2].set_title("Y' Durand (gamma 2.2)")

        axes[k, 3].imshow(r["base"], cmap="gray")
        axes[k, 3].set_title("Durand: capa base (log10 Y)")

        axes[k, 4].imshow(r["detalle"], cmap="gray", vmin=-0.5, vmax=0.5)
        axes[k, 4].set_title("Durand: capa de detalle (+-0.5)")

    for axis in axes.ravel():
        axis.axis("off")

    figura.suptitle(f"Luminancia comprimida. Homomorfico: {TEXTO_HOMO}. Durand: {TEXTO_DURAND}")

    figura.tight_layout(rect=(0, 0, 1, 0.97))

    ruta_salida = carpeta_salida / "luminancia_hdr.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_zonas(
    resultados,
    carpeta_salida,
):

    filas = []

    for r in resultados:
        for zona, coordenadas in ZONAS_P2[r["nombre"]].items():
            filas.append((r, zona, coordenadas))

    figura, axes = plt.subplots(
        len(filas),
        4,
        figsize=(14, 3.8 * len(filas)),
    )

    for k in range(len(filas)):

        r, zona, (f0, f1, c0, c1) = filas[k]

        Y_log = compresion_log_global(r["Y"], 0.1, 99.9, 1e-6)

        axes[k, 0].imshow(Y_log[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[k, 0].set_title(f"{r['nombre']} {zona}: Y (log global)", fontsize=10)

        axes[k, 1].imshow(a_pantalla(r["Y_homo"][f0:f1, c0:c1]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[k, 1].set_title("Y' homomorfico", fontsize=10)

        axes[k, 2].imshow(a_pantalla(r["Y_durand"][f0:f1, c0:c1]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[k, 2].set_title("Y' Durand", fontsize=10)

        axes[k, 3].imshow(r["detalle"][f0:f1, c0:c1], cmap="gray", vmin=-0.5, vmax=0.5, interpolation="nearest")
        axes[k, 3].set_title("Durand: detalle (+-0.5)", fontsize=10)

    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    figura.suptitle("Zonas de la P2 (filas y columnas en src/pregunta2.py, ZONAS_P2)")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "luminancia_hdr_zonas.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def main():

    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True,
    )

    lineas = []
    lineas.append("Luminancia comprimida con los metodos de la capsula (parametros fijos)")
    lineas.append(f"  homomorfico: {TEXTO_HOMO}, eps = 1e-6, salida reescalada con p{HOMO_P_BAJO} y p{HOMO_P_ALTO}")
    lineas.append(f"  Durand: {TEXTO_DURAND}, bilateral de OpenCV en log10(Y)")
    lineas.append("  decadas del homomorfico medidas en g = exp(s) (antes de reescalar): reescalar resta el percentil 0.5")
    lineas.append("  y deja los pixeles oscuros casi en 0, asi que en Y' reescalada las decadas no miden la compresion")

    resultados = []

    for nombre, ruta in LISTA_IMAGENES_P2:

        resultado, lineas_imagen = procesar_imagen(nombre, ruta)

        lineas.append("")
        lineas.extend(lineas_imagen)

        resultados.append(resultado)

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = CARPETA_SALIDA / "luminancia_hdr.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")

    graficar_completas(
        resultados,
        CARPETA_SALIDA,
    )

    graficar_zonas(
        resultados,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
