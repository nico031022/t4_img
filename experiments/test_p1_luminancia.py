from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.comun import cargar_hdr
from src.comun import luminancia
from src.comun import compresion_log_global
from src.pregunta1 import RUTA_IMAGEN_P1
from src.pregunta1 import P_BAJO
from src.pregunta1 import P_ALTO
from src.pregunta1 import EPS_RELATIVO


CARPETA_SALIDA = Path("results/pregunta1/luminancia")


def texto_parametros():

    texto = f"log(Y + eps), percentiles {P_BAJO} y {P_ALTO}, eps = {EPS_RELATIVO:g} * max(Y)"

    return texto


def guardar_datos(
    Y,
    eps,
    L,
    L_minmax,
    carpeta_salida,
):

    log10_Y = np.log10(Y + eps)

    Y_positivos = Y[Y > 0]

    p_bajo_Y = np.percentile(Y, P_BAJO)
    p_alto_Y = np.percentile(Y, P_ALTO)

    lineas = []
    lineas.append("Luminancia de la P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, {Y.shape[0]} x {Y.shape[1]}")
    lineas.append("  Y = 0.177 R + 0.813 G + 0.011 B (fila Y de RGB -> XYZ, clase 4)")
    lineas.append("")
    lineas.append("Luminancia lineal")
    lineas.append(f"  min: {np.min(Y):.3e}   max: {np.max(Y):.3e}")
    lineas.append(f"  pixeles con Y = 0: {np.sum(Y == 0)}")
    lineas.append(f"  min de los Y > 0: {np.min(Y_positivos):.3e}")
    lineas.append(f"  percentil {P_BAJO}: {p_bajo_Y:.3e}   percentil {P_ALTO}: {p_alto_Y:.3e}")
    lineas.append(f"  rango dinamico max / min(Y > 0): {np.max(Y) / np.min(Y_positivos):,.0f} : 1")
    lineas.append(f"  rango dinamico p{P_ALTO} / p{P_BAJO}: {p_alto_Y / p_bajo_Y:,.0f} : 1  (log10 = {np.log10(p_alto_Y / p_bajo_Y):.2f})")
    lineas.append(f"  log10(Y + eps) entre {np.min(log10_Y):.2f} y {np.max(log10_Y):.2f}")
    lineas.append("")
    lineas.append("Compresion")
    lineas.append(f"  {texto_parametros()}")
    lineas.append(f"  eps = {eps:.3e}")
    lineas.append(f"  pixeles recortados en 0: {100 * np.mean(L == 0):.2f} %   en 1: {100 * np.mean(L == 1):.2f} %")
    lineas.append(f"  promedio de L: {np.mean(L):.3f}   mediana: {np.median(L):.3f}")
    lineas.append(f"  con min y max (comparacion): promedio {np.mean(L_minmax):.3f}   mediana: {np.median(L_minmax):.3f}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "luminancia.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_luminancia(
    Y,
    eps,
    L,
    L_minmax,
    carpeta_salida,
):

    log10_Y = np.log10(Y + eps)

    figura, axes = plt.subplots(
        2,
        3,
        figsize=(16, 12),
        gridspec_kw={"width_ratios": [1, 1, 1.3]},
    )

    axes[0, 0].imshow(Y, cmap="gray", vmin=0, vmax=np.max(Y))
    axes[0, 0].set_title("Y lineal, escala [0, max(Y)]")

    axes[0, 1].imshow(Y, cmap="gray", vmin=0, vmax=np.percentile(Y, 99))
    axes[0, 1].set_title("Y lineal, escala [0, p99]")

    axes[0, 2].hist(log10_Y.ravel(), bins=200, color="gray")
    axes[0, 2].axvline(np.percentile(log10_Y, P_BAJO), color="tab:red", label=f"p{P_BAJO} y p{P_ALTO}")
    axes[0, 2].axvline(np.percentile(log10_Y, P_ALTO), color="tab:red")
    axes[0, 2].axvline(np.min(log10_Y), color="tab:blue", linestyle="--", label="min y max")
    axes[0, 2].axvline(np.max(log10_Y), color="tab:blue", linestyle="--")
    axes[0, 2].set_xlabel("log10(Y + eps)")
    axes[0, 2].set_title("Histograma de log10(Y + eps)")
    axes[0, 2].legend()

    axes[1, 0].imshow(L_minmax, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("log normalizado con min y max")

    axes[1, 1].imshow(L, cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title(f"log normalizado con p{P_BAJO} y p{P_ALTO} (entrada P1)")

    axes[1, 2].hist(L_minmax.ravel(), bins=128, range=(0, 1), color="tab:blue", alpha=0.5, label="min y max")
    axes[1, 2].hist(L.ravel(), bins=128, range=(0, 1), color="tab:red", alpha=0.5, label="percentiles")
    axes[1, 2].set_xlabel("L")
    axes[1, 2].set_title("Histograma de L")
    axes[1, 2].legend()

    for axis in [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]:
        axis.axis("off")

    figura.suptitle(f"{RUTA_IMAGEN_P1}: {texto_parametros()}")

    figura.tight_layout()

    ruta_salida = carpeta_salida / "luminancia.png"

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

    imagen_rgb = cargar_hdr(RUTA_IMAGEN_P1)

    Y = luminancia(imagen_rgb)

    eps = EPS_RELATIVO * np.max(Y)

    # entrada de la P1 (lo mismo que cargar_entrada_p1)
    L = compresion_log_global(Y, P_BAJO, P_ALTO, eps)

    # para comparar: la misma compresion pero con min y max (como compresion_log de la capsula)
    L_minmax = compresion_log_global(Y, 0, 100, eps)

    guardar_datos(
        Y,
        eps,
        L,
        L_minmax,
        CARPETA_SALIDA,
    )

    graficar_luminancia(
        Y,
        eps,
        L,
        L_minmax,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
