from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src.comun import cargar_hdr
from src.comun import luminancia
from src.comun import compresion_log_global
from src.pregunta2 import LISTA_IMAGENES_P2
from src.pregunta2 import ZONAS_P2
from src.pregunta2 import cargar_entrada_p2
from src.pregunta2 import a_pantalla


CARPETA_SALIDA = Path("results/pregunta2/imagenes")

# vista "exposicion lineal": Y en el percentil EXPOSICION_P queda en 1, despues gamma
# (es lo que se veria con una sola exposicion: colores reales pero zonas quemadas)
EXPOSICION_P = 99

# vista "log global": compresion log de la P1 con el color de la razon C / Y (beta = 1)
P_BAJO_LOG = 0.1
P_ALTO_LOG = 99.9
EPS_LOG = 1e-6


def vista_exposicion(
    E,
    Y,
):

    escala = np.percentile(Y, EXPOSICION_P)

    vista = a_pantalla(E / escala)

    return vista


def vista_log(
    E,
    Y,
):

    L = compresion_log_global(Y, P_BAJO_LOG, P_ALTO_LOG, EPS_LOG)

    # cada canal = L * (C / Y): se mantienen las razones entre canales del original
    vista = np.clip(E / (Y[:, :, None] + EPS_LOG) * L[:, :, None], 0, 1)

    return vista


def datos_imagen(
    nombre,
    ruta,
):

    E_original = cargar_hdr(ruta)
    Y_original = luminancia(E_original)

    E, Y = cargar_entrada_p2(ruta)

    lineas = []
    lineas.append(f"{nombre}: {ruta}, {E.shape[0]} x {E.shape[1]}")
    lineas.append(f"  valores originales: R [{np.min(E_original[:, :, 0]):.3g}, {np.max(E_original[:, :, 0]):.4g}]  G [{np.min(E_original[:, :, 1]):.3g}, {np.max(E_original[:, :, 1]):.4g}]  B [{np.min(E_original[:, :, 2]):.3g}, {np.max(E_original[:, :, 2]):.4g}]")
    lineas.append(f"  max(Y) original: {np.max(Y_original):.4g} (se divide todo por este valor)")

    for c in range(3):
        n_ceros = np.sum(E_original[:, :, c] == 0)
        lineas.append(f"  canal {'RGB'[c]}: pixeles en 0: {n_ceros}")

    # pixeles saturados en el archivo: los tres canales en su maximo
    saturados = np.ones(Y.shape, dtype=bool)
    for c in range(3):
        saturados = saturados & (E_original[:, :, c] >= 0.999 * np.max(E_original[:, :, c]))
    lineas.append(f"  pixeles con los tres canales en su maximo (saturados en el archivo): {np.sum(saturados)} ({100 * np.mean(saturados):.3f} %)")

    p_bajo = np.percentile(Y, 0.1)
    p_alto = np.percentile(Y, 99.9)
    lineas.append(f"  Y normalizada: min {np.min(Y):.3e}, percentil 0.1 {p_bajo:.3e}, mediana {np.median(Y):.3e}, percentil 99.9 {p_alto:.3e}")
    lineas.append(f"  rango dinamico p99.9 / p0.1: {p_alto / p_bajo:,.0f} : 1 (log10 = {np.log10(p_alto / p_bajo):.2f})")

    for zona, (f0, f1, c0, c1) in ZONAS_P2[nombre].items():
        Y_zona = Y[f0:f1, c0:c1]
        lineas.append(f"  zona {zona} (filas [{f0}, {f1}), col. [{c0}, {c1})): Y entre {np.min(Y_zona):.2e} y {np.max(Y_zona):.2e} (log10 del rango = {np.log10(np.max(Y_zona) / np.min(Y_zona)):.2f})")

    return E, Y, lineas


def graficar(
    lista_datos,
    carpeta_salida,
):

    n = len(lista_datos)

    figura, axes = plt.subplots(
        n,
        4,
        figsize=(20, 6 * n),
        gridspec_kw={"width_ratios": [1.3, 1.3, 1, 1]},
    )

    colores_zona = {"color": "cyan", "transicion": "yellow"}

    for k in range(n):

        nombre, E, Y = lista_datos[k]

        exposicion = vista_exposicion(E, Y)
        log = vista_log(E, Y)

        axes[k, 0].imshow(exposicion)
        axes[k, 0].set_title(f"{nombre}: exposicion lineal (Y / p{EXPOSICION_P}), gamma {2.2}")

        axes[k, 1].imshow(log)
        axes[k, 1].set_title(f"{nombre}: log global (p{P_BAJO_LOG}-p{P_ALTO_LOG}), color C / Y (beta = 1)")

        columna = 2

        for zona, (f0, f1, c0, c1) in ZONAS_P2[nombre].items():

            # marcar la zona en las dos vistas
            for axis in [axes[k, 0], axes[k, 1]]:
                rectangulo = patches.Rectangle((c0, f0), c1 - c0, f1 - f0, fill=False, edgecolor=colores_zona[zona], linewidth=2)
                axis.add_patch(rectangulo)

            axes[k, columna].imshow(log[f0:f1, c0:c1], interpolation="nearest")
            axes[k, columna].set_title(f"zona {zona} (log global)\nfilas [{f0}, {f1}), col. [{c0}, {c1})")

            columna = columna + 1

    for axis in axes.ravel():
        axis.axis("off")

    figura.suptitle("Imagenes de la P2 (cian: colores intensos, amarillo: transicion de iluminacion)")

    figura.tight_layout(rect=(0, 0, 1, 0.97))

    ruta_salida = carpeta_salida / "imagenes.png"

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
    lineas.append("Imagenes de la P2")
    lineas.append("  cada imagen se divide por su max(Y), con Y = 0.177 R + 0.813 G + 0.011 B")

    lista_datos = []

    for nombre, ruta in LISTA_IMAGENES_P2:

        E, Y, lineas_imagen = datos_imagen(nombre, ruta)

        lineas.append("")
        lineas.extend(lineas_imagen)

        lista_datos.append((nombre, E, Y))

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = CARPETA_SALIDA / "imagenes.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")

    graficar(
        lista_datos,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
