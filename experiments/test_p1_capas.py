from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.pregunta1 import RUTA_IMAGEN_P1
from src.pregunta1 import N_ESCALAS
from src.pregunta1 import cargar_entrada_p1
from src.pregunta1 import piramide_laplaciana
from src.pregunta1 import starlet


CARPETA_SALIDA = Path("results/pregunta1/capas")

# escala simetrica [-lim, lim] con el percentil 99.5 de |coeficientes| (como la capsula)
# el mismo lim para la capa j de las dos representaciones
PERCENTIL_ESCALA = 99.5

# zona del zoom (roseton): multiplos de 16 para que calce con la grilla de todos los niveles
ZONA_ZOOM = {
    "nombre": "roseton",
    "fila_inicio": 64,
    "fila_fin": 224,
    "col_inicio": 96,
    "col_fin": 256,
}


def limites_por_escala(
    lista_detalles,
    lista_capas,
):

    lista_lim = []

    for j in range(len(lista_detalles)):

        # se juntan los coeficientes de las dos representaciones
        todos = np.concatenate([
            np.abs(lista_detalles[j]).ravel(),
            np.abs(lista_capas[j]).ravel(),
        ])

        lim = np.percentile(todos, PERCENTIL_ESCALA)

        lista_lim.append(lim)

    return lista_lim


def agrandar_para_mostrar(
    capa,
    factor,
):

    # repetir cada pixel factor veces en cada eje (vecino mas cercano), solo para mostrar
    agrandada = np.repeat(capa, factor, axis=0)
    agrandada = np.repeat(agrandada, factor, axis=1)

    return agrandada


def guardar_tabla(
    lista_detalles,
    residuo_piramide,
    lista_capas,
    residuo_starlet,
    lista_lim,
    carpeta_salida,
):

    lineas = []
    lineas.append("Capas de la P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, {N_ESCALAS} escalas de detalle + residuo")
    lineas.append(f"  escala de visualizacion de la capa j: [-lim_j, lim_j], lim_j = percentil {PERCENTIL_ESCALA} de |coef| de las dos representaciones juntas")
    lineas.append("")
    lineas.append("Capa   tamano piramide   lim_j      max|d_j|   std(d_j)  |  tamano starlet   max|w_j|   std(w_j)   std(d_j)/std(w_j)")

    for j in range(len(lista_detalles)):

        d = lista_detalles[j]
        w = lista_capas[j]

        texto_d = f"{d.shape[0]:4d} x {d.shape[1]:4d}     {lista_lim[j]:.4f}     {np.max(np.abs(d)):.4f}     {np.std(d):.4f}"
        texto_w = f"{w.shape[0]:4d} x {w.shape[1]:4d}     {np.max(np.abs(w)):.4f}     {np.std(w):.4f}"

        lineas.append(f"  {j + 1}    {texto_d}   |  {texto_w}     {np.std(d) / np.std(w):.2f}")

    lineas.append("")
    lineas.append(f"Residuo piramide: {residuo_piramide.shape[0]} x {residuo_piramide.shape[1]}, valores en [{np.min(residuo_piramide):.3f}, {np.max(residuo_piramide):.3f}], promedio {np.mean(residuo_piramide):.4f}")
    lineas.append(f"Residuo starlet:  {residuo_starlet.shape[0]} x {residuo_starlet.shape[1]}, valores en [{np.min(residuo_starlet):.3f}, {np.max(residuo_starlet):.3f}], promedio {np.mean(residuo_starlet):.4f}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "capas.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_capas(
    lista_detalles,
    residuo_piramide,
    lista_capas,
    residuo_starlet,
    lista_lim,
    carpeta_salida,
):

    n = len(lista_detalles)

    figura, axes = plt.subplots(
        2,
        n + 1,
        figsize=(4 * (n + 1), 12),
    )

    for j in range(n):

        d = lista_detalles[j]
        w = lista_capas[j]
        lim = lista_lim[j]

        # la capa de la piramide es mas chica, se dibuja con vecino mas cercano para ver sus pixeles
        axes[0, j].imshow(d, cmap="gray", vmin=-lim, vmax=lim, interpolation="nearest")
        axes[0, j].set_title(f"piramide d_{j + 1}\n{d.shape[0]} x {d.shape[1]}, escala +-{lim:.3f}")

        axes[1, j].imshow(w, cmap="gray", vmin=-lim, vmax=lim, interpolation="nearest")
        axes[1, j].set_title(f"starlet w_{j + 1}\n{w.shape[0]} x {w.shape[1]}, escala +-{lim:.3f}")

    axes[0, n].imshow(residuo_piramide, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0, n].set_title(f"piramide residuo c_{n}\n{residuo_piramide.shape[0]} x {residuo_piramide.shape[1]}, escala [0, 1]")

    axes[1, n].imshow(residuo_starlet, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1, n].set_title(f"starlet residuo c_{n}\n{residuo_starlet.shape[0]} x {residuo_starlet.shape[1]}, escala [0, 1]")

    for axis in axes.ravel():
        axis.axis("off")

    figura.suptitle(f"Capas de detalle y residuo, filtro B3, misma escala para la capa j de ambas (percentil {PERCENTIL_ESCALA} de |coef|)")

    # se deja espacio arriba para que el titulo general no tape los titulos de las capas
    figura.tight_layout(rect=(0, 0, 1, 0.97))

    ruta_salida = carpeta_salida / "capas.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_mosaico_piramide(
    lista_detalles,
    residuo_piramide,
    lista_lim,
    carpeta_salida,
):

    # mosaico con el tamano real de cada capa: d_1 a la izquierda y el resto apilado a la derecha
    alto_1 = lista_detalles[0].shape[0]
    ancho_1 = lista_detalles[0].shape[1]
    ancho_derecha = lista_detalles[1].shape[1]

    mosaico = np.ones((alto_1, ancho_1 + ancho_derecha))

    # cada capa se lleva a [0, 1] con su escala: 0.5 es coeficiente 0
    capa = np.clip(lista_detalles[0] / lista_lim[0], -1, 1)
    mosaico[0:alto_1, 0:ancho_1] = (capa + 1) / 2

    etiquetas = [(0, 0, f"d_1  {alto_1} x {ancho_1}")]

    fila = 0

    for j in range(1, len(lista_detalles) + 1):

        if j < len(lista_detalles):
            capa = np.clip(lista_detalles[j] / lista_lim[j], -1, 1)
            capa = (capa + 1) / 2
            nombre = f"d_{j + 1}"
        else:
            capa = residuo_piramide
            nombre = f"residuo c_{len(lista_detalles)}"

        alto = capa.shape[0]
        ancho = capa.shape[1]

        mosaico[fila:fila + alto, ancho_1:ancho_1 + ancho] = capa

        etiquetas.append((fila, ancho_1 + ancho, f"{nombre}  {alto} x {ancho}"))

        fila = fila + alto

    figura, axis = plt.subplots(
        1,
        1,
        figsize=(10, 10),
    )

    axis.imshow(mosaico, cmap="gray", vmin=0, vmax=1, interpolation="nearest")

    for fila_texto, col_texto, texto in etiquetas:

        # la etiqueta de d_2 no cabe a su derecha, va encima de la capa
        if col_texto >= mosaico.shape[1]:
            col_texto = ancho_1

        axis.text(
            col_texto + 3,
            fila_texto + 12,
            texto,
            color="black",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )

    axis.axis("off")

    axis.set_title("Piramide Laplaciana con el tamano real de cada capa (cada capa con su escala +-lim_j, gris = 0)")

    figura.tight_layout()

    ruta_salida = carpeta_salida / "piramide_mosaico.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_zoom(
    L,
    lista_detalles,
    residuo_piramide,
    lista_capas,
    residuo_starlet,
    lista_lim,
    carpeta_salida,
):

    f0 = ZONA_ZOOM["fila_inicio"]
    f1 = ZONA_ZOOM["fila_fin"]
    c0 = ZONA_ZOOM["col_inicio"]
    c1 = ZONA_ZOOM["col_fin"]

    n = len(lista_detalles)

    figura, axes = plt.subplots(
        2,
        n + 2,
        figsize=(3.2 * (n + 2), 8.2),
    )

    for fila in range(2):
        axes[fila, 0].imshow(L[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[fila, 0].set_title("entrada L")

    for j in range(n + 1):

        if j < n:
            capa_piramide = lista_detalles[j]
            capa_starlet = lista_capas[j]
            vmin = -lista_lim[j]
            vmax = lista_lim[j]
            nombre = f"{j + 1}"
        else:
            capa_piramide = residuo_piramide
            capa_starlet = residuo_starlet
            vmin = 0
            vmax = 1
            nombre = "residuo"

        # la capa de la piramide se agranda al tamano de la imagen repitiendo pixeles
        factor = L.shape[0] // capa_piramide.shape[0]
        capa_grande = agrandar_para_mostrar(capa_piramide, factor)

        axes[0, j + 1].imshow(capa_grande[f0:f1, c0:c1], cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        axes[0, j + 1].set_title(f"piramide {nombre}\n(1 pixel = {factor} x {factor})")

        axes[1, j + 1].imshow(capa_starlet[f0:f1, c0:c1], cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        axes[1, j + 1].set_title(f"starlet {nombre}\n(1 pixel = 1 x 1)")

    for axis in axes.ravel():
        axis.axis("off")

    figura.suptitle(f"Zoom {ZONA_ZOOM['nombre']}: filas [{f0}, {f1}), columnas [{c0}, {c1}), mismas escalas que capas.png")

    figura.tight_layout(rect=(0, 0, 1, 0.96))

    ruta_salida = carpeta_salida / "zoom_capas.png"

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

    L = cargar_entrada_p1()

    print(f"Imagen: {RUTA_IMAGEN_P1}, tamano {L.shape}")

    lista_detalles, residuo_piramide = piramide_laplaciana(L, N_ESCALAS)
    lista_capas, residuo_starlet = starlet(L, N_ESCALAS)

    lista_lim = limites_por_escala(lista_detalles, lista_capas)

    guardar_tabla(
        lista_detalles,
        residuo_piramide,
        lista_capas,
        residuo_starlet,
        lista_lim,
        CARPETA_SALIDA,
    )

    graficar_capas(
        lista_detalles,
        residuo_piramide,
        lista_capas,
        residuo_starlet,
        lista_lim,
        CARPETA_SALIDA,
    )

    graficar_mosaico_piramide(
        lista_detalles,
        residuo_piramide,
        lista_lim,
        CARPETA_SALIDA,
    )

    graficar_zoom(
        L,
        lista_detalles,
        residuo_piramide,
        lista_capas,
        residuo_starlet,
        lista_lim,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
