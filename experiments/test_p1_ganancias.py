from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.comun import calcular_rmse
from src.pregunta1 import RUTA_IMAGEN_P1
from src.pregunta1 import N_ESCALAS
from src.pregunta1 import cargar_entrada_p1
from src.pregunta1 import piramide_laplaciana
from src.pregunta1 import reconstruir_piramide
from src.pregunta1 import starlet
from src.pregunta1 import reconstruir_starlet
from src.pregunta1 import aplicar_ganancias


CARPETA_SALIDA = Path("results/pregunta1/ganancias")

# mismo criterio en las dos representaciones: subir solo las escalas que se quieren enfatizar
# y dejar el resto en 1 (el residuo no se toca)
CONFIGURACIONES = [
    ("finas", [2.0, 1.5, 1.0, 1.0, 1.0]),
    ("gruesas", [1.0, 1.0, 1.5, 2.0, 2.0]),
]

# zonas del zoom: (nombre, fila_inicio, fila_fin, col_inicio, col_fin), multiplos de 16
ZONAS_ZOOM = [
    ("roseton", 64, 224, 96, 256),
    ("vitrales", 400, 560, 256, 416),
]

# perfil horizontal que pasa por el centro del roseton
FILA_PERFIL = 140
COL_INICIO_PERFIL = 64
COL_FIN_PERFIL = 320

# tramos del perfil que se miden en ganancias.txt (columnas [inicio, fin))
TRAMOS_ANILLO = [(100, 131), (235, 261)]      # anillo oscuro a cada lado del roseton (halo)
TRAMO_CENTRO = (170, 195)                     # centro oscuro del roseton
TRAMOS_INTERIOR = [(140, 165), (195, 226)]    # interior claro del roseton


def texto_ganancias(ganancias):

    texto = "g = [" + ", ".join(f"{g:g}" for g in ganancias) + "]"

    return texto


def aplicar_y_reconstruir(
    lista_detalles,
    residuo_piramide,
    lista_capas,
    residuo_starlet,
):

    resultados = []

    for nombre, ganancias in CONFIGURACIONES:

        # 1. multiplicar cada capa por su ganancia
        detalles_nuevos = aplicar_ganancias(lista_detalles, ganancias)
        capas_nuevas = aplicar_ganancias(lista_capas, ganancias)

        # 2. reconstruir con el residuo sin modificar
        #    no se recorta a [0, 1] aca, solo al mostrar
        L_piramide = reconstruir_piramide(detalles_nuevos, residuo_piramide)
        L_starlet = reconstruir_starlet(capas_nuevas, residuo_starlet)

        resultado = {
            "nombre": nombre,
            "ganancias": ganancias,
            "L_piramide": L_piramide,
            "L_starlet": L_starlet,
        }

        resultados.append(resultado)

    return resultados


def medidas_perfil(
    L,
    resultados,
):

    # numeros del perfil de la fila FILA_PERFIL, para no leerlos a ojo del grafico
    fila = FILA_PERFIL

    lineas = []
    lineas.append("")
    lineas.append(f"Perfil de la fila {fila} (ganancias_perfil.png)")

    for c0, c1 in TRAMOS_ANILLO:

        tramo = L[fila, c0:c1]
        lineas.append(f"  anillo columnas [{c0}, {c1}): L promedio {np.mean(tramo):.3f}, min {np.min(tramo):.3f}")

        for r in resultados:
            tramo_p = r["L_piramide"][fila, c0:c1]
            tramo_s = r["L_starlet"][fila, c0:c1]
            lineas.append(f"    {r['nombre']:8s} piramide promedio {np.mean(tramo_p):.3f}, min {np.min(tramo_p):.3f}   starlet promedio {np.mean(tramo_s):.3f}, min {np.min(tramo_s):.3f}")

    c0, c1 = TRAMO_CENTRO
    columnas = np.arange(c0, c1)

    tramo = L[fila, c0:c1]
    lineas.append(f"  centro del roseton columnas [{c0}, {c1}): L min {np.min(tramo):.3f} en la columna {columnas[np.argmin(tramo)]}")

    for r in resultados:
        tramo_p = r["L_piramide"][fila, c0:c1]
        tramo_s = r["L_starlet"][fila, c0:c1]
        lineas.append(f"    {r['nombre']:8s} piramide min {np.min(tramo_p):.3f} (columna {columnas[np.argmin(tramo_p)]})   starlet min {np.min(tramo_s):.3f} (columna {columnas[np.argmin(tramo_s)]})")

    for c0, c1 in TRAMOS_INTERIOR:

        tramo = L[fila, c0:c1]
        lineas.append(f"  interior columnas [{c0}, {c1}): L max {np.max(tramo):.3f}")

        for r in resultados:
            lineas.append(f"    {r['nombre']:8s} piramide max {np.max(r['L_piramide'][fila, c0:c1]):.3f}   starlet max {np.max(r['L_starlet'][fila, c0:c1]):.3f}")

    return lineas


def guardar_tabla(
    L,
    resultados,
    carpeta_salida,
):

    lineas = []
    lineas.append("Ganancias por capa P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, {L.shape[0]} x {L.shape[1]}, {N_ESCALAS} escalas de detalle + residuo")
    lineas.append("  capa j multiplicada por g_j, residuo sin cambios, se reconstruye sin recortar")
    lineas.append(f"  entrada L: std {np.std(L):.4f}")

    for r in resultados:

        L_p = r["L_piramide"]
        L_s = r["L_starlet"]

        diferencia = L_p - L_s

        lineas.append("")
        lineas.append(f"Configuracion {r['nombre']}: {texto_ganancias(r['ganancias'])}")
        lineas.append("                               piramide            starlet")
        lineas.append(f"  min / max                    [{np.min(L_p):.3f}, {np.max(L_p):.3f}]      [{np.min(L_s):.3f}, {np.max(L_s):.3f}]")
        lineas.append(f"  % pixeles < 0                {100 * np.mean(L_p < 0):.2f} %             {100 * np.mean(L_s < 0):.2f} %")
        lineas.append(f"  % pixeles > 1                {100 * np.mean(L_p > 1):.2f} %             {100 * np.mean(L_s > 1):.2f} %")
        lineas.append(f"  std (contraste global)       {np.std(L_p):.4f}              {np.std(L_s):.4f}")
        lineas.append(f"  RMSE con L (cuanto cambia)   {calcular_rmse(L, L_p):.4f}              {calcular_rmse(L, L_s):.4f}")
        lineas.append(f"  piramide - starlet: promedio de |dif| {np.mean(np.abs(diferencia)):.4f}, max |dif| {np.max(np.abs(diferencia)):.4f}")

    lineas.extend(medidas_perfil(L, resultados))

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "ganancias.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def limite_diferencia(resultados):

    # misma escala para todas las diferencias piramide - starlet
    todas = []

    for r in resultados:
        todas.append(np.abs(r["L_piramide"] - r["L_starlet"]).ravel())

    lim = np.percentile(np.concatenate(todas), 99.5)

    return lim


def graficar_reconstrucciones(
    L,
    resultados,
    carpeta_salida,
):

    lim = limite_diferencia(resultados)

    n = len(resultados)

    figura, axes = plt.subplots(
        n,
        4,
        figsize=(15, 5.6 * n),
    )

    for k in range(n):

        r = resultados[k]

        axes[k, 0].imshow(L, cmap="gray", vmin=0, vmax=1)
        axes[k, 0].set_title("entrada L")

        axes[k, 1].imshow(r["L_piramide"], cmap="gray", vmin=0, vmax=1)
        axes[k, 1].set_title(f"piramide, {r['nombre']}\n{texto_ganancias(r['ganancias'])}")

        axes[k, 2].imshow(r["L_starlet"], cmap="gray", vmin=0, vmax=1)
        axes[k, 2].set_title(f"starlet, {r['nombre']}\n{texto_ganancias(r['ganancias'])}")

        axes[k, 3].imshow(r["L_piramide"] - r["L_starlet"], cmap="gray", vmin=-lim, vmax=lim)
        axes[k, 3].set_title(f"piramide - starlet (+-{lim:.3f})")

    for axis in axes.ravel():
        axis.axis("off")

    figura.suptitle("Ganancias por capa (imagenes mostradas en [0, 1], lo que sale de ese rango se ve saturado)")

    figura.tight_layout(rect=(0, 0, 1, 0.97))

    ruta_salida = carpeta_salida / "ganancias_reconstrucciones.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_zoom(
    L,
    resultados,
    carpeta_salida,
):

    lim = limite_diferencia(resultados)

    n_filas = len(ZONAS_ZOOM) * len(resultados)

    figura, axes = plt.subplots(
        n_filas,
        4,
        figsize=(13, 3.5 * n_filas),
    )

    fila = 0

    for nombre_zona, f0, f1, c0, c1 in ZONAS_ZOOM:

        for r in resultados:

            axes[fila, 0].imshow(L[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[fila, 0].set_title(f"{nombre_zona}: entrada L\nfilas [{f0}, {f1}), col. [{c0}, {c1})", fontsize=10)

            axes[fila, 1].imshow(r["L_piramide"][f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[fila, 1].set_title(f"piramide, {r['nombre']}\n{texto_ganancias(r['ganancias'])}", fontsize=10)

            axes[fila, 2].imshow(r["L_starlet"][f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[fila, 2].set_title(f"starlet, {r['nombre']}\n{texto_ganancias(r['ganancias'])}", fontsize=10)

            diferencia = r["L_piramide"] - r["L_starlet"]
            axes[fila, 3].imshow(diferencia[f0:f1, c0:c1], cmap="gray", vmin=-lim, vmax=lim, interpolation="nearest")
            axes[fila, 3].set_title(f"piramide - starlet (+-{lim:.3f})", fontsize=10)

            fila = fila + 1

    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    figura.suptitle("Zoom de las ganancias por capa (imagenes en [0, 1])")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "ganancias_zoom.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_perfil(
    L,
    resultados,
    carpeta_salida,
):

    columnas = np.arange(COL_INICIO_PERFIL, COL_FIN_PERFIL)

    figura, axes = plt.subplots(
        1,
        len(resultados),
        figsize=(7 * len(resultados), 4.5),
    )

    for k in range(len(resultados)):

        r = resultados[k]

        perfil_L = L[FILA_PERFIL, COL_INICIO_PERFIL:COL_FIN_PERFIL]
        perfil_p = r["L_piramide"][FILA_PERFIL, COL_INICIO_PERFIL:COL_FIN_PERFIL]
        perfil_s = r["L_starlet"][FILA_PERFIL, COL_INICIO_PERFIL:COL_FIN_PERFIL]

        axes[k].plot(columnas, perfil_L, color="black", lw=1.5, label="entrada L")
        axes[k].plot(columnas, perfil_p, color="tab:blue", lw=1, label="piramide")
        axes[k].plot(columnas, perfil_s, color="tab:orange", lw=1, linestyle="--", label="starlet")

        axes[k].axhline(0, color="gray", lw=0.8, linestyle=":")
        axes[k].axhline(1, color="gray", lw=0.8, linestyle=":")

        axes[k].set_xlabel("columna")
        axes[k].set_ylabel("valor (sin recortar)")
        axes[k].set_title(f"{r['nombre']}: {texto_ganancias(r['ganancias'])}")
        axes[k].grid(alpha=0.3)
        axes[k].legend()

    figura.suptitle(f"Perfil en la fila {FILA_PERFIL}, columnas [{COL_INICIO_PERFIL}, {COL_FIN_PERFIL}) (pasa por el centro del roseton)")

    figura.tight_layout()

    ruta_salida = carpeta_salida / "ganancias_perfil.png"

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

    resultados = aplicar_y_reconstruir(
        lista_detalles,
        residuo_piramide,
        lista_capas,
        residuo_starlet,
    )

    guardar_tabla(
        L,
        resultados,
        CARPETA_SALIDA,
    )

    graficar_reconstrucciones(
        L,
        resultados,
        CARPETA_SALIDA,
    )

    graficar_zoom(
        L,
        resultados,
        CARPETA_SALIDA,
    )

    graficar_perfil(
        L,
        resultados,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
