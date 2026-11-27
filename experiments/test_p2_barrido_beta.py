from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.pregunta2 import LISTA_IMAGENES_P2
from src.pregunta2 import ZONAS_P2
from src.pregunta2 import cargar_entrada_p2
from src.pregunta2 import a_pantalla
from src.pregunta2 import medidas_color
from src.pregunta2 import comprimir_luminancia
from src.pregunta2 import color_por_razon


CARPETA_SALIDA = Path("results/pregunta2/barrido_beta")

LISTA_METODOS = ["homomorfico", "durand"]

# barrido de beta; los que se usan en test_p2_beta son 0.6, 1 y 1.4
LISTA_BETA_BARRIDO = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
LISTA_BETA_ELEGIDOS = [0.6, 1.0, 1.4]

# betas que se muestran en el zoom (incluye los extremos para ver que pasa)
LISTA_BETA_ZOOM = [0.2, 0.6, 1.0, 1.4, 2.0]


def barrido():

    resultados = []

    for nombre, ruta in LISTA_IMAGENES_P2:

        E, Y = cargar_entrada_p2(ruta)

        for metodo in LISTA_METODOS:

            Y_nueva = comprimir_luminancia(Y, metodo)

            lista_S = []
            lista_tono = []
            lista_recorte = []
            imagenes = {}

            for beta in LISTA_BETA_BARRIDO:

                rgb, recorte = color_por_razon(E, Y, Y_nueva, beta)
                medidas = medidas_color(E, rgb)

                lista_S.append(medidas["S_despues"])
                lista_tono.append(medidas["cambio_tono"])
                lista_recorte.append(recorte)

                if beta in LISTA_BETA_ZOOM:
                    imagenes[beta] = rgb

            resultado = {
                "nombre": nombre,
                "metodo": metodo,
                "S_original": medidas["S_antes"],
                "S": lista_S,
                "tono": lista_tono,
                "recorte": lista_recorte,
                "imagenes": imagenes,
            }

            resultados.append(resultado)

    return resultados


def guardar_tabla(
    resultados,
    carpeta_salida,
):

    lineas = []
    lineas.append("Barrido de beta: C' = Y' * (C / (Y + eps))^beta, eps = 1e-12, recorte a [0, 1]")
    lineas.append(f"  beta: {LISTA_BETA_BARRIDO}")
    lineas.append(f"  elegidos para test_p2_beta: {LISTA_BETA_ELEGIDOS} (marcados con *)")

    for r in resultados:

        lineas.append("")
        lineas.append(f"{r['nombre']}, {r['metodo']} (S del original = {r['S_original']:.3f})")
        lineas.append("  beta     S despues   cambio de tono (grados)   % pixeles recortados")

        for k in range(len(LISTA_BETA_BARRIDO)):

            beta = LISTA_BETA_BARRIDO[k]

            if beta in LISTA_BETA_ELEGIDOS:
                marca = "*"
            else:
                marca = " "

            lineas.append(f"  {beta:3.1f} {marca}    {r['S'][k]:.3f}       {r['tono'][k]:6.2f}                    {r['recorte'][k]:6.2f}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "barrido_beta.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_curvas(
    resultados,
    carpeta_salida,
):

    figura, axes = plt.subplots(
        1,
        3,
        figsize=(19, 5),
    )

    estilos = {"homomorfico": "o-", "durand": "s--"}
    colores = {"cathedral": "tab:purple", "belgium": "tab:orange"}

    for r in resultados:

        etiqueta = f"{r['nombre']}, {r['metodo']}"
        estilo = estilos[r["metodo"]]
        color = colores[r["nombre"]]

        axes[0].plot(LISTA_BETA_BARRIDO, r["S"], estilo, color=color, label=etiqueta)
        axes[1].plot(LISTA_BETA_BARRIDO, r["tono"], estilo, color=color, label=etiqueta)
        axes[2].plot(LISTA_BETA_BARRIDO, r["recorte"], estilo, color=color, label=etiqueta)

        # S del original como referencia
        axes[0].axhline(r["S_original"], color=color, lw=0.8, linestyle=":")

    axes[0].set_ylabel("S promedio")
    axes[0].set_title("Saturacion (punteado: S del original)")

    axes[1].set_ylabel("grados")
    axes[1].set_title("Cambio de tono con el original")

    axes[2].set_ylabel("% de pixeles")
    axes[2].set_title("Pixeles recortados (algun canal fuera de [0, 1])")

    for axis in axes:
        for beta in LISTA_BETA_ELEGIDOS:
            axis.axvline(beta, color="gray", lw=0.8, linestyle=":")
        axis.set_xlabel("beta")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    figura.suptitle(f"Barrido de beta (lineas verticales: beta usados = {LISTA_BETA_ELEGIDOS})")

    figura.tight_layout()

    ruta_salida = carpeta_salida / "barrido_beta_curvas.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_zoom(
    resultados,
    carpeta_salida,
):

    # zona de colores intensos de cathedral, que es donde mas se nota beta
    nombre = "cathedral"
    f0, f1, c0, c1 = ZONAS_P2[nombre]["color"]

    de_imagen = [r for r in resultados if r["nombre"] == nombre]

    figura, axes = plt.subplots(
        len(de_imagen),
        len(LISTA_BETA_ZOOM),
        figsize=(3.4 * len(LISTA_BETA_ZOOM), 4.4 * len(de_imagen)),
    )

    for i in range(len(de_imagen)):

        r = de_imagen[i]

        for j in range(len(LISTA_BETA_ZOOM)):

            beta = LISTA_BETA_ZOOM[j]
            k = LISTA_BETA_BARRIDO.index(beta)

            axes[i, j].imshow(a_pantalla(r["imagenes"][beta][f0:f1, c0:c1]), interpolation="nearest")
            axes[i, j].set_title(f"{r['metodo']}, beta = {beta}\nS = {r['S'][k]:.2f}, recorte {r['recorte'][k]:.1f} %", fontsize=10)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    figura.suptitle(f"{nombre}, zona color (filas [{f0}, {f1}), col. [{c0}, {c1})), gamma 2.2")

    figura.tight_layout(rect=(0, 0, 1, 0.96))

    ruta_salida = carpeta_salida / "barrido_beta_zoom.png"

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

    resultados = barrido()

    guardar_tabla(
        resultados,
        CARPETA_SALIDA,
    )

    graficar_curvas(
        resultados,
        CARPETA_SALIDA,
    )

    graficar_zoom(
        resultados,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
