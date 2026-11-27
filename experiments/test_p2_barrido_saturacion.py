from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.pregunta2 import LISTA_IMAGENES_P2
from src.pregunta2 import cargar_entrada_p2
from src.pregunta2 import medidas_color
from src.pregunta2 import comprimir_luminancia
from src.pregunta2 import color_por_razon
from src.pregunta2 import ajustar_saturacion


CARPETA_SALIDA = Path("results/pregunta2/barrido_saturacion")

LISTA_METODOS = ["homomorfico", "durand"]

# factores de S que se prueban (se parte de la imagen con beta = 1)
LISTA_FACTORES_BARRIDO = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0]

# betas con los que se quiere comparar (test_p2_beta)
BETA_BAJO = 0.6
BETA_ALTO = 1.4


def barrido():

    resultados = []

    for nombre, ruta in LISTA_IMAGENES_P2:

        E, Y = cargar_entrada_p2(ruta)

        for metodo in LISTA_METODOS:

            Y_nueva = comprimir_luminancia(Y, metodo)

            # imagen de partida: razon de luminancia con beta = 1
            rgb_base, _ = color_por_razon(E, Y, Y_nueva, 1.0)

            # S que se quiere igualar
            rgb_bajo, _ = color_por_razon(E, Y, Y_nueva, BETA_BAJO)
            rgb_alto, _ = color_por_razon(E, Y, Y_nueva, BETA_ALTO)
            S_beta_bajo = medidas_color(E, rgb_bajo)["S_despues"]
            S_beta_alto = medidas_color(E, rgb_alto)["S_despues"]

            lista_S = []
            lista_tono = []
            lista_recorte = []

            for factor in LISTA_FACTORES_BARRIDO:

                rgb, recorte = ajustar_saturacion(rgb_base, factor)
                medidas = medidas_color(E, rgb)

                lista_S.append(medidas["S_despues"])
                lista_tono.append(medidas["cambio_tono"])
                lista_recorte.append(recorte)

            # factor que da la misma S promedio que cada beta (interpolando el barrido, S crece con el factor)
            factor_bajo = np.interp(S_beta_bajo, lista_S, LISTA_FACTORES_BARRIDO)
            factor_alto = np.interp(S_beta_alto, lista_S, LISTA_FACTORES_BARRIDO)

            resultado = {
                "nombre": nombre,
                "metodo": metodo,
                "S": lista_S,
                "tono": lista_tono,
                "recorte": lista_recorte,
                "S_beta_bajo": S_beta_bajo,
                "S_beta_alto": S_beta_alto,
                "factor_bajo": factor_bajo,
                "factor_alto": factor_alto,
            }

            resultados.append(resultado)

    return resultados


def guardar_tabla(
    resultados,
    carpeta_salida,
):

    lineas = []
    lineas.append("Barrido del factor de saturacion: S' = factor * S en HSV, partiendo de beta = 1")
    lineas.append(f"  factores: {LISTA_FACTORES_BARRIDO}")

    for r in resultados:

        lineas.append("")
        lineas.append(f"{r['nombre']}, {r['metodo']}")
        lineas.append("  factor   S despues   cambio de tono (grados)   % pixeles con S recortada a 1")

        for k in range(len(LISTA_FACTORES_BARRIDO)):
            lineas.append(f"  {LISTA_FACTORES_BARRIDO[k]:4.1f}     {r['S'][k]:.3f}       {r['tono'][k]:6.2f}                    {r['recorte'][k]:6.2f}")

    lineas.append("")
    lineas.append(f"Factor que da la misma S promedio que beta = {BETA_BAJO} y beta = {BETA_ALTO}")

    for r in resultados:
        lineas.append(f"  {r['nombre']:9s}  {r['metodo']:12s}  S(beta = {BETA_BAJO}) = {r['S_beta_bajo']:.3f} -> factor {r['factor_bajo']:.3f}   S(beta = {BETA_ALTO}) = {r['S_beta_alto']:.3f} -> factor {r['factor_alto']:.3f}")

    promedio_bajo = np.mean([r["factor_bajo"] for r in resultados])
    promedio_alto = np.mean([r["factor_alto"] for r in resultados])

    lineas.append(f"  promedio de los 4 casos: {promedio_bajo:.3f} y {promedio_alto:.3f}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "barrido_saturacion.txt"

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

        axes[0].plot(LISTA_FACTORES_BARRIDO, r["S"], estilo, color=color, label=etiqueta)
        axes[1].plot(LISTA_FACTORES_BARRIDO, r["tono"], estilo, color=color, label=etiqueta)
        axes[2].plot(LISTA_FACTORES_BARRIDO, r["recorte"], estilo, color=color, label=etiqueta)

    axes[0].set_ylabel("S promedio")
    axes[0].set_title("Saturacion")

    axes[1].set_ylabel("grados")
    axes[1].set_title("Cambio de tono con el original")

    axes[2].set_ylabel("% de pixeles")
    axes[2].set_title("Pixeles con S recortada a 1")

    for axis in axes:
        axis.axvline(1.0, color="gray", lw=0.8, linestyle=":")
        axis.set_xlabel("factor de S")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    figura.suptitle("Barrido del factor de saturacion en HSV (partiendo de beta = 1)")

    figura.tight_layout()

    ruta_salida = carpeta_salida / "barrido_saturacion_curvas.png"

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


if __name__ == "__main__":
    main()
