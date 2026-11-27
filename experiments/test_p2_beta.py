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


CARPETA_SALIDA = Path("results/pregunta2/beta")

LISTA_METODOS = ["homomorfico", "durand"]

# beta = 1 mantiene las razones entre canales
# beta = 0.6 es el valor por defecto de recolorear en la capsula (la clase 21 dice que se usa 0.4 a 0.6)
# beta = 1.4 esta a la misma distancia de 1 hacia arriba (ver test_p2_barrido_beta)
LISTA_BETA = [0.6, 1.0, 1.4]


def procesar():

    resultados = []

    for nombre, ruta in LISTA_IMAGENES_P2:

        E, Y = cargar_entrada_p2(ruta)

        for metodo in LISTA_METODOS:

            # la luminancia se comprime una sola vez, con los parametros fijos
            Y_nueva = comprimir_luminancia(Y, metodo)

            for beta in LISTA_BETA:

                rgb, recorte = color_por_razon(E, Y, Y_nueva, beta)

                resultado = {
                    "nombre": nombre,
                    "metodo": metodo,
                    "beta": beta,
                    "rgb": rgb,
                    "recorte": recorte,
                    "medidas": medidas_color(E, rgb),
                }

                resultados.append(resultado)

    return resultados


def buscar(
    resultados,
    nombre,
    metodo,
    beta,
):

    for r in resultados:
        if r["nombre"] == nombre and r["metodo"] == metodo and r["beta"] == beta:
            return r

    raise ValueError(f"No esta: {nombre}, {metodo}, beta = {beta}")


def guardar_tabla(
    resultados,
    carpeta_salida,
):

    lineas = []
    lineas.append("Color con la razon de luminancia: C' = Y' * (C / (Y + eps))^beta")
    lineas.append(f"  beta: {LISTA_BETA}, eps = 1e-12, recorte a [0, 1]; medidas contra el HDR original en RGB lineal")
    lineas.append("")
    lineas.append("  imagen     metodo        beta   S original   S despues   cambio de tono (grados)   % pixeles recortados")

    for r in resultados:

        m = r["medidas"]

        lineas.append(f"  {r['nombre']:9s}  {r['metodo']:12s}  {r['beta']:3.1f}    {m['S_antes']:.3f}        {m['S_despues']:.3f}       {m['cambio_tono']:6.2f}                    {r['recorte']:5.2f}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "beta.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_completas(
    resultados,
    carpeta_salida,
):

    filas = []
    for nombre, _ in LISTA_IMAGENES_P2:
        for metodo in LISTA_METODOS:
            filas.append((nombre, metodo))

    figura, axes = plt.subplots(
        len(filas),
        len(LISTA_BETA),
        figsize=(5.2 * len(LISTA_BETA), 5.6 * len(filas)),
    )

    for i in range(len(filas)):

        nombre, metodo = filas[i]

        for j in range(len(LISTA_BETA)):

            r = buscar(resultados, nombre, metodo, LISTA_BETA[j])
            m = r["medidas"]

            axes[i, j].imshow(a_pantalla(r["rgb"]))
            axes[i, j].set_title(f"{nombre}, {metodo}, beta = {r['beta']}\nS = {m['S_despues']:.2f}, tono {m['cambio_tono']:.1f} grados, recorte {r['recorte']:.1f} %", fontsize=10)
            axes[i, j].axis("off")

    figura.suptitle("Color con la razon de luminancia (gamma 2.2)")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "beta.png"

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
    for nombre, _ in LISTA_IMAGENES_P2:
        for zona in ZONAS_P2[nombre]:
            filas.append((nombre, zona))

    columnas = []
    for metodo in LISTA_METODOS:
        for beta in LISTA_BETA:
            columnas.append((metodo, beta))

    figura, axes = plt.subplots(
        len(filas),
        len(columnas),
        figsize=(3.2 * len(columnas), 3.9 * len(filas)),
    )

    for i in range(len(filas)):

        nombre, zona = filas[i]
        f0, f1, c0, c1 = ZONAS_P2[nombre][zona]

        for j in range(len(columnas)):

            metodo, beta = columnas[j]
            r = buscar(resultados, nombre, metodo, beta)

            axes[i, j].imshow(a_pantalla(r["rgb"][f0:f1, c0:c1]), interpolation="nearest")
            axes[i, j].set_title(f"{nombre} {zona}\n{metodo}, beta = {beta}", fontsize=9)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    figura.suptitle("Zonas con la razon de luminancia (gamma 2.2)")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "beta_zonas.png"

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

    resultados = procesar()

    guardar_tabla(
        resultados,
        CARPETA_SALIDA,
    )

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
