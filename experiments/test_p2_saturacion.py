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
from src.pregunta2 import ajustar_saturacion
from src.comun import luminancia


CARPETA_SALIDA = Path("results/pregunta2/saturacion")

LISTA_METODOS = ["homomorfico", "durand"]

# factores de S: 1 es la identidad; 0.7 y 1.2 dan mas o menos la misma S promedio
# que beta = 0.6 y beta = 1.4 (promedio de los 4 casos en test_p2_barrido_saturacion: 0.707 y 1.218)
LISTA_FACTORES = [0.7, 1.0, 1.2]

# beta con que se compara cada factor
PARES = [(0.6, 0.7), (1.0, 1.0), (1.4, 1.2)]


def procesar():

    resultados = []

    for nombre, ruta in LISTA_IMAGENES_P2:

        E, Y = cargar_entrada_p2(ruta)

        for metodo in LISTA_METODOS:

            Y_nueva = comprimir_luminancia(Y, metodo)

            # imagen de partida: beta = 1 (mantiene el tono del original)
            rgb_base, recorte_base = color_por_razon(E, Y, Y_nueva, 1.0)

            for beta, factor in PARES:

                # estrategia 1: beta
                rgb_beta, recorte_beta = color_por_razon(E, Y, Y_nueva, beta)

                # estrategia 2: S en HSV
                rgb_s, recorte_s = ajustar_saturacion(rgb_base, factor)

                resultado = {
                    "nombre": nombre,
                    "metodo": metodo,
                    "beta": beta,
                    "factor": factor,
                    "rgb_beta": rgb_beta,
                    "rgb_s": rgb_s,
                    "recorte_beta": recorte_beta,
                    "recorte_base": recorte_base,
                    "recorte_s": recorte_s,
                    "medidas_beta": medidas_color(E, rgb_beta),
                    "medidas_s": medidas_color(E, rgb_s),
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
    lineas.append("Estrategia 2 (S' = factor * S en HSV, partiendo de beta = 1) vs estrategia 1 (beta)")
    lineas.append(f"  pares comparados (beta, factor): {PARES}")
    lineas.append("  recorte beta: % pixeles con algun canal fuera de [0, 1]")
    lineas.append("  recorte S: % pixeles recortados al hacer beta = 1 + % pixeles con factor * S > 1")
    lineas.append("")
    lineas.append("  Y promedio: luminancia promedio de la imagen reconstruida (lineal), para ver si se oscurece o aclara")
    lineas.append("")
    lineas.append("  imagen     metodo        estrategia     S despues   cambio de tono (grados)   Y promedio   recorte")

    for r in resultados:

        mb = r["medidas_beta"]
        ms = r["medidas_s"]

        Y_beta = np.mean(luminancia(r["rgb_beta"]))
        Y_s = np.mean(luminancia(r["rgb_s"]))

        lineas.append(f"  {r['nombre']:9s}  {r['metodo']:12s}  beta = {r['beta']:3.1f}     {mb['S_despues']:.3f}       {mb['cambio_tono']:6.2f}                    {Y_beta:.4f}       {r['recorte_beta']:5.2f} %")
        lineas.append(f"  {r['nombre']:9s}  {r['metodo']:12s}  S x {r['factor']:3.1f}      {ms['S_despues']:.3f}       {ms['cambio_tono']:6.2f}                    {Y_s:.4f}       {r['recorte_base']:5.2f} % + {r['recorte_s']:5.2f} %")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "saturacion.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def columnas_figura():

    # orden de las columnas: beta bajo, S bajo, identidad, beta alto, S alto
    columnas = [
        ("beta", 0.6),
        ("s", 0.6),
        ("beta", 1.0),
        ("beta", 1.4),
        ("s", 1.4),
    ]

    return columnas


def titulo(
    r,
    tipo,
):

    if tipo == "beta":
        m = r["medidas_beta"]
        texto = f"beta = {r['beta']}"
    else:
        m = r["medidas_s"]
        texto = f"S x {r['factor']}"

    if r["beta"] == 1.0:
        texto = "beta = 1 (= S x 1)"

    return texto, m


def graficar_completas(
    resultados,
    carpeta_salida,
):

    filas = []
    for nombre, _ in LISTA_IMAGENES_P2:
        for metodo in LISTA_METODOS:
            filas.append((nombre, metodo))

    columnas = columnas_figura()

    figura, axes = plt.subplots(
        len(filas),
        len(columnas),
        figsize=(4.4 * len(columnas), 5.2 * len(filas)),
    )

    for i in range(len(filas)):

        nombre, metodo = filas[i]

        for j in range(len(columnas)):

            tipo, beta = columnas[j]
            r = buscar(resultados, nombre, metodo, beta)
            texto, m = titulo(r, tipo)

            axes[i, j].imshow(a_pantalla(r[f"rgb_{tipo}"]))
            axes[i, j].set_title(f"{nombre}, {metodo}\n{texto}: S = {m['S_despues']:.2f}, tono {m['cambio_tono']:.1f} grados", fontsize=10)
            axes[i, j].axis("off")

    figura.suptitle("Estrategia 1 (beta) vs estrategia 2 (S en HSV) a S promedio parecida (gamma 2.2)")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "saturacion.png"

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
            for metodo in LISTA_METODOS:
                filas.append((nombre, zona, metodo))

    columnas = columnas_figura()

    figura, axes = plt.subplots(
        len(filas),
        len(columnas),
        figsize=(3.2 * len(columnas), 3.7 * len(filas)),
    )

    for i in range(len(filas)):

        nombre, zona, metodo = filas[i]
        f0, f1, c0, c1 = ZONAS_P2[nombre][zona]

        for j in range(len(columnas)):

            tipo, beta = columnas[j]
            r = buscar(resultados, nombre, metodo, beta)
            texto, _ = titulo(r, tipo)

            axes[i, j].imshow(a_pantalla(r[f"rgb_{tipo}"][f0:f1, c0:c1]), interpolation="nearest")
            axes[i, j].set_title(f"{nombre} {zona}, {metodo}\n{texto}", fontsize=9)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    figura.suptitle("Zonas: beta vs S en HSV (gamma 2.2)")

    figura.tight_layout(rect=(0, 0, 1, 0.99))

    ruta_salida = carpeta_salida / "saturacion_zonas.png"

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
