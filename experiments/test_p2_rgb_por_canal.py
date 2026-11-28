from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.pregunta2 import LISTA_IMAGENES_P2
from src.pregunta2 import ZONAS_P2
from src.pregunta2 import UMBRAL_S_TONO
from src.pregunta2 import cargar_entrada_p2
from src.pregunta2 import a_pantalla
from src.pregunta2 import rgb_a_hsv
from src.pregunta2 import diferencia_tono
from src.pregunta2 import medidas_color
from src.pregunta2 import comprimir_luminancia
from src.pregunta2 import color_por_razon
from src.pregunta2 import aplicar_por_canal
from src.pregunta2 import filtro_homomorfico
from src.pregunta2 import durand_luminancia
from src.pregunta2 import EPS_COLOR
from src.pregunta2 import HOMO_P_BAJO
from src.pregunta2 import HOMO_P_ALTO


CARPETA_SALIDA = Path("results/pregunta2/rgb_por_canal")

LISTA_METODOS = ["homomorfico", "durand"]

# escala de los mapas de cambio de tono (grados)
MAX_CAMBIO_TONO = 60


def mapa_cambio_tono(
    E,
    rgb,
):

    # cambio de tono por pixel, donde alguna de las dos imagenes es casi gris queda sin valor
    H_antes, S_antes, _ = rgb_a_hsv(E)
    H_despues, S_despues, _ = rgb_a_hsv(rgb)

    cambio = diferencia_tono(H_antes, H_despues)

    sin_color = (S_antes <= UMBRAL_S_TONO) | (S_despues <= UMBRAL_S_TONO)

    mapa = np.ma.masked_where(sin_color, cambio)

    return mapa


def procesar(
    nombre,
    ruta,
):

    E, Y = cargar_entrada_p2(ruta)

    resultados = []

    for metodo in LISTA_METODOS:

        # 1. metodo solo en la luminancia y color con la razon C / Y (beta = 1)
        Y_nueva = comprimir_luminancia(Y, metodo)
        rgb_luminancia, recorte_luminancia = color_por_razon(E, Y, Y_nueva, 1.0)

        # 2. el mismo metodo en R, G y B por separado
        rgb_canal, recorte_canal = aplicar_por_canal(E, metodo)

        resultado = {
            "nombre": nombre,
            "metodo": metodo,
            "E": E,
            "Y": Y,
            "Y_nueva": Y_nueva,
            "rgb_luminancia": rgb_luminancia,
            "rgb_canal": rgb_canal,
            "recorte_luminancia": recorte_luminancia,
            "recorte_canal": recorte_canal,
            "medidas_luminancia": medidas_color(E, rgb_luminancia),
            "medidas_canal": medidas_color(E, rgb_canal),
        }

        resultados.append(resultado)

    return resultados


def escala_por_canal(E):

    # que escala le toca a cada canal cuando el metodo se aplica por separado
    lineas = []

    texto_p_bajo = []
    texto_p_alto = []
    texto_k = []
    texto_max = []

    for c in range(3):

        # homomorfico: reescalar lleva los percentiles de g = exp(s) de cada canal a 0 y 1
        g = filtro_homomorfico(E[:, :, c])
        texto_p_bajo.append(f"{np.percentile(g, HOMO_P_BAJO):.2e}")
        texto_p_alto.append(f"{np.percentile(g, HOMO_P_ALTO):.2e}")

        # Durand: cada canal tiene su propio k y el maximo de su base queda en 1
        _, base, _, k = durand_luminancia(E[:, :, c])
        texto_k.append(f"{k:.3f}")
        texto_max.append(f"{10**np.max(base):.3f}")

    lineas.append(f"    homomorfico: p{HOMO_P_BAJO} de g por canal (R, G, B) = {', '.join(texto_p_bajo)}   p{HOMO_P_ALTO} = {', '.join(texto_p_alto)}")
    lineas.append(f"    Durand: k por canal = {', '.join(texto_k)}   10^max(base) por canal (queda en 1) = {', '.join(texto_max)}")

    return lineas


def recorte_por_canal(
    E,
    Y,
    Y_nueva,
):

    # en la version con la luminancia (beta = 1): que canal se sale de 1 antes de recortar
    rgb = Y_nueva[:, :, None] * E / (Y[:, :, None] + EPS_COLOR)

    texto = []
    for c in range(3):
        texto.append(f"{'RGB'[c]} {100 * np.mean(rgb[:, :, c] > 1):.2f} %")

    return ", ".join(texto)


def guardar_tabla(
    resultados,
    carpeta_salida,
):

    lineas = []
    lineas.append("Metodos aplicados a R, G y B por separado vs solo a la luminancia (color con beta = 1)")
    lineas.append(f"  medidas contra el HDR original, en RGB lineal; cambio de tono en pixeles con S > {UMBRAL_S_TONO}")
    lineas.append("")
    lineas.append("  imagen     metodo        version       S original   S despues   cambio de tono (grados)   % pixeles para el tono   % pixeles recortados")

    for r in resultados:

        for version, clave in [("luminancia", "luminancia"), ("por canal", "canal")]:

            m = r[f"medidas_{clave}"]
            recorte = r[f"recorte_{clave}"]

            lineas.append(f"  {r['nombre']:9s}  {r['metodo']:12s}  {version:12s}  {m['S_antes']:.3f}        {m['S_despues']:.3f}       {m['cambio_tono']:6.2f}                    {m['pixeles_tono']:5.1f}                    {recorte:5.2f}")

    # promedio de cada canal: muestra si cambia el balance entre R, G y B
    lineas.append("")
    lineas.append("Promedio de cada canal (RGB lineal, despues de recortar a [0, 1])")

    for r in resultados:

        for version, clave in [("luminancia", "rgb_luminancia"), ("por canal", "rgb_canal")]:

            promedios = np.mean(r[clave], axis=(0, 1))
            texto = " ".join(f"{p:.3f}" for p in promedios)
            lineas.append(f"  {r['nombre']:9s}  {r['metodo']:12s}  {version:12s}  R G B = {texto}   (G / R = {promedios[1] / promedios[0]:.2f}, B / R = {promedios[2] / promedios[0]:.2f})")

    for nombre in sorted(set(r["nombre"] for r in resultados)):
        E = [r["E"] for r in resultados if r["nombre"] == nombre][0]
        promedios = np.mean(E, axis=(0, 1))
        lineas.append(f"  {nombre:9s}  HDR original               G / R = {promedios[1] / promedios[0]:.2f}, B / R = {promedios[2] / promedios[0]:.2f}")

    lineas.append("")
    lineas.append("Por que cambia el color: escala que le toca a cada canal al aplicar el metodo por separado")

    for nombre in sorted(set(r["nombre"] for r in resultados)):
        E = [r["E"] for r in resultados if r["nombre"] == nombre][0]
        lineas.append(f"  {nombre}:")
        lineas.extend(escala_por_canal(E))

    lineas.append("")
    lineas.append("Version con la luminancia (beta = 1): pixeles con cada canal > 1 antes de recortar")

    for r in resultados:
        lineas.append(f"  {r['nombre']:9s}  {r['metodo']:12s}  {recorte_por_canal(r['E'], r['Y'], r['Y_nueva'])}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "rgb_por_canal.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_completas(
    resultados,
    carpeta_salida,
):

    n = len(resultados)

    figura, axes = plt.subplots(
        n,
        4,
        figsize=(20, 5.4 * n),
    )

    for k in range(n):

        r = resultados[k]
        ml = r["medidas_luminancia"]
        mc = r["medidas_canal"]

        axes[k, 0].imshow(a_pantalla(r["rgb_luminancia"]))
        axes[k, 0].set_title(f"{r['nombre']}, {r['metodo']}: solo luminancia, beta = 1\nS = {ml['S_despues']:.2f}, cambio de tono {ml['cambio_tono']:.1f} grados")

        axes[k, 1].imshow(a_pantalla(r["rgb_canal"]))
        axes[k, 1].set_title(f"{r['metodo']} en R, G y B por separado\nS = {mc['S_despues']:.2f}, cambio de tono {mc['cambio_tono']:.1f} grados")

        axes[k, 2].set_facecolor("black")
        im = axes[k, 2].imshow(mapa_cambio_tono(r["E"], r["rgb_luminancia"]), cmap="magma", vmin=0, vmax=MAX_CAMBIO_TONO)
        axes[k, 2].set_title("cambio de tono, solo luminancia (grados)")
        figura.colorbar(im, ax=axes[k, 2], fraction=0.046, pad=0.04)

        axes[k, 3].set_facecolor("black")
        im = axes[k, 3].imshow(mapa_cambio_tono(r["E"], r["rgb_canal"]), cmap="magma", vmin=0, vmax=MAX_CAMBIO_TONO)
        axes[k, 3].set_title("cambio de tono, por canal (grados)")
        figura.colorbar(im, ax=axes[k, 3], fraction=0.046, pad=0.04)

    for axis in axes.ravel():
        axis.axis("off")

    figura.suptitle(f"Metodo en la luminancia vs en cada canal (gamma 2.2; en negro los pixeles con S <= {UMBRAL_S_TONO}, sin tono)")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "rgb_por_canal.png"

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

    nombres = []
    for r in resultados:
        if r["nombre"] not in nombres:
            nombres.append(r["nombre"])

    filas = []
    for nombre in nombres:
        for zona in ZONAS_P2[nombre]:
            filas.append((nombre, zona))

    figura, axes = plt.subplots(
        len(filas),
        4,
        figsize=(14, 4.2 * len(filas)),
    )

    for k in range(len(filas)):

        nombre, zona = filas[k]
        f0, f1, c0, c1 = ZONAS_P2[nombre][zona]

        columna = 0

        for metodo in LISTA_METODOS:

            r = [x for x in resultados if x["nombre"] == nombre and x["metodo"] == metodo][0]

            axes[k, columna].imshow(a_pantalla(r["rgb_luminancia"][f0:f1, c0:c1]), interpolation="nearest")
            axes[k, columna].set_title(f"{nombre} {zona}\n{metodo}, solo luminancia", fontsize=10)

            axes[k, columna + 1].imshow(a_pantalla(r["rgb_canal"][f0:f1, c0:c1]), interpolation="nearest")
            axes[k, columna + 1].set_title(f"{nombre} {zona}\n{metodo}, por canal", fontsize=10)

            columna = columna + 2

    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    figura.suptitle("Zonas: metodo en la luminancia (beta = 1) vs en cada canal (gamma 2.2)")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "rgb_por_canal_zonas.png"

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

    resultados = []

    for nombre, ruta in LISTA_IMAGENES_P2:
        resultados.extend(procesar(nombre, ruta))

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
