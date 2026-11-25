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
from experiments.test_p1_ganancias import CONFIGURACIONES


CARPETA_SALIDA = Path("results/pregunta1/barrido_ganancias")

# cada familia sale de una configuracion base: g = 1 + k * (g_base - 1)
# k = 0.5 (suave), 1 (la base) y 2 (fuerte); asi solo cambia la intensidad y no a que escalas se aplica
LISTA_K = [0.5, 1.0, 2.0]

# zona donde se ve mejor cada familia (multiplos de 16, las mismas de test_p1_ganancias)
ZONA_POR_FAMILIA = {
    "finas": ("vitrales", 400, 560, 256, 416),
    "gruesas": ("roseton", 64, 224, 96, 256),
}

# interior del roseton, para medir cuanto se satura
ROSETON_INTERIOR = (100, 184, 140, 228)


def ganancias_escaladas(
    ganancias_base,
    k,
):

    ganancias = []

    for g in ganancias_base:
        ganancias.append(1 + k * (g - 1))

    return ganancias


def texto_ganancias(ganancias):

    texto = "[" + ", ".join(f"{g:g}" for g in ganancias) + "]"

    return texto


def medir(
    L,
    L_nueva,
):

    f0, f1, c0, c1 = ROSETON_INTERIOR

    medidas = {
        "fuera": 100 * np.mean((L_nueva < 0) | (L_nueva > 1)),
        "std": np.std(L_nueva),
        "rmse": calcular_rmse(L, L_nueva),
        "roseton_sobre_1": 100 * np.mean(L_nueva[f0:f1, c0:c1] > 1),
    }

    return medidas


def barrido(
    L,
    lista_detalles,
    residuo_piramide,
    lista_capas,
    residuo_starlet,
):

    resultados = []

    for nombre, ganancias_base in CONFIGURACIONES:

        for k in LISTA_K:

            ganancias = ganancias_escaladas(ganancias_base, k)

            L_piramide = reconstruir_piramide(aplicar_ganancias(lista_detalles, ganancias), residuo_piramide)
            L_starlet = reconstruir_starlet(aplicar_ganancias(lista_capas, ganancias), residuo_starlet)

            resultado = {
                "familia": nombre,
                "k": k,
                "ganancias": ganancias,
                "L_piramide": L_piramide,
                "L_starlet": L_starlet,
                "medidas_piramide": medir(L, L_piramide),
                "medidas_starlet": medir(L, L_starlet),
            }

            resultados.append(resultado)

    return resultados


def guardar_tabla(
    L,
    resultados,
    carpeta_salida,
):

    f0, f1, c0, c1 = ROSETON_INTERIOR

    lineas = []
    lineas.append("Barrido de ganancias de la P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, {N_ESCALAS} escalas, g = 1 + k * (g_base - 1), k = {LISTA_K}")
    lineas.append(f"  configuraciones base (test_p1_ganancias, k = 1): {[(n, texto_ganancias(g)) for n, g in CONFIGURACIONES]}")
    lineas.append(f"  entrada L: std {np.std(L):.4f}, interior del roseton (filas [{f0}, {f1}), col. [{c0}, {c1})) con L > 0.9: {100 * np.mean(L[f0:f1, c0:c1] > 0.9):.1f} %")
    lineas.append("")
    lineas.append("  familia   k     ganancias                   % fuera de [0,1]   std              RMSE con L        % roseton > 1")
    lineas.append("                                              pir     sta        pir     sta      pir     sta       pir     sta")

    for r in resultados:

        mp = r["medidas_piramide"]
        ms = r["medidas_starlet"]

        texto_g = texto_ganancias(r["ganancias"])

        lineas.append(f"  {r['familia']:8s}  {r['k']:3g}   {texto_g:26s}  {mp['fuera']:5.2f}   {ms['fuera']:5.2f}      {mp['std']:.3f}   {ms['std']:.3f}    {mp['rmse']:.4f}  {ms['rmse']:.4f}    {mp['roseton_sobre_1']:5.1f}   {ms['roseton_sobre_1']:5.1f}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "barrido_ganancias.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_zonas(
    L,
    resultados,
    carpeta_salida,
):

    familias = [nombre for nombre, _ in CONFIGURACIONES]

    figura, axes = plt.subplots(
        2 * len(familias),
        len(LISTA_K) + 1,
        figsize=(3.4 * (len(LISTA_K) + 1), 4.5 * 2 * len(familias)),
    )

    for f in range(len(familias)):

        familia = familias[f]
        nombre_zona, f0, f1, c0, c1 = ZONA_POR_FAMILIA[familia]

        de_familia = [r for r in resultados if r["familia"] == familia]

        for fila, representacion in [(2 * f, "piramide"), (2 * f + 1, "starlet")]:

            axes[fila, 0].imshow(L[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[fila, 0].set_title(f"{nombre_zona}: entrada L", fontsize=10)

            for k in range(len(de_familia)):

                r = de_familia[k]
                medidas = r[f"medidas_{representacion}"]

                axes[fila, k + 1].imshow(r[f"L_{representacion}"][f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                axes[fila, k + 1].set_title(f"{representacion}, {familia}, k = {r['k']:g}\ng = {texto_ganancias(r['ganancias'])}\n{medidas['fuera']:.1f} % fuera de [0, 1]", fontsize=9)

    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    figura.suptitle("Barrido de la intensidad de las ganancias (imagenes en [0, 1])")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "barrido_ganancias_zonas.png"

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

    lista_detalles, residuo_piramide = piramide_laplaciana(L, N_ESCALAS)
    lista_capas, residuo_starlet = starlet(L, N_ESCALAS)

    resultados = barrido(
        L,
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

    graficar_zonas(
        L,
        resultados,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
