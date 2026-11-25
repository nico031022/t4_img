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
from src.pregunta1 import umbral_duro
from experiments.test_p1_umbral import LISTA_ALPHA


CARPETA_SALIDA = Path("results/pregunta1/barrido_alpha")

# barrido mas fino que el de test_p1_umbral, para ver de donde salen los alpha elegidos
LISTA_ALPHA_BARRIDO = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]

# zona con estructuras finas y de bajo contraste (la misma de test_p1_umbral)
ZONA = ("columnas y baranda", 512, 640, 112, 272)


def porcentaje_total(lista_capas):

    # porcentaje de todos los coeficientes de detalle distintos de 0
    total = 0
    distintos = 0

    for capa in lista_capas:
        total = total + capa.size
        distintos = distintos + np.count_nonzero(capa)

    porcentaje = 100 * distintos / total

    return porcentaje


def barrido(
    L,
    lista_detalles,
    residuo_piramide,
    lista_capas,
    residuo_starlet,
):

    resultados = []

    for alpha in LISTA_ALPHA_BARRIDO:

        detalles_umbral, porcentajes_p, _ = umbral_duro(lista_detalles, alpha)
        capas_umbral, porcentajes_s, _ = umbral_duro(lista_capas, alpha)

        L_piramide = reconstruir_piramide(detalles_umbral, residuo_piramide)
        L_starlet = reconstruir_starlet(capas_umbral, residuo_starlet)

        resultado = {
            "alpha": alpha,
            "L_piramide": L_piramide,
            "L_starlet": L_starlet,
            "porcentajes_piramide": porcentajes_p,
            "porcentajes_starlet": porcentajes_s,
            "total_piramide": porcentaje_total(detalles_umbral),
            "total_starlet": porcentaje_total(capas_umbral),
            "rmse_piramide": calcular_rmse(L, L_piramide),
            "rmse_starlet": calcular_rmse(L, L_starlet),
        }

        resultados.append(resultado)

    return resultados


def guardar_tabla(
    resultados,
    carpeta_salida,
):

    lineas = []
    lineas.append("Barrido de alpha para el umbral duro de la P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, {N_ESCALAS} escalas de detalle, T_j = alpha * max|d_j|")
    lineas.append(f"  alpha usados en test_p1_umbral (marcados con *): {LISTA_ALPHA}")
    lineas.append("")
    lineas.append("  alpha    % detalle piramide   % detalle starlet   RMSE piramide   RMSE starlet   % por capa piramide (j=1..5)        % por capa starlet (j=1..5)")

    for r in resultados:

        if r["alpha"] in LISTA_ALPHA:
            marca = "*"
        else:
            marca = " "

        texto_p = " ".join(f"{p:5.1f}" for p in r["porcentajes_piramide"])
        texto_s = " ".join(f"{p:5.1f}" for p in r["porcentajes_starlet"])

        lineas.append(f"  {r['alpha']:4g} {marca}      {r['total_piramide']:6.2f}              {r['total_starlet']:6.2f}            {r['rmse_piramide']:.4f}          {r['rmse_starlet']:.4f}         {texto_p}     {texto_s}")

    lineas.append("")
    lineas.append("Cuanto baja el % de detalle conservado entre un alpha elegido y el siguiente")

    for k in range(len(LISTA_ALPHA) - 1):

        a1 = LISTA_ALPHA[k]
        a2 = LISTA_ALPHA[k + 1]

        r1 = [r for r in resultados if r["alpha"] == a1][0]
        r2 = [r for r in resultados if r["alpha"] == a2][0]

        factor_p = r1["total_piramide"] / r2["total_piramide"]
        factor_s = r1["total_starlet"] / r2["total_starlet"]

        lineas.append(f"  {a1} -> {a2}: piramide / {factor_p:.1f}, starlet / {factor_s:.1f}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "barrido_alpha.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_curvas(
    resultados,
    carpeta_salida,
):

    alphas = [r["alpha"] for r in resultados]

    figura, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    axes[0].plot(alphas, [r["total_piramide"] for r in resultados], "o-", label="piramide")
    axes[0].plot(alphas, [r["total_starlet"] for r in resultados], "s--", label="starlet")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("alpha")
    axes[0].set_ylabel("% de coeficientes de detalle conservados")
    axes[0].set_title("Coeficientes conservados")

    axes[1].plot(alphas, [r["rmse_piramide"] for r in resultados], "o-", label="piramide")
    axes[1].plot(alphas, [r["rmse_starlet"] for r in resultados], "s--", label="starlet")
    axes[1].set_xlabel("alpha")
    axes[1].set_ylabel("RMSE con L")
    axes[1].set_title("Error de reconstruccion")

    for axis in axes:
        for alpha in LISTA_ALPHA:
            axis.axvline(alpha, color="gray", lw=0.8, linestyle=":")
        axis.grid(alpha=0.3, which="both")
        axis.legend()

    figura.suptitle(f"Barrido de alpha (lineas punteadas: alpha usados en test_p1_umbral = {LISTA_ALPHA})")

    figura.tight_layout()

    ruta_salida = carpeta_salida / "barrido_alpha_curvas.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_zona(
    L,
    resultados,
    carpeta_salida,
):

    nombre, f0, f1, c0, c1 = ZONA

    n = len(resultados)

    figura, axes = plt.subplots(
        2,
        n + 1,
        figsize=(2.6 * (n + 1), 6.4),
    )

    for fila in range(2):
        axes[fila, 0].imshow(L[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[fila, 0].set_title("entrada L", fontsize=9)

    for k in range(n):

        r = resultados[k]

        axes[0, k + 1].imshow(r["L_piramide"][f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[0, k + 1].set_title(f"piramide {r['alpha']:g}\n{r['total_piramide']:.1f} %", fontsize=9)

        axes[1, k + 1].imshow(r["L_starlet"][f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1, k + 1].set_title(f"starlet {r['alpha']:g}\n{r['total_starlet']:.1f} %", fontsize=9)

    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    figura.suptitle(f"{nombre} (filas [{f0}, {f1}), columnas [{c0}, {c1})): alpha y % de detalle conservado, escala [0, 1]")

    figura.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)

    ruta_salida = carpeta_salida / "barrido_alpha_zona.png"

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
        resultados,
        CARPETA_SALIDA,
    )

    graficar_curvas(
        resultados,
        CARPETA_SALIDA,
    )

    graficar_zona(
        L,
        resultados,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
