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


CARPETA_SALIDA = Path("results/pregunta1/umbral")

# mismos alpha para las dos representaciones, de poco a mucho umbral
# (con 0.05 queda ~40-55 % de cada capa y con 0.4 ~1 %)
LISTA_ALPHA = [0.05, 0.1, 0.2, 0.4]

# zonas del zoom: (nombre, fila_inicio, fila_fin, col_inicio, col_fin), multiplos de 16
# el roseton es la misma zona de test_p1_capas
ZONAS_ZOOM = [
    ("roseton", 64, 224, 96, 256),
    ("columnas y baranda", 512, 640, 112, 272),
]


def umbral_y_reconstruir(
    lista_detalles,
    residuo_piramide,
    lista_capas,
    residuo_starlet,
):

    resultados = []

    for alpha in LISTA_ALPHA:

        # 1. umbral duro en las capas de detalle de cada representacion
        detalles_umbral, porcentajes_piramide, T_piramide = umbral_duro(lista_detalles, alpha)
        capas_umbral, porcentajes_starlet, T_starlet = umbral_duro(lista_capas, alpha)

        # 2. reconstruir con el residuo sin modificar
        L_piramide = reconstruir_piramide(detalles_umbral, residuo_piramide)
        L_starlet = reconstruir_starlet(capas_umbral, residuo_starlet)

        # 3. contar los coeficientes distintos de 0 (detalle + residuo)
        n_piramide = residuo_piramide.size
        for d in detalles_umbral:
            n_piramide = n_piramide + np.count_nonzero(d)

        n_starlet = residuo_starlet.size
        for w in capas_umbral:
            n_starlet = n_starlet + np.count_nonzero(w)

        # 4. porcentaje de todos los coeficientes de detalle (ponderado por el tamano de cada capa)
        total_detalle_p = 0
        conservados_p = 0
        for d in detalles_umbral:
            total_detalle_p = total_detalle_p + d.size
            conservados_p = conservados_p + np.count_nonzero(d)

        total_detalle_s = 0
        conservados_s = 0
        for w in capas_umbral:
            total_detalle_s = total_detalle_s + w.size
            conservados_s = conservados_s + np.count_nonzero(w)

        resultado = {
            "alpha": alpha,
            "L_piramide": L_piramide,
            "L_starlet": L_starlet,
            "porcentajes_piramide": porcentajes_piramide,
            "porcentajes_starlet": porcentajes_starlet,
            "T_piramide": T_piramide,
            "T_starlet": T_starlet,
            "n_piramide": n_piramide,
            "n_starlet": n_starlet,
            "total_piramide": 100 * conservados_p / total_detalle_p,
            "total_starlet": 100 * conservados_s / total_detalle_s,
        }

        resultados.append(resultado)

    return resultados


def guardar_tabla(
    L,
    resultados,
    carpeta_salida,
):

    n_pixeles = L.size

    lineas = []
    lineas.append("Umbral duro P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, {L.shape[0]} x {L.shape[1]}, {N_ESCALAS} escalas de detalle + residuo")
    lineas.append("  T_j = alpha * max|d_j| en cada capa, se conserva |d| > T_j, el residuo no se toca")
    lineas.append(f"  alpha: {LISTA_ALPHA}")

    for r in resultados:

        lineas.append("")
        lineas.append(f"alpha = {r['alpha']}")
        lineas.append("  capa    T_j piramide   % conservado piramide  |  T_j starlet   % conservado starlet")

        for j in range(N_ESCALAS):
            texto_p = f"{r['T_piramide'][j]:.4f}         {r['porcentajes_piramide'][j]:6.2f} %"
            texto_s = f"{r['T_starlet'][j]:.4f}        {r['porcentajes_starlet'][j]:6.2f} %"
            lineas.append(f"  {j + 1}       {texto_p}               |  {texto_s}")

        rmse_p = calcular_rmse(L, r["L_piramide"])
        rmse_s = calcular_rmse(L, r["L_starlet"])

        lineas.append(f"  % de todos los coeficientes de detalle conservados: piramide {r['total_piramide']:.2f} %   starlet {r['total_starlet']:.2f} %")
        lineas.append(f"  coeficientes distintos de 0 (detalle + residuo): piramide {r['n_piramide']} ({r['n_piramide'] / n_pixeles:.3f} pixeles)   starlet {r['n_starlet']} ({r['n_starlet'] / n_pixeles:.3f} pixeles)")
        lineas.append(f"  RMSE con L: piramide {rmse_p:.4f}   starlet {rmse_s:.4f}")
        lineas.append(f"  valores reconstruidos: piramide [{np.min(r['L_piramide']):.3f}, {np.max(r['L_piramide']):.3f}]   starlet [{np.min(r['L_starlet']):.3f}, {np.max(r['L_starlet']):.3f}]")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "umbral.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_porcentajes(
    L,
    resultados,
    carpeta_salida,
):

    escalas = np.arange(1, N_ESCALAS + 1)

    figura, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    colores = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for k in range(len(resultados)):

        r = resultados[k]

        axes[0].plot(escalas, r["porcentajes_piramide"], "o-", color=colores[k], label=f"piramide, alpha = {r['alpha']}")
        axes[0].plot(escalas, r["porcentajes_starlet"], "s--", color=colores[k], label=f"starlet, alpha = {r['alpha']}")

    axes[0].set_yscale("log")
    axes[0].set_ylim(0.1, 100)
    axes[0].set_xticks(escalas)
    axes[0].set_xlabel("capa j")
    axes[0].set_ylabel("% de coeficientes conservados")
    axes[0].set_title("Coeficientes conservados por capa")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8, ncol=2, loc="lower right")

    rmse_piramide = [calcular_rmse(L, r["L_piramide"]) for r in resultados]
    rmse_starlet = [calcular_rmse(L, r["L_starlet"]) for r in resultados]

    axes[1].plot(LISTA_ALPHA, rmse_piramide, "o-", label="piramide")
    axes[1].plot(LISTA_ALPHA, rmse_starlet, "s--", label="starlet")
    axes[1].set_xlabel("alpha")
    axes[1].set_ylabel("RMSE con L")
    axes[1].set_title("Error de reconstruccion")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    figura.suptitle(f"Umbral duro T_j = alpha * max|d_j|, {N_ESCALAS} escalas, filtro B3")

    figura.tight_layout()

    ruta_salida = carpeta_salida / "umbral_porcentajes.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_reconstrucciones(
    L,
    resultados,
    carpeta_salida,
):

    n = len(resultados)

    figura, axes = plt.subplots(
        4,
        n,
        figsize=(3.6 * n, 21),
    )

    for k in range(n):

        r = resultados[k]

        error_p = L - r["L_piramide"]
        error_s = L - r["L_starlet"]

        # misma escala de error para las dos representaciones con el mismo alpha
        lim = np.percentile(np.abs(np.concatenate([error_p.ravel(), error_s.ravel()])), 99.5)

        axes[0, k].imshow(r["L_piramide"], cmap="gray", vmin=0, vmax=1)
        axes[0, k].set_title(f"piramide, alpha = {r['alpha']}\nRMSE = {calcular_rmse(L, r['L_piramide']):.4f}")

        axes[1, k].imshow(r["L_starlet"], cmap="gray", vmin=0, vmax=1)
        axes[1, k].set_title(f"starlet, alpha = {r['alpha']}\nRMSE = {calcular_rmse(L, r['L_starlet']):.4f}")

        axes[2, k].imshow(error_p, cmap="gray", vmin=-lim, vmax=lim)
        axes[2, k].set_title(f"L - piramide (+-{lim:.3f})\n{r['total_piramide']:.1f} % de coef. de detalle")

        axes[3, k].imshow(error_s, cmap="gray", vmin=-lim, vmax=lim)
        axes[3, k].set_title(f"L - starlet (+-{lim:.3f})\n{r['total_starlet']:.1f} % de coef. de detalle")

    for axis in axes.ravel():
        axis.axis("off")

    figura.suptitle("Reconstruccion despues del umbral duro (reconstruccion en [0, 1], error con la misma escala en cada columna)")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "umbral_reconstrucciones.png"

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

    n = len(resultados)

    figura, axes = plt.subplots(
        2 * len(ZONAS_ZOOM),
        n + 1,
        figsize=(3.2 * (n + 1), 3.6 * 2 * len(ZONAS_ZOOM)),
    )

    for z in range(len(ZONAS_ZOOM)):

        nombre, f0, f1, c0, c1 = ZONAS_ZOOM[z]

        fila_p = 2 * z
        fila_s = 2 * z + 1

        axes[fila_p, 0].imshow(L[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[fila_p, 0].set_title(f"{nombre}: entrada L\nfilas [{f0}, {f1}), col. [{c0}, {c1})", fontsize=10)
        axes[fila_s, 0].imshow(L[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[fila_s, 0].set_title(f"{nombre}: entrada L\nfilas [{f0}, {f1}), col. [{c0}, {c1})", fontsize=10)

        for k in range(n):

            r = resultados[k]

            axes[fila_p, k + 1].imshow(r["L_piramide"][f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[fila_p, k + 1].set_title(f"piramide, alpha = {r['alpha']}")

            axes[fila_s, k + 1].imshow(r["L_starlet"][f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[fila_s, k + 1].set_title(f"starlet, alpha = {r['alpha']}")

    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])

    figura.suptitle("Zoom despues del umbral duro, todo en escala [0, 1]")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "umbral_zoom.png"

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

    resultados = umbral_y_reconstruir(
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

    graficar_porcentajes(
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


if __name__ == "__main__":
    main()
