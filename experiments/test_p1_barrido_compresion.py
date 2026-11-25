from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.comun import cargar_hdr
from src.comun import luminancia
from src.comun import compresion_log_global
from src.pregunta1 import RUTA_IMAGEN_P1
from src.pregunta1 import P_BAJO
from src.pregunta1 import P_ALTO
from src.pregunta1 import EPS_RELATIVO


CARPETA_SALIDA = Path("results/pregunta1/barrido_compresion")

# pares de percentiles (p_bajo, p_alto) para normalizar log(Y + eps)
# (0, 100) es lo mismo que usar min y max, como compresion_log de la capsula
LISTA_PERCENTILES = [
    (0, 100),
    (0.1, 99.9),
    (0.5, 99.5),
    (1, 99),
]

# eps relativo a max(Y); 1e-8 es casi log(Y) y se usa como referencia
LISTA_EPS = [1e-8, 1e-6, 1e-4]

# zonas para ver que se pierde al recortar (multiplos de 16)
ZONA_CLARA = ("roseton", 64, 224, 96, 256)
ZONA_OSCURA = ("arco izquierdo", 288, 416, 0, 128)


def medir_compresion(L):

    _, f0, f1, c0, c1 = ZONA_CLARA
    roseton = L[f0:f1, c0:c1]

    _, f0, f1, c0, c1 = ZONA_OSCURA
    oscura = L[f0:f1, c0:c1]

    medidas = {
        "en_0": 100 * np.mean(L == 0),
        "en_1": 100 * np.mean(L == 1),
        "promedio": np.mean(L),
        "std": np.std(L),
        # rango de salida que ocupa el 98 % central de los pixeles
        "rango_p1_p99": np.percentile(L, 99) - np.percentile(L, 1),
        "roseton_en_1": 100 * np.mean(roseton == 1),
        "oscura_en_0": 100 * np.mean(oscura == 0),
    }

    return medidas


def barrido_percentiles(Y, eps):

    resultados = []

    for p_bajo, p_alto in LISTA_PERCENTILES:

        L = compresion_log_global(Y, p_bajo, p_alto, eps)

        resultado = {
            "p_bajo": p_bajo,
            "p_alto": p_alto,
            "L": L,
            "medidas": medir_compresion(L),
        }

        resultados.append(resultado)

    return resultados


def barrido_eps(Y):

    resultados = []

    for eps_relativo in LISTA_EPS:

        eps = eps_relativo * np.max(Y)

        L = compresion_log_global(Y, P_BAJO, P_ALTO, eps)

        resultado = {
            "eps_relativo": eps_relativo,
            "eps": eps,
            "L": L,
        }

        resultados.append(resultado)

    return resultados


def guardar_tabla(
    Y,
    resultados_p,
    resultados_eps,
    carpeta_salida,
):

    lineas = []
    lineas.append("Barrido de la compresion log de la P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, Y entre {np.min(Y):.3e} y {np.max(Y):.3e}")
    lineas.append(f"  valores usados en la P1: percentiles {P_BAJO} y {P_ALTO}, eps = {EPS_RELATIVO:g} * max(Y)")
    lineas.append("")
    lineas.append(f"Percentiles (eps = {EPS_RELATIVO:g} * max(Y))")
    lineas.append("  p_bajo  p_alto   % en 0   % en 1   promedio   std     rango p1-p99   % roseton en 1   % arco oscuro en 0")

    for r in resultados_p:
        m = r["medidas"]
        lineas.append(f"  {r['p_bajo']:5g}  {r['p_alto']:6g}   {m['en_0']:5.2f}    {m['en_1']:5.2f}    {m['promedio']:.3f}     {m['std']:.3f}   {m['rango_p1_p99']:.3f}          {m['roseton_en_1']:6.2f}           {m['oscura_en_0']:6.2f}")

    lineas.append("")
    lineas.append(f"eps (percentiles {P_BAJO} y {P_ALTO}), comparado con eps = {LISTA_EPS[0]:g} * max(Y)")
    lineas.append("  (std de L - L_ref chica = es casi un desplazamiento uniforme, no cambia la estructura)")
    lineas.append("  eps relativo   eps          max |L - L_ref|   promedio de L - L_ref   std de L - L_ref   % con |L - L_ref| > 0.01")

    L_ref = resultados_eps[0]["L"]

    for r in resultados_eps:

        diferencia = r["L"] - L_ref

        maximo = np.max(np.abs(diferencia))
        promedio = np.mean(diferencia)
        desviacion = np.std(diferencia)
        cambian = 100 * np.mean(np.abs(diferencia) > 0.01)

        lineas.append(f"  {r['eps_relativo']:8g}       {r['eps']:.2e}     {maximo:.4f}            {promedio:+.4f}                 {desviacion:.4f}             {cambian:6.2f} %")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "barrido_compresion.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_percentiles(
    resultados_p,
    carpeta_salida,
):

    n = len(resultados_p)

    figura, axes = plt.subplots(
        4,
        n,
        figsize=(4.2 * n, 19),
        gridspec_kw={"height_ratios": [1.6, 1, 0.8, 0.7]},
    )

    for k in range(n):

        r = resultados_p[k]
        m = r["medidas"]
        L = r["L"]

        axes[0, k].imshow(L, cmap="gray", vmin=0, vmax=1)
        axes[0, k].set_title(f"percentiles {r['p_bajo']:g} y {r['p_alto']:g}\nen 0: {m['en_0']:.2f} %, en 1: {m['en_1']:.2f} %")

        nombre, f0, f1, c0, c1 = ZONA_CLARA
        axes[1, k].imshow(L[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1, k].set_title(f"{nombre}: {m['roseton_en_1']:.1f} % en 1")

        nombre, f0, f1, c0, c1 = ZONA_OSCURA
        axes[2, k].imshow(L[f0:f1, c0:c1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[2, k].set_title(f"{nombre}: {m['oscura_en_0']:.1f} % en 0")

        axes[3, k].hist(L.ravel(), bins=128, range=(0, 1), color="gray")
        axes[3, k].set_title(f"histograma, rango p1-p99 = {m['rango_p1_p99']:.3f}")
        axes[3, k].set_yticks([])

        for fila in range(3):
            axes[fila, k].axis("off")

    figura.suptitle("Barrido de percentiles de la compresion log (todo en escala [0, 1])")

    figura.tight_layout(rect=(0, 0, 1, 0.98))

    ruta_salida = carpeta_salida / "barrido_percentiles.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_eps(
    resultados_eps,
    carpeta_salida,
):

    n = len(resultados_eps)

    L_ref = resultados_eps[0]["L"]

    # misma escala para todos los mapas de diferencia
    lim = 0.05

    figura, axes = plt.subplots(
        2,
        n,
        figsize=(4.2 * n, 12),
    )

    for k in range(n):

        r = resultados_eps[k]

        axes[0, k].imshow(r["L"], cmap="gray", vmin=0, vmax=1)
        axes[0, k].set_title(f"eps = {r['eps_relativo']:g} * max(Y)")

        im = axes[1, k].imshow(r["L"] - L_ref, cmap="coolwarm", vmin=-lim, vmax=lim)
        axes[1, k].set_title(f"L - L(eps = {LISTA_EPS[0]:g}), escala +-{lim}")

    figura.colorbar(im, ax=axes[1, :].tolist(), fraction=0.02, pad=0.02)

    for axis in axes.ravel():
        axis.axis("off")

    figura.suptitle(f"Barrido de eps (percentiles {P_BAJO} y {P_ALTO})")

    ruta_salida = carpeta_salida / "barrido_eps.png"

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

    imagen_rgb = cargar_hdr(RUTA_IMAGEN_P1)

    Y = luminancia(imagen_rgb)

    eps = EPS_RELATIVO * np.max(Y)

    resultados_p = barrido_percentiles(Y, eps)
    resultados_eps = barrido_eps(Y)

    guardar_tabla(
        Y,
        resultados_p,
        resultados_eps,
        CARPETA_SALIDA,
    )

    graficar_percentiles(
        resultados_p,
        CARPETA_SALIDA,
    )

    graficar_eps(
        resultados_eps,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
