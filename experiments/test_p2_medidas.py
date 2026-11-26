from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cv2

from src.pregunta2 import LISTA_IMAGENES_P2
from src.pregunta2 import ZONAS_P2
from src.pregunta2 import UMBRAL_S_TONO
from src.pregunta2 import cargar_entrada_p2
from src.pregunta2 import a_pantalla
from src.pregunta2 import rgb_a_hsv
from src.pregunta2 import hsv_a_rgb
from src.pregunta2 import diferencia_tono
from experiments.test_p2_imagenes import vista_log


CARPETA_SALIDA = Path("results/pregunta2/medidas")

# colores conocidos para revisar las formulas: (nombre, R, G, B, H esperado, S esperado)
COLORES_PRUEBA = [
    ("rojo", 1.0, 0.0, 0.0, 0, 1),
    ("amarillo", 1.0, 1.0, 0.0, 60, 1),
    ("verde", 0.0, 1.0, 0.0, 120, 1),
    ("cian", 0.0, 1.0, 1.0, 180, 1),
    ("azul", 0.0, 0.0, 1.0, 240, 1),
    ("magenta", 1.0, 0.0, 1.0, 300, 1),
    ("gris", 0.5, 0.5, 0.5, 0, 0),
    ("rojo claro", 1.0, 0.5, 0.5, 0, 0.5),
]

# rangos de S para ver cuanto cambia el tono al guardar en 8 bits
BORDES_S = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0001]


def revisar_formulas():

    lineas = []
    lineas.append("1. Formulas HSV (clase 4)")
    lineas.append("  color         R    G    B     H      S     (esperado H, S)")

    for nombre, R, G, B, H_esperado, S_esperado in COLORES_PRUEBA:

        rgb = np.array([[[R, G, B]]])
        H, S, V = rgb_a_hsv(rgb)

        lineas.append(f"  {nombre:12s}  {R:.1f}  {G:.1f}  {B:.1f}   {H[0, 0]:5.1f}  {S[0, 0]:.2f}   ({H_esperado}, {S_esperado})")

    # comparar con opencv en colores al azar (opencv con float32 da H en grados)
    rng = np.random.default_rng(0)
    rgb = rng.random((200, 200, 3))

    H, S, V = rgb_a_hsv(rgb)

    hsv_cv = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2HSV)

    dif_H = np.max(diferencia_tono(H, hsv_cv[:, :, 0]))
    dif_S = np.max(np.abs(S - hsv_cv[:, :, 1]))
    dif_V = np.max(np.abs(V - hsv_cv[:, :, 2]))

    lineas.append(f"  vs cv2.cvtColor (40000 colores al azar, float32): dif. max H {dif_H:.1e} grados, S {dif_S:.1e}, V {dif_V:.1e}")

    # ida y vuelta RGB -> HSV -> RGB
    rgb_vuelta = hsv_a_rgb(H, S, V)

    lineas.append(f"  ida y vuelta RGB -> HSV -> RGB: dif. max {np.max(np.abs(rgb_vuelta - rgb)):.1e}")

    return lineas


def revisar_escala(E):

    # S y H dependen solo de las razones entre canales: multiplicar por una constante no los cambia
    H1, S1, _ = rgb_a_hsv(E)
    H2, S2, _ = rgb_a_hsv(7 * E)

    texto = f"  E vs 7 E: dif. max H {np.max(diferencia_tono(H1, H2)):.1e} grados, S {np.max(np.abs(S1 - S2)):.1e}"

    return texto


def cambio_por_8_bits(rgb_lineal):

    # se guarda la imagen como se mostraria (gamma 2.2 y 8 bits) y se vuelve a lineal
    pantalla = a_pantalla(rgb_lineal)
    pantalla_8 = np.round(pantalla * 255) / 255
    lineal_8 = pantalla_8**2.2

    H_antes, S_antes, _ = rgb_a_hsv(np.clip(rgb_lineal, 0, 1))
    H_despues, _, _ = rgb_a_hsv(lineal_8)

    cambio = diferencia_tono(H_antes, H_despues)

    filas = []

    for b in range(len(BORDES_S) - 1):

        en_rango = (S_antes >= BORDES_S[b]) & (S_antes < BORDES_S[b + 1])

        if np.any(en_rango):
            promedio = np.mean(cambio[en_rango])
        else:
            promedio = np.nan

        filas.append((BORDES_S[b], min(BORDES_S[b + 1], 1), 100 * np.mean(en_rango), promedio))

    return filas


def medir_imagen(
    nombre,
    ruta,
):

    E, Y = cargar_entrada_p2(ruta)

    H, S, V = rgb_a_hsv(E)

    lineas = []
    lineas.append(f"{nombre}:")
    lineas.append(revisar_escala(E))
    lineas.append(f"  S promedio del HDR original: {np.mean(S):.3f}, mediana {np.median(S):.3f}")
    lineas.append(f"  pixeles con S > {UMBRAL_S_TONO} (se usan para el cambio de tono): {100 * np.mean(S > UMBRAL_S_TONO):.1f} %")

    for zona, (f0, f1, c0, c1) in ZONAS_P2[nombre].items():
        lineas.append(f"  zona {zona}: S promedio {np.mean(S[f0:f1, c0:c1]):.3f}")

    # cuanto cambia el tono al guardar en 8 bits la vista log global (beta = 1)
    filas = cambio_por_8_bits(vista_log(E, Y))

    lineas.append("  cambio de tono al guardar la vista log global en 8 bits (gamma 2.2), segun S:")
    lineas.append("    S              % pixeles   cambio de tono promedio (grados)")

    for s0, s1, porcentaje, promedio in filas:
        lineas.append(f"    [{s0:.2f}, {s1:.2f})   {porcentaje:6.1f}      {promedio:6.2f}")

    datos = {
        "nombre": nombre,
        "E": E,
        "H": H,
        "S": S,
        "filas_8_bits": filas,
    }

    return datos, lineas


def graficar(
    lista_datos,
    carpeta_salida,
):

    n = len(lista_datos)

    figura, axes = plt.subplots(
        n,
        3,
        figsize=(17, 6 * n),
        gridspec_kw={"width_ratios": [1, 1, 1.1]},
    )

    for k in range(n):

        d = lista_datos[k]

        im = axes[k, 0].imshow(d["S"], cmap="gray", vmin=0, vmax=1)
        axes[k, 0].set_title(f"{d['nombre']}: S del HDR original")
        figura.colorbar(im, ax=axes[k, 0], fraction=0.046, pad=0.04)

        # el tono solo se muestra donde hay color (S > umbral), el resto en negro
        H_mostrar = np.ma.masked_where(d["S"] <= UMBRAL_S_TONO, d["H"])
        axes[k, 1].set_facecolor("black")
        im = axes[k, 1].imshow(H_mostrar, cmap="hsv", vmin=0, vmax=360)
        axes[k, 1].set_title(f"H (grados), solo pixeles con S > {UMBRAL_S_TONO}")
        figura.colorbar(im, ax=axes[k, 1], fraction=0.046, pad=0.04)

        centros = [f"[{s0:.2f}, {s1:.2f})" for s0, s1, _, _ in d["filas_8_bits"]]
        promedios = [p for _, _, _, p in d["filas_8_bits"]]

        axes[k, 2].bar(centros, promedios, color="gray")
        axes[k, 2].set_yscale("log")
        axes[k, 2].set_xlabel("S del pixel")
        axes[k, 2].set_ylabel("cambio de tono promedio (grados)")
        axes[k, 2].set_title("Cambio de tono al guardar en 8 bits")
        axes[k, 2].tick_params(axis="x", labelsize=8)
        axes[k, 2].grid(alpha=0.3, axis="y", which="both")

        axes[k, 0].axis("off")
        axes[k, 1].axis("off")

    figura.suptitle("Medidas de color en HSV (formulas de la clase 4), calculadas en RGB lineal")

    figura.tight_layout(rect=(0, 0, 1, 0.97))

    ruta_salida = carpeta_salida / "medidas.png"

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

    lineas = []
    lineas.append("Medidas de color de la P2")
    lineas.append("  saturacion: S de HSV promedio, cambio de tono: diferencia de H (angulo) promedio")
    lineas.append(f"  el cambio de tono solo usa pixeles con S > {UMBRAL_S_TONO} en las dos imagenes")
    lineas.append("")
    lineas.extend(revisar_formulas())
    lineas.append("")
    lineas.append("2. Imagenes")

    lista_datos = []

    for nombre, ruta in LISTA_IMAGENES_P2:

        datos, lineas_imagen = medir_imagen(nombre, ruta)

        lineas.append("")
        lineas.extend(lineas_imagen)

        lista_datos.append(datos)

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = CARPETA_SALIDA / "medidas.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")

    graficar(
        lista_datos,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
