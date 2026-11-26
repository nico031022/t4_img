from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.pregunta1 import RUTA_IMAGEN_P1
from src.pregunta1 import N_ESCALAS
from src.pregunta1 import cargar_entrada_p1
from src.pregunta1 import piramide_laplaciana
from src.pregunta1 import starlet
from src.pregunta1 import expandir


CARPETA_SALIDA = Path("results/pregunta1/preguntas")

# desplazamientos horizontales (en pixeles) para la pregunta del desplazamiento
LISTA_DESPLAZAMIENTOS = [1, 2, 4, 8, 16, 32]

# pixeles que se descartan en cada borde al comparar, para que no influya el padding
# (el alcance acumulado de los filtros hasta la escala 5 es de ~62 pixeles en cada sentido
#  en la descomposicion, y la piramide suma otro tanto al expandir)
MARGEN = 128

# bins del espectro radial, entre 0 y 0.5 ciclos/pixel (Nyquist)
N_BINS = 64

# zona y capa para mostrar el efecto del desplazamiento de 1 pixel
ZONA = ("roseton", 64, 224, 96, 256)
CAPA_MOSTRAR = 3


def componentes_piramide(
    lista_detalles,
    residuo,
):

    # aporte de cada capa a la imagen: reconstruir solo con d_j (las demas en 0)
    # como la reconstruccion es lineal, eso es expandir d_j hasta el tamano de la imagen
    lista_componentes = []

    for j in range(len(lista_detalles) + 1):

        if j < len(lista_detalles):
            componente = lista_detalles[j]
        else:
            componente = residuo

        # subir nivel por nivel con la misma U de la reconstruccion
        for k in range(j - 1, -1, -1):
            alto = lista_detalles[k].shape[0]
            ancho = lista_detalles[k].shape[1]
            componente = expandir(componente, alto, ancho)

        lista_componentes.append(componente)

    return lista_componentes


def componentes_starlet(
    lista_capas,
    residuo,
):

    # en la starlet la reconstruccion es una suma, el aporte de cada capa es la capa misma
    lista_componentes = []

    for capa in lista_capas:
        lista_componentes.append(capa)

    lista_componentes.append(residuo)

    return lista_componentes


def espectro_radial(imagen):

    # 1. ventana de Hann para que los bordes no metan energia falsa en todas las frecuencias
    alto = imagen.shape[0]
    ancho = imagen.shape[1]
    ventana = np.outer(np.hanning(alto), np.hanning(ancho))

    F = np.fft.fft2(imagen * ventana)
    potencia = np.abs(F)**2

    # 2. frecuencia radial de cada coeficiente, en ciclos por pixel
    fy = np.fft.fftfreq(alto)
    fx = np.fft.fftfreq(ancho)
    FX, FY = np.meshgrid(fx, fy)
    f = np.sqrt(FX**2 + FY**2)

    # 3. promedio de la potencia en anillos de frecuencia (hasta Nyquist)
    bordes = np.linspace(0, 0.5, N_BINS + 1)
    centros = (bordes[:-1] + bordes[1:]) / 2

    promedio = np.zeros(N_BINS)

    for b in range(N_BINS):
        anillo = (f >= bordes[b]) & (f < bordes[b + 1])
        promedio[b] = np.mean(potencia[anillo])

    return centros, promedio, f, potencia


def fraccion_en_banda(
    imagen,
    j,
):

    # banda diadica nominal de la escala j: [0.5 / 2^j, 0.5 / 2^(j-1)] ciclos/pixel
    f_min = 0.5 / 2**j
    f_max = 0.5 / 2**(j - 1)

    _, _, f, potencia = espectro_radial(imagen)

    total = np.sum(potencia)
    en_banda = np.sum(potencia[(f >= f_min) & (f < f_max)])
    sobre_banda = np.sum(potencia[f >= f_max])
    bajo_banda = np.sum(potencia[f < f_min])

    resultado = {
        "en_banda": 100 * en_banda / total,
        "sobre_banda": 100 * sobre_banda / total,
        "bajo_banda": 100 * bajo_banda / total,
        # frecuencia promedio ponderada por la potencia
        "centroide": np.sum(f * potencia) / total,
    }

    return resultado


def cambio_por_desplazamiento(
    L,
    s,
):

    # imagen original recortada y la misma escena movida s pixeles a la izquierda:
    # L_mov(x) = L(x + s), las dos del mismo tamano
    ancho = L.shape[1]

    L_0 = L[:, 0:ancho - s]
    L_mov = L[:, s:ancho]

    d_0, r_0 = piramide_laplaciana(L_0, N_ESCALAS)
    d_mov, r_mov = piramide_laplaciana(L_mov, N_ESCALAS)

    w_0, rs_0 = starlet(L_0, N_ESCALAS)
    w_mov, rs_mov = starlet(L_mov, N_ESCALAS)

    comp_p_0 = componentes_piramide(d_0, r_0)
    comp_p_mov = componentes_piramide(d_mov, r_mov)

    comp_s_0 = componentes_starlet(w_0, rs_0)
    comp_s_mov = componentes_starlet(w_mov, rs_mov)

    # si la representacion no depende de la posicion: comp_mov(x) = comp_0(x + s)
    # se compara solo el interior (sin MARGEN pixeles en cada borde)
    ancho_comun = ancho - 2 * s

    filas = slice(MARGEN, L.shape[0] - MARGEN)
    cols_mov = slice(MARGEN, ancho_comun - MARGEN)
    cols_0 = slice(MARGEN + s, ancho_comun - MARGEN + s)

    cambio_piramide = []
    cambio_starlet = []

    for j in range(N_ESCALAS + 1):

        a = comp_p_mov[j][filas, cols_mov]
        b = comp_p_0[j][filas, cols_0]
        cambio_piramide.append(100 * np.linalg.norm(a - b) / np.linalg.norm(b))

        a = comp_s_mov[j][filas, cols_mov]
        b = comp_s_0[j][filas, cols_0]
        cambio_starlet.append(100 * np.linalg.norm(a - b) / np.linalg.norm(b))

    resultado = {
        "s": s,
        "cambio_piramide": cambio_piramide,
        "cambio_starlet": cambio_starlet,
        "comp_p_0": comp_p_0,
        "comp_p_mov": comp_p_mov,
        "comp_s_0": comp_s_0,
        "comp_s_mov": comp_s_mov,
    }

    return resultado


def guardar_tabla(
    L,
    lista_detalles,
    comp_piramide,
    comp_starlet,
    bandas_piramide,
    bandas_starlet,
    resultados_mov,
    carpeta_salida,
):

    lineas = []
    lineas.append("Apoyo de las preguntas guiadas de la P1")
    lineas.append(f"  imagen: {RUTA_IMAGEN_P1}, {L.shape[0]} x {L.shape[1]}, {N_ESCALAS} escalas de detalle + residuo")
    lineas.append("  componente de la capa j = su aporte a la imagen reconstruida")
    lineas.append("  (piramide: d_j expandida j-1 veces con U; starlet: w_j)")

    suma_p = sum(comp_piramide)
    suma_s = sum(comp_starlet)
    lineas.append(f"  suma de los componentes - L: piramide {np.max(np.abs(suma_p - L)):.2e}, starlet {np.max(np.abs(suma_s - L)):.2e}")

    lineas.append("")
    lineas.append("1. Tamano y redundancia")
    total = 0
    for j in range(N_ESCALAS):
        d = lista_detalles[j]
        total = total + d.size
        lineas.append(f"  d_{j + 1}: {d.shape[0]} x {d.shape[1]} (1 coeficiente = {2**j} x {2**j} pixeles)   w_{j + 1}: {L.shape[0]} x {L.shape[1]}")
    lineas.append(f"  coeficientes / pixeles: piramide {(total + comp_piramide[-1].size // 4**N_ESCALAS) / L.size:.3f}, starlet {N_ESCALAS + 1:.3f}")

    lineas.append("")
    lineas.append("2. Bandas de frecuencia de cada componente (potencia con ventana de Hann)")
    lineas.append("   banda nominal de la escala j: [0.5/2^j, 0.5/2^(j-1)] ciclos/pixel")
    lineas.append("   capa   banda nominal        std piramide  std starlet  |  % en banda (pir / sta)  % sobre (pir / sta)  % bajo (pir / sta)  centroide (pir / sta)")

    for j in range(N_ESCALAS):

        bp = bandas_piramide[j]
        bs = bandas_starlet[j]

        f_min = 0.5 / 2**(j + 1)
        f_max = 0.5 / 2**j

        lineas.append(f"   {j + 1}      [{f_min:.4f}, {f_max:.4f}]   {np.std(comp_piramide[j]):.4f}        {np.std(comp_starlet[j]):.4f}       |  {bp['en_banda']:5.1f} / {bs['en_banda']:5.1f}          {bp['sobre_banda']:5.1f} / {bs['sobre_banda']:5.1f}        {bp['bajo_banda']:5.1f} / {bs['bajo_banda']:5.1f}       {bp['centroide']:.4f} / {bs['centroide']:.4f}")

    # potencia lejos de la banda (0.15 a 0.45 ciclos/pixel) para las capas 3 a 5
    lineas.append("")
    lineas.append("   lejos de la banda (0.15 a 0.45 ciclos/pixel), capas 3 a 5:")

    for j in range(2, N_ESCALAS):

        f, promedio_p, _, _ = espectro_radial(comp_piramide[j])
        _, promedio_s, _, _ = espectro_radial(comp_starlet[j])

        lejos = (f >= 0.15) & (f <= 0.45)

        ordenes = np.log10(np.max(promedio_p) / np.max(promedio_p[lejos]))
        razon = np.median(promedio_p[lejos] / promedio_s[lejos])

        lineas.append(f"   capa {j + 1}: maximo lejos de la banda {ordenes:.1f} ordenes de magnitud bajo el pico (piramide), potencia piramide / starlet (mediana) {razon:.1f}")

    lineas.append("")
    lineas.append("3. Desplazamiento horizontal de s pixeles")
    lineas.append(f"   % de cambio de cada componente despues de alinear: 100 * ||comp_mov(x) - comp_0(x + s)|| / ||comp_0||, sin {MARGEN} pixeles de borde")
    lineas.append("   (0 % = la componente solo se desplaza, no cambia)")

    encabezado = "   s      " + "  ".join(f"pir {j + 1}" for j in range(N_ESCALAS)) + "  pir res   |  " + "  ".join(f"sta {j + 1}" for j in range(N_ESCALAS)) + "  sta res"
    lineas.append(encabezado)

    for r in resultados_mov:
        texto_p = "  ".join(f"{c:5.1f}" for c in r["cambio_piramide"])
        texto_s = "  ".join(f"{c:5.1f}" for c in r["cambio_starlet"])
        lineas.append(f"   {r['s']:3d}    {texto_p}      |  {texto_s}")

    print("")
    for linea in lineas:
        print(linea)

    ruta_salida = carpeta_salida / "preguntas.txt"

    with open(ruta_salida, "w") as archivo:
        for linea in lineas:
            archivo.write(linea + "\n")

    print(f"Guardado: {ruta_salida}")


def graficar_espectros(
    comp_piramide,
    comp_starlet,
    carpeta_salida,
):

    colores = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

    figura, axis = plt.subplots(
        1,
        1,
        figsize=(10, 6),
    )

    for j in range(N_ESCALAS):

        centros, promedio_p, _, _ = espectro_radial(comp_piramide[j])
        _, promedio_s, _, _ = espectro_radial(comp_starlet[j])

        axis.plot(centros, promedio_p, "-", color=colores[j], label=f"piramide j = {j + 1}")
        axis.plot(centros, promedio_s, "--", color=colores[j], label=f"starlet j = {j + 1}")

        # bordes de la banda nominal
        axis.axvline(0.5 / 2**(j + 1), color=colores[j], lw=0.6, linestyle=":")

    axis.set_yscale("log")
    axis.set_xlim(0, 0.5)
    axis.set_xlabel("frecuencia radial (ciclos/pixel)")
    axis.set_ylabel("potencia promedio en el anillo")
    axis.set_title("Espectro radial del aporte de cada capa (lineas punteadas: 0.5/2^j)")
    axis.grid(alpha=0.3, which="both")
    axis.legend(fontsize=8, ncol=2)

    figura.tight_layout()

    ruta_salida = carpeta_salida / "preguntas_espectros.png"

    figura.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figura)

    print(f"Guardado: {ruta_salida}")


def graficar_desplazamiento(
    resultados_mov,
    carpeta_salida,
):

    colores = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:gray"]

    desplazamientos = [r["s"] for r in resultados_mov]

    figura = plt.figure(figsize=(18, 10))

    # 1. curvas de cambio vs desplazamiento
    axis = figura.add_subplot(2, 3, (1, 4))

    for j in range(N_ESCALAS + 1):

        if j < N_ESCALAS:
            nombre = f"j = {j + 1}"
        else:
            nombre = "residuo"

        axis.plot(desplazamientos, [r["cambio_piramide"][j] for r in resultados_mov], "o-", color=colores[j], label=f"piramide {nombre}")
        axis.plot(desplazamientos, [r["cambio_starlet"][j] for r in resultados_mov], "s--", color=colores[j], label=f"starlet {nombre}")

    axis.set_xscale("log", base=2)
    axis.set_xticks(desplazamientos)
    axis.set_xticklabels([str(s) for s in desplazamientos])
    axis.set_xlabel("desplazamiento s (pixeles)")
    axis.set_ylabel("% de cambio despues de alinear")
    axis.set_title(f"Cambio de cada componente al desplazar la imagen (sin {MARGEN} px de borde)")
    axis.grid(alpha=0.3, which="both")
    axis.legend(fontsize=7, ncol=2)

    # 2. ejemplo con s = 1: la componente de la capa CAPA_MOSTRAR antes y despues
    r = resultados_mov[0]
    s = r["s"]
    j = CAPA_MOSTRAR - 1

    nombre, f0, f1, c0, c1 = ZONA

    original_p = r["comp_p_0"][j][f0:f1, c0 + s:c1 + s]
    original_s = r["comp_s_0"][j][f0:f1, c0 + s:c1 + s]

    # diferencia entre la componente de la imagen desplazada (alineada) y la original
    diferencia_p = r["comp_p_mov"][j][f0:f1, c0:c1] - original_p
    diferencia_s = r["comp_s_mov"][j][f0:f1, c0:c1] - original_s

    lim = np.percentile(np.abs(np.concatenate([original_p.ravel(), original_s.ravel()])), 99.5)
    lim_dif = np.max(np.abs(diferencia_p))

    paneles = [
        (2, f"piramide capa {CAPA_MOSTRAR}, original (+-{lim:.3f})", original_p, lim),
        (3, f"piramide: desplazada {s} px (alineada) - original\n(+-{lim_dif:.3f})", diferencia_p, lim_dif),
        (5, f"starlet capa {CAPA_MOSTRAR}, original (+-{lim:.3f})", original_s, lim),
        (6, f"starlet: desplazada {s} px (alineada) - original\n(+-{lim_dif:.3f}, max |dif| = {np.max(np.abs(diferencia_s)):.1e})", diferencia_s, lim_dif),
    ]

    for posicion, titulo, datos, limite in paneles:
        axis = figura.add_subplot(2, 3, posicion)
        axis.imshow(datos, cmap="gray", vmin=-limite, vmax=limite, interpolation="nearest")
        axis.set_title(titulo, fontsize=10)
        axis.axis("off")

    figura.suptitle(f"Desplazamiento de la imagen: zoom {nombre} (filas [{f0}, {f1}), columnas [{c0}, {c1})), capa {CAPA_MOSTRAR}, s = {s}")

    figura.tight_layout(rect=(0, 0, 1, 0.96))

    ruta_salida = carpeta_salida / "preguntas_desplazamiento.png"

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

    # 1. aporte de cada capa a la imagen
    comp_piramide = componentes_piramide(lista_detalles, residuo_piramide)
    comp_starlet = componentes_starlet(lista_capas, residuo_starlet)

    # 2. bandas de frecuencia
    bandas_piramide = []
    bandas_starlet = []

    for j in range(N_ESCALAS):
        bandas_piramide.append(fraccion_en_banda(comp_piramide[j], j + 1))
        bandas_starlet.append(fraccion_en_banda(comp_starlet[j], j + 1))

    # 3. desplazamientos
    resultados_mov = []

    for s in LISTA_DESPLAZAMIENTOS:
        resultados_mov.append(cambio_por_desplazamiento(L, s))

    guardar_tabla(
        L,
        lista_detalles,
        comp_piramide,
        comp_starlet,
        bandas_piramide,
        bandas_starlet,
        resultados_mov,
        CARPETA_SALIDA,
    )

    graficar_espectros(
        comp_piramide,
        comp_starlet,
        CARPETA_SALIDA,
    )

    graficar_desplazamiento(
        resultados_mov,
        CARPETA_SALIDA,
    )


if __name__ == "__main__":
    main()
