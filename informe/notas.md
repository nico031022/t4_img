# Notas T4

Notas que voy escribiendo durante la tarea: lo que se observa en cada experimento y por qué se eligió cada parámetro.

## P1: pirámide Laplaciana y starlet

### Decisiones (y de dónde salen)

- **Imagen:** `memorial.hdr` (768 × 512). 768 y 512 son múltiplos de 32 = 2^5, así que las 5 reducciones de la pirámide dan tamaños enteros sin filas o columnas impares (residuo de 24 × 16). Además tiene estructuras de muchos tamaños (rosetón, vitrales, vigas del techo, escalones).
- **Luminancia:** Y = 0.177 R + 0.813 G + 0.011 B, la fila Y de la matriz RGB → XYZ de la clase 4 (es la misma que usa la cápsula de HDR en `luminancia`).
- **Compresión global:** logarítmica (clase 20, `compresion_log` de la cápsula). En vez de normalizar con el mínimo y el máximo se usan los percentiles 0.1 y 99.9 y después se recorta a [0, 1]. Con min y max la escala la definen unos pocos píxeles: el máximo (227) está 0.75 décadas sobre el percentil 99.9 (40) y la imagen queda más oscura y con menos contraste. Se recorta solo el 0.1 % de cada lado. eps = 1e-6 · max(Y), relativo para que no dependa de la escala de radiancia del archivo.
- **Número de escalas:** 5 escalas de detalle + residuo. El enunciado dice "tres escalas" en la introducción y en las fórmulas (j = 1, 2, 3), pero en la implementación y en el experimento 1 pide "cinco niveles", "cinco escalas" y "las cinco capas". Se dejó como parámetro (`N_ESCALAS`).
- **Filtro:** B3-spline [1, 4, 6, 4, 1]/16 en las dos representaciones. Para la starlet lo pide el enunciado. Para la pirámide la clase 19 sugiere un gaussiano con σ = 1, y B3 tiene varianza exactamente 1 (2·(1·4 + 4·1)/16 = 1). Usar el mismo filtro hace que la capa j de las dos representaciones cubra más o menos la misma banda de frecuencias, así la comparación es más justa.
- **U (interpolación de la pirámide):** insertar ceros (agrandar al doble) y filtrar con 4·B3 (2 por eje), el EXPAND de Burt y Adelson. El factor 4 compensa que solo 1 de cada 4 píxeles tiene valor: una imagen constante sigue constante. Es la misma U en la descomposición y en la reconstrucción.
- **Bordes:** reflejo sin repetir el píxel del borde (`np.pad(..., mode="reflect")`, igual al `mode="mirror"` de la cápsula). En la escala 5 de la starlet el filtro mide 65, el padding es de 32 píxeles y la imagen es mucho más grande, así que no hay problema.
- **Convolución:** implementada en `convolucion_1d` con un loop por coeficiente (se saltan los huecos, que valen 0). Se comparó con `cv2.sepFilter2D` con `BORDER_REFLECT_101`: diferencia máxima ~3e-16.

### test_p1_luminancia

- Y va de 6.2e-4 a 227 (366 000 : 1). Entre los percentiles 0.1 y 99.9 hay 4.56 décadas.
- En escala lineal solo se ve el rosetón y los vitrales; con la compresión log se ve toda la escena. L queda con promedio 0.30.
- El canal B tiene 45 píxeles en 0 pero Y no tiene ceros (G nunca es 0).

### test_p1_reconstruccion

- Tamaños de la pirámide: 768×512, 384×256, 192×128, 96×64, 48×32 y residuo 24×16. Total 524 160 coeficientes = 1.333 veces los píxeles (≈ 4/3). La starlet tiene 6 capas de 768×512 = 6 veces los píxeles.
- RMSE de reconstrucción: 6.2e-19 (pirámide) y 1.5e-17 (starlet). Error máximo 6.2e-17 y 2.2e-16, del orden del epsilon de float64 (2.2e-16). En aritmética exacta las dos son perfectas: la pirámide porque d_j se define con la misma U que se usa al reconstruir, y la starlet porque la suma de las capas es telescópica. Lo que queda es redondeo de punto flotante.
- El error de la starlet es un poco mayor y se concentra en los bordes brillantes: se suman 6 imágenes y el redondeo se acumula, y es proporcional al valor de los píxeles. En la pirámide cada nivel hace una sola suma d_j + U(c_j).
- Con un recorte impar de 767×511 la pirámide también reconstruye (RMSE 6.2e-19), así que `expandir` funciona con cualquier tamaño.

### test_p1_capas

- Escala de visualización: la capa j de las dos representaciones usa el mismo rango [-lim_j, lim_j], con lim_j = percentil 99.5 de |coef| de ambas juntas (como la cápsula). Los residuos se muestran en [0, 1]. Así lo que cambia entre una fila y otra es la representación y no la escala.
- Las dos separan las mismas estructuras en la misma capa j: j = 1 bordes finos (rayos y nervios del rosetón, plomos de los vitrales, bordes de los escalones), j = 2–3 ornamentos del rosetón, nervios y vigas, j = 4–5 formas grandes (el rosetón como una mancha, las ventanas), y el residuo es la iluminación (rosetón y ventanas claros, esquinas oscuras). Los dos residuos tienen promedio ≈ 0.30, el mismo de L.
- Las capas de la pirámide tienen más energía que las de la starlet en la misma escala: std(d_j)/std(w_j) entre 1.29 (j = 1) y 1.43 (j = 5), y max|d_j| también es mayor. En la pirámide la aproximación U(c_j) pasa por reducir y expandir, que es un pasa bajos más fuerte que h_j solo, así que d_j se queda con parte de la banda siguiente. Además B3 no es un pasa bajos ideal: al tomar 1 de cada 2 píxeles queda algo de aliasing que también termina en d_j.
- Tamaños (`piramide_mosaico.png`): cada capa de la pirámide tiene 1/4 de los coeficientes de la anterior; la starlet tiene todas sus capas de 768 × 512.
- Zoom del rosetón (`zoom_capas.png`, filas 64–224, columnas 96–256): desde d_3 un coeficiente de la pirámide cubre 4 × 4 píxeles (16 × 16 en d_5) y los rayos y anillos se ven como bloques; la posición de una estructura solo se conoce con la resolución de la grilla de ese nivel. En la starlet cada capa tiene la resolución de la imagen y los anillos quedan centrados justo sobre el rosetón en todas las escalas (la "correlación espacial más directa" de la clase 19).
- Alrededor del rosetón aparecen anillos claros y oscuros en las escalas 3–5 de las dos representaciones: es la respuesta de un pasa banda (diferencia de dos pasa bajos) a un borde fuerte. Son los mismos anillos que después pueden aparecer como halos al cambiar la ganancia de esas capas.

### test_p1_umbral

- α = 0.05, 0.1, 0.2 y 0.4, los mismos para las dos representaciones (el enunciado pide al menos dos comunes). Con 0.05 se conserva ~40–58 % de cada capa y con 0.4 ~1 %, así se ve desde un umbral suave hasta uno extremo. El residuo no se toca. Se conserva |d| > T_j y los que quedan no cambian de valor (umbral duro).
- El % conservado por capa es parecido en las dos (tabla en `umbral.txt` y `umbral_porcentajes.png`); de todos los coeficientes de detalle quedan 42.7 / 22.1 / 6.5 / 0.9 % en la pirámide y 46.4 / 23.6 / 6.2 / 0.8 % en la starlet. En número absoluto es muy distinto: con α = 0.2 la pirámide guarda 34 152 coeficientes (0.087 veces los píxeles, contando el residuo) y la starlet 514 121 (1.31 veces, solo su residuo ya son 393 216).
- RMSE con L: 0.0088 / 0.0222 / 0.0479 / 0.0705 (pirámide) y 0.0098 / 0.0235 / 0.0472 / 0.0654 (starlet). Muy parecidos; la starlet queda un poco mejor con α grande, pero usando muchísimos más coeficientes.
- Qué desaparece primero: T_j es relativo al máximo de cada capa, y ese máximo lo ponen los bordes más fuertes de la imagen (rosetón y vitrales). Por eso en todas las escalas se van primero las estructuras de bajo contraste: con α = 0.1 ya se pierde la textura de los medallones, del friso y de los escalones; con α = 0.2 desaparecen la baranda y gran parte de las columnas; con α = 0.4 solo quedan el contorno del rosetón y los vitrales sobre el residuo (la iluminación).
- Los valores reconstruidos se salen un poco de [0, 1] (hasta [-0.045, 1.030]); en las figuras se muestran con escala fija [0, 1].
- Artefactos distintos (`umbral_zoom.png`, α = 0.2 y 0.4):
  - Pirámide: manchas suaves y difusas al lado de los arcos y escalones, puntos sueltos alrededor del rosetón y, con α = 0.4, el borde del rosetón queda dentado. La máscara del umbral se aplica en la grilla reducida y después `expandir` (inserción de ceros + 4·B3) se aplica j − 1 veces al reconstruir, así que cada coeficiente aislado que sobrevive se convierte en una campana B3 de tamaño ~2^j: los cortes de la máscara quedan suavizados pero pegados a la grilla. Además, al quitar d_j ya no se cancela el aliasing que dejó la reducción de c_j, y aparecen los bordes dentados.
  - Starlet: aspecto en terrazas (posterizado): zonas planas con saltos bruscos, anillos concéntricos con borde marcado alrededor del rosetón, arcos y escalones como placas planas, y un halo suave alrededor del rosetón con α = 0.4. Todas las capas están a resolución completa y `reconstruir_starlet` es solo una suma, sin filtrar después, así que el borde de la máscara (donde |w_j| cruza T_j) aparece directamente como un escalón en la imagen. No hay patrón de grilla porque no hay reducción.

### test_p1_ganancias

- Configuraciones (mismo criterio en las dos: subir solo las escalas que se quieren enfatizar, el resto en 1, residuo sin cambios):
  - finas: g = [2, 1.5, 1, 1, 1]
  - gruesas: g = [1, 1, 1.5, 2, 2]
  Se probaron también [3, 2, 1, 1, 1] y [1, 1, 2, 3, 3], pero sacaban de [0, 1] el 3–10 % de los píxeles. Con las elegidas sale el 1–6 %.
- Se reconstruye sin recortar y solo al mostrar se usa la escala [0, 1]; en `ganancias.txt` está el % de píxeles fuera de rango. Finas: 1.29 % bajo 0 y 0.36 % sobre 1 (pirámide), 0.87 % y 0.28 % (starlet). Gruesas: 4.43 % y 1.30 % (pirámide), 3.87 % y 1.14 % (starlet).
- Escalas finas: se marcan los rayos y nervios del rosetón, los plomos y figuras de los vitrales, los medallones, los bordes de los escalones y la baranda. También sube el grano del fondo de la cúpula (textura y ruido de las escalas 1–2). En el perfil de la fila 140 cada borde gana un pequeño sobrepaso a cada lado (el interior del rosetón pasa de ~0.9 a ~1.0–1.1 y los rayos bajan más). El contraste global casi no cambia (std 0.157 / 0.153, contra 0.142 de L).
- Escalas gruesas: cambia el contraste entre zonas grandes. El rosetón y los vitrales completos quedan mucho más claros (saturan sobre 1) y su entorno se oscurece. Aparece un halo oscuro alrededor de cada objeto brillante: en el perfil, el anillo junto al rosetón baja de ~0.30 a ~0.15–0.20 en las columnas 100–130 y 235–260. Los arcos y el anillo de la cúpula se ven con más "volumen", y los rayos del rosetón casi se pierden porque el interior se satura. std sube a 0.186 / 0.180.
- Pirámide vs starlet:
  - Con las mismas ganancias la pirámide cambia más la imagen (RMSE con L 0.034 vs 0.028 en finas, 0.057 vs 0.052 en gruesas, y más píxeles fuera de rango). Coincide con test_p1_capas: d_j tiene 1.3–1.4 veces la std de w_j, así que la misma g_j amplifica más.
  - En finas la diferencia es chica (promedio de |dif| 0.005) y está en los bordes finos.
  - En gruesas la diferencia es mayor (promedio 0.012, máximo 0.16). El halo de la pirámide es más ancho y difuso, y en `ganancias_zoom.png` la diferencia alrededor del rosetón tiene lóbulos periódicos y manchas: d_4 y d_5 son de 96×64 y 48×32 y al reconstruir pasan por `expandir` 3 y 4 veces, así que lo que se amplifica en esas capas queda con la forma de la grilla gruesa. La starlet amplifica capas a resolución completa: su halo sigue la forma del rosetón y se ve más nítido (por ejemplo el centro oscuro del rosetón, columna ~180, baja a ~0.18 en la starlet y a ~0.38 en la pirámide).
