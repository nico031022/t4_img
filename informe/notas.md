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
