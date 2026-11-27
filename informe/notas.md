# Notas T4

Notas que voy escribiendo durante la tarea: lo que se observa en cada experimento y por qué se eligió cada parámetro.

## P1: pirámide Laplaciana y starlet

### Decisiones (y de dónde salen)

- **Imagen:** `memorial.hdr` (768 × 512). 768 y 512 son múltiplos de 32 = 2^5, así que las 5 reducciones de la pirámide dan tamaños enteros sin filas o columnas impares (residuo de 24 × 16). Además tiene estructuras de muchos tamaños (rosetón, vitrales, vigas del techo, escalones).
- **Luminancia:** Y = 0.177 R + 0.813 G + 0.011 B, la fila Y de la matriz RGB → XYZ de la clase 4 (es la misma que usa la cápsula de HDR en `luminancia`).
- **Compresión global:** logarítmica (clase 20, `compresion_log` de la cápsula), normalizada con los percentiles 0.1 y 99.9 y recortada a [0, 1]. Los percentiles y eps salen de `test_p1_barrido_compresion` (ver más abajo): 0.1/99.9 es el único par probado que no satura el rosetón y casi no deja negro el arco oscuro, y aun así usa más rango que min/max. eps = 1e-6 · max(Y), relativo para que no dependa de la escala de radiancia del archivo; el barrido muestra que entre 1e-8 y 1e-6 el resultado casi no cambia.
- **Número de escalas:** 5 escalas de detalle + residuo. El enunciado dice "tres escalas" en la introducción y en las fórmulas (j = 1, 2, 3), pero en la implementación y en el experimento 1 pide "cinco niveles", "cinco escalas" y "las cinco capas". Se dejó como parámetro (`N_ESCALAS`).
- **Filtro:** B3-spline [1, 4, 6, 4, 1]/16 en las dos representaciones. Para la starlet lo pide el enunciado. Para la pirámide la clase 19 sugiere un gaussiano con σ = 1, y B3 tiene varianza exactamente 1 (2·(1·4 + 4·1)/16 = 1). Usar el mismo filtro hace que la capa j de las dos representaciones cubra más o menos la misma banda de frecuencias, así la comparación es más justa.
- **U (interpolación de la pirámide):** insertar ceros (agrandar al doble) y filtrar con 4·B3 (2 por eje), el EXPAND de Burt y Adelson. El factor 4 compensa que solo 1 de cada 4 píxeles tiene valor: una imagen constante sigue constante. Es la misma U en la descomposición y en la reconstrucción.
- **Bordes:** reflejo sin repetir el píxel del borde (`np.pad(..., mode="reflect")`, igual al `mode="mirror"` de la cápsula). En la escala 5 de la starlet el filtro mide 65, el padding es de 32 píxeles y la imagen es mucho más grande, así que no hay problema.
- **Convolución:** implementada en `convolucion_1d` con un loop por coeficiente (se saltan los huecos, que valen 0). `test_p1_reconstruccion` la compara con `cv2.sepFilter2D` con `BORDER_REFLECT_101` para los 5 filtros a trous: diferencia máxima 3.3e-16. También revisa que `expandir` deja igual una imagen constante (diferencia 5.6e-17, tamaño par e impar).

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
- Las capas de la pirámide tienen más energía que las de la starlet en la misma escala: std(d_j)/std(w_j) entre 1.29 (j = 1) y 1.43 (j = 5), y max|d_j| también es mayor. En la pirámide la aproximación U(c_j) pasa por reducir y expandir, que es un pasa bajos más fuerte que h_j solo, así que d_j se queda con parte de la banda siguiente. Esto se revisó en `test_p1_preguntas` midiendo el aporte de cada capa a la imagen (d_j expandida hasta 768×512): la componente de la pirámide tiene más energía bajo la banda nominal (58–86 % contra 42–59 % de la starlet) y su frecuencia promedio es 26–29 % menor para j = 2–5 (14 % para j = 1), o sea sí se queda con parte de la banda siguiente. En el dominio de la imagen la diferencia de energía es menor que en los coeficientes (std 1.07–1.11 veces para j = 2–5 y 1.29 para j = 1). Al principio también se había supuesto que el aliasing agregaba energía; el espectro no lo muestra (sobre la banda la pirámide tiene menos energía que la starlet, porque U suaviza). El aliasing sí aparece en la prueba de desplazamiento (ver test_p1_preguntas).
- Tamaños (`piramide_mosaico.png`): cada capa de la pirámide tiene 1/4 de los coeficientes de la anterior; la starlet tiene todas sus capas de 768 × 512.
- Zoom del rosetón (`zoom_capas.png`, filas 64–224, columnas 96–256): desde d_3 un coeficiente de la pirámide cubre 4 × 4 píxeles (16 × 16 en d_5) y los rayos y anillos se ven como bloques; la posición de una estructura solo se conoce con la resolución de la grilla de ese nivel. En la starlet cada capa tiene la resolución de la imagen y los anillos quedan centrados justo sobre el rosetón en todas las escalas (la "correlación espacial más directa" de la clase 19).
- Alrededor del rosetón aparecen anillos claros y oscuros en las escalas 3–5 de las dos representaciones: es la respuesta de un pasa banda (diferencia de dos pasa bajos) a un borde fuerte. Son los mismos anillos que después pueden aparecer como halos al cambiar la ganancia de esas capas.

### test_p1_umbral

- α = 0.05, 0.1, 0.2 y 0.4, los mismos para las dos representaciones (el enunciado pide al menos dos comunes). Salen de `test_p1_barrido_alpha` (ver más abajo): van desde el primer α con un cambio medible hasta uno donde ya casi no queda detalle. El residuo no se toca. Se conserva |d| > T_j y los que quedan no cambian de valor (umbral duro).
- El % conservado por capa es parecido en las dos (tabla en `umbral.txt` y `umbral_porcentajes.png`); de todos los coeficientes de detalle quedan 42.7 / 22.1 / 6.5 / 0.9 % en la pirámide y 46.4 / 23.6 / 6.2 / 0.8 % en la starlet. En número absoluto es muy distinto: con α = 0.2 la pirámide guarda 34 152 coeficientes (0.087 veces los píxeles, contando el residuo) y la starlet 514 121 (1.31 veces, solo su residuo ya son 393 216).
- RMSE con L: 0.0088 / 0.0222 / 0.0479 / 0.0705 (pirámide) y 0.0098 / 0.0235 / 0.0472 / 0.0654 (starlet). Muy parecidos; la starlet queda un poco mejor con α grande, pero usando muchísimos más coeficientes.
- Qué desaparece primero: T_j es relativo al máximo de cada capa, y ese máximo lo ponen los bordes más fuertes de la imagen (rosetón y vitrales). Por eso en todas las escalas se van primero las estructuras de bajo contraste: con α = 0.1 ya se pierde la textura de los medallones, del friso y de los escalones; con α = 0.2 de la baranda y las columnas quedan solo fragmentos de los bordes más contrastados; con α = 0.4 solo quedan el contorno del rosetón y los vitrales sobre el residuo (la iluminación).
- Los valores reconstruidos se salen un poco de [0, 1] (hasta [-0.045, 1.030]); en las figuras se muestran con escala fija [0, 1].
- Artefactos distintos (`umbral_zoom.png`, α = 0.2 y 0.4):
  - Pirámide: manchas suaves y difusas al lado de los arcos y escalones, puntos sueltos alrededor del rosetón y, con α = 0.4, el borde del rosetón queda dentado. La máscara del umbral se aplica en la grilla reducida y después `expandir` (inserción de ceros + 4·B3) se aplica j − 1 veces al reconstruir, así que cada coeficiente aislado que sobrevive se convierte en una campana B3 de tamaño ~2^j: los cortes de la máscara quedan suavizados pero pegados a la grilla. Además, al quitar d_j ya no se cancela el aliasing que dejó la reducción de c_j, y aparecen los bordes dentados. Esto se apoya en `test_p1_preguntas`: al desplazar la imagen 1 píxel cada componente de la pirámide cambia 0.7–7.5 % pero su suma (= L) no cambia, así que esos cambios se cancelan entre capas; si se eliminan coeficientes de algunas capas, la cancelación queda incompleta.
  - Starlet: aspecto en terrazas (posterizado): zonas planas con saltos bruscos, anillos concéntricos con borde marcado alrededor del rosetón, arcos y escalones como placas planas, y un halo suave alrededor del rosetón con α = 0.4. Todas las capas están a resolución completa y `reconstruir_starlet` es solo una suma, sin filtrar después, así que el borde de la máscara (donde |w_j| cruza T_j) aparece directamente como un escalón en la imagen. No hay patrón de grilla porque no hay reducción.

### test_p1_ganancias

- Configuraciones (mismo criterio en las dos: subir solo las escalas que se quieren enfatizar, el resto en 1, residuo sin cambios):
  - finas: g = [2, 1.5, 1, 1, 1]
  - gruesas: g = [1, 1, 1.5, 2, 2]
  La intensidad sale de `test_p1_barrido_ganancias` (ver más abajo). Las dos familias usan los mismos valores de ganancia (1.5 y 2), solo cambia a qué escalas se aplican.
- Se reconstruye sin recortar y solo al mostrar se usa la escala [0, 1]; en `ganancias.txt` está el % de píxeles fuera de rango. Finas: 1.29 % bajo 0 y 0.36 % sobre 1 (pirámide), 0.87 % y 0.28 % (starlet). Gruesas: 4.43 % y 1.30 % (pirámide), 3.87 % y 1.14 % (starlet).
- Escalas finas: se marcan los rayos y nervios del rosetón, los plomos y figuras de los vitrales, los medallones, los bordes de los escalones y la baranda. También sube el grano del fondo de la cúpula (textura y ruido de las escalas 1–2). En el perfil de la fila 140 cada borde gana un pequeño sobrepaso a cada lado: los máximos del interior del rosetón pasan de 0.90–0.94 a 1.02–1.12 (pirámide) y 1.00–1.08 (starlet), y el centro oscuro baja de 0.375 a 0.24 / 0.28 (números en `ganancias.txt`). El contraste global casi no cambia (std 0.157 / 0.153, contra 0.142 de L).
- Escalas gruesas: cambia el contraste entre zonas grandes. El rosetón y los vitrales completos quedan mucho más claros (saturan sobre 1) y su entorno se oscurece. Aparece un halo oscuro alrededor de cada objeto brillante: en el perfil, el promedio del anillo junto al rosetón baja de 0.31 a 0.22 (pirámide) / 0.25 (starlet) en las columnas 100–130 y de 0.28 a 0.19 / 0.21 en las columnas 235–260, con mínimos de 0.14–0.17. Los arcos y el anillo de la cúpula se ven con más "volumen", y los rayos del rosetón casi se pierden porque el interior se satura. std sube a 0.186 / 0.180.
- Pirámide vs starlet:
  - Con las mismas ganancias la pirámide cambia más la imagen (RMSE con L 0.034 vs 0.028 en finas, 0.057 vs 0.052 en gruesas, y más píxeles fuera de rango). Coincide con test_p1_capas: d_j tiene 1.3–1.4 veces la std de w_j, así que la misma g_j amplifica más.
  - En finas la diferencia es chica (promedio de |dif| 0.005) y está en los bordes finos.
  - En gruesas la diferencia es mayor (promedio 0.012, máximo 0.16). El halo de la pirámide es más ancho y difuso, y en `ganancias_zoom.png` la diferencia alrededor del rosetón tiene lóbulos periódicos y manchas: d_4 y d_5 son de 96×64 y 48×32 y al reconstruir pasan por `expandir` 3 y 4 veces, así que lo que se amplifica en esas capas queda con la forma de la grilla gruesa. La starlet amplifica capas a resolución completa: su halo sigue la forma del rosetón y se ve más nítido (por ejemplo el centro oscuro del rosetón, columna 182, pasa de 0.375 a 0.185 en la starlet y solo a 0.32 en la pirámide).

### Barridos para elegir los parámetros

Los valores de arriba primero se eligieron probando algunos candidatos con scripts de prueba que no quedaron guardados. Para que la elección quede registrada y se pueda repetir, se agregaron estos tres barridos. En los tres casos el valor elegido se mantuvo.

#### test_p1_barrido_compresion

- Percentiles probados (eps = 1e-6 · max(Y)):

  | percentiles | % en 0 | % en 1 | rango p1–p99 de L | % del rosetón en 1 | % del arco oscuro en 0 |
  |---|---|---|---|---|---|
  | 0 / 100 (min y max) | 0.00 | 0.00 | 0.694 | 0.0 | 0.0 |
  | 0.1 / 99.9 | 0.10 | 0.10 | 0.841 | 0.0 | 1.6 |
  | 0.5 / 99.5 | 0.50 | 0.50 | 0.942 | 4.2 | 7.4 |
  | 1 / 99 | 1.00 | 1.00 | 1.000 | 10.9 | 13.0 |

- Criterio: no perder estructura en el rosetón ni en las sombras, y usar la mayor parte del rango. Con min y max el 98 % central de los píxeles ocupa solo 0.69 del rango (imagen más gris). Con 0.5/99.5 y 1/99 se satura el 4–11 % del rosetón y se pone negro el 7–13 % del arco izquierdo (se pierden las vigas de madera). 0.1/99.9 no satura el rosetón, deja en 0 solo el 1.6 % del arco y sube el rango a 0.84.
- eps (comparado con eps = 1e-8 · max(Y), que es prácticamente log(Y) porque Y no tiene ceros):
  - 1e-6: cambio máximo 0.012; el cambio promedio es −0.0105 con std 0.0021, o sea casi un desplazamiento uniforme hacia abajo (≈ 2.7 niveles de 255) que no cambia la estructura. Pasa porque eps sube un poco los valores más oscuros, y con eso sube el percentil 0.1 que se usa para normalizar.
  - 1e-4: cambio máximo 0.21, promedio −0.18 con std 0.05: oscurece los tonos medios y comprime las sombras. Ya es visible.
  - Se mantuvo 1e-6 porque está en la zona donde el resultado casi no depende de eps. Con 1e-8 L sería idéntica a log(Y) normalizado; la diferencia con lo usado es ese desplazamiento de ~0.01.

#### test_p1_barrido_alpha

- α = 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5. % de coeficientes de detalle conservados: 80 / 67 / 43 / 22 / 12 / 6.5 / 2.2 / 0.9 / 0.4 % (pirámide) y 83 / 71 / 46 / 24 / 12 / 6.2 / 2.0 / 0.8 / 0.4 % (starlet).
- Con α ≤ 0.02 el RMSE es < 0.003 y en el zoom no se distingue de L. Con 0.05 el cambio es medible (RMSE ≈ 0.009) pero todavía leve. Con 0.1 desaparece la textura y quedan las columnas, con 0.2 de la baranda y las columnas quedan solo fragmentos y los artefactos ya se notan, y con 0.4 solo quedan los bordes más fuertes. Entre 0.4 y 0.5 casi no cambia nada: la curva de RMSE se aplana.
- Criterio: cubrir esas etapas con α que se duplican (0.05 → 0.1 → 0.2 → 0.4). El % conservado baja 1.9–2.0, 3.4–3.8 y 7.4–7.5 veces de un α al siguiente. 0.15 o 0.3 también servirían; usar una serie que se duplica es una elección para que los pasos sean parejos en escala log.

#### test_p1_barrido_ganancias

- Cada familia escalada como g = 1 + k·(g_base − 1), con k = 0.5, 1 y 2, para cambiar solo la intensidad y no a qué escalas se aplica:

  | familia | k | g | % fuera de [0, 1] (pir / sta) | RMSE con L (pir / sta) | % del rosetón > 1 (pir / sta) |
  |---|---|---|---|---|---|
  | finas | 0.5 | [1.5, 1.25, 1, 1, 1] | 0.66 / 0.49 | 0.017 / 0.014 | 0.8 / 0.4 |
  | finas | 1 | [2, 1.5, 1, 1, 1] | 1.65 / 1.15 | 0.034 / 0.028 | 7.7 / 4.7 |
  | finas | 2 | [3, 2, 1, 1, 1] | 4.26 / 2.98 | 0.068 / 0.056 | 27.3 / 20.4 |
  | gruesas | 0.5 | [1, 1, 1.25, 1.5, 1.5] | 2.85 / 2.20 | 0.029 / 0.026 | 19.8 / 14.2 |
  | gruesas | 1 | [1, 1, 1.5, 2, 2] | 5.73 / 5.00 | 0.057 / 0.052 | 46.1 / 38.4 |
  | gruesas | 2 | [1, 1, 2, 3, 3] | 10.03 / 9.19 | 0.115 / 0.104 | 62.3 / 52.0 |

  (rosetón = caja de filas 100–184 y columnas 140–228; en L el 15.8 % de esa caja ya está sobre 0.9)
- El RMSE crece proporcional a k (el cambio es (g_j − 1)·capa), pero el % fuera de rango y la saturación del rosetón crecen más rápido.
- En `barrido_ganancias_zonas.png`: con finas k = 0.5 el realce es apenas visible; con k = 1 se ven claramente los plomos y figuras de los vitrales y todavía se ve natural; con k = 2 los vitrales quedan blancos y negros, con aspecto de grabado y mucho grano. Con gruesas k = 0.5 el rosetón ya se aclara y empieza el halo; con k = 1 el halo es claro y los rayos siguen visibles aunque más delgados; con k = 2 el rosetón queda completamente blanco, los rayos casi desaparecen y el anillo oscuro es muy fuerte.
- Criterio: la intensidad donde el efecto se ve claramente sin destruir la estructura que se quiere mostrar. Eso es k = 1 en las dos familias, que además usan los mismos valores de ganancia (1.5 y 2) en escalas opuestas, así el criterio es el mismo. Para gruesas, k = 0.5 también deja ver el halo; se usó k = 1 para que las dos familias tengan la misma intensidad.

### test_p1_preguntas

- Componente de la capa j = su aporte a la imagen reconstruida: d_j expandida j − 1 veces con la misma U (pirámide) o w_j (starlet). Las componentes más el residuo suman L (error 4.4e-16 y 1.1e-16), así se pueden comparar las dos representaciones a la misma resolución.
- Bandas (`preguntas_espectros.png`, potencia con ventana de Hann, banda nominal de la escala j = [0.5/2^j, 0.5/2^(j−1)] ciclos/píxel):

  | capa | % en la banda (pir / sta) | % bajo la banda (pir / sta) | % sobre la banda (pir / sta) | frecuencia promedio (pir / sta) |
  |---|---|---|---|---|
  | 1 | 38.8 / 53.8 | 58.8 / 42.2 | 2.4 / 4.0 | 0.244 / 0.286 |
  | 2 | 17.8 / 45.1 | 82.0 / 53.4 | 0.2 / 1.5 | 0.093 / 0.126 |
  | 3 | 16.4 / 45.7 | 83.5 / 53.1 | 0.1 / 1.2 | 0.044 / 0.062 |
  | 4 | 13.7 / 41.4 | 86.2 / 57.2 | 0.1 / 1.4 | 0.021 / 0.030 |
  | 5 | 16.0 / 40.1 | 84.0 / 58.7 | 0.1 / 1.2 | 0.011 / 0.015 |

  Ninguna de las dos es una banda diádica limpia (B3 no es un filtro ideal), pero la pirámide está corrida hacia frecuencias más bajas. Lejos de la banda (0.15–0.45 ciclos/píxel) la curva de la pirámide queda sobre la de la starlet para j ≥ 3 (mediana 2.9, 20.8 y 51 veces más potencia para j = 3, 4, 5). Probablemente es el rastro de insertar ceros e interpolar, pero el máximo de esa zona está 3.9, 7.0 y 9.4 órdenes de magnitud bajo el pico de la capa, así que no cambia el balance de energía.
- Desplazamiento (`preguntas_desplazamiento.png`): se compara la imagen recortada con la misma escena movida s píxeles, se alinean las componentes y se mide el cambio relativo en el interior (sin 128 píxeles de borde, para no medir el efecto del padding).

  | s | pir 1 | pir 2 | pir 3 | pir 4 | pir 5 | pir residuo | starlet (todas) |
  |---|---|---|---|---|---|---|---|
  | 1 | 5.0 | 7.5 | 3.0 | 1.3 | 0.7 | 0.0 | 0.0 |
  | 2 | 0.0 | 3.8 | 4.5 | 2.5 | 1.3 | 0.1 | 0.0 |
  | 4 | 0.0 | 0.0 | 3.5 | 3.9 | 2.5 | 0.2 | 0.0 |
  | 8 | 0.0 | 0.0 | 0.0 | 3.4 | 3.9 | 0.3 | 0.0 |
  | 16 | 0.0 | 0.0 | 0.0 | 0.0 | 4.4 | 0.5 | 0.0 |
  | 32 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

  (% de cambio después de alinear). La starlet no cambia nada (diferencia máxima exactamente 0 en el zoom). La componente j de la pirámide solo queda igual cuando s es múltiplo de 2^j; con otros desplazamientos cambia entre 0.7 y 7.5 %. En el zoom de la capa 3 con s = 1, la diferencia de la pirámide son franjas que oscilan sobre los bordes verticales del rosetón (el desplazamiento es horizontal).

### Respuestas de las preguntas guiadas de la P1 (borrador)

1. **Decimación (tamaño, localización, redundancia):** cada capa de la pirámide tiene 1/4 de los coeficientes de la anterior (d_j de (768/2^(j−1)) × (512/2^(j−1))), en total 1.333 veces los píxeles (≈ 4/3, poco redundante). La starlet guarda J + 1 = 6 imágenes completas (6 veces, muy redundante). En la pirámide un coeficiente de d_j cubre un bloque de 2^(j−1) × 2^(j−1) píxeles, así que la posición de una estructura solo se conoce con esa resolución (zoom del rosetón en `zoom_capas.png`: bloques de 4×4 a 16×16). En la starlet cada capa tiene la resolución de la imagen y la estructura aparece en el mismo lugar en todas las escalas. La redundancia de la starlet es el precio de esa localización y de no depender de la posición (pregunta 4). Además, con el mismo filtro, el aporte de cada capa de la pirámide queda corrido a frecuencias más bajas.
2. **Umbral duro:** al subir α desaparecen primero las estructuras de bajo contraste en todas las escalas (textura de medallones, friso y escalones con α = 0.1; con 0.2 de la baranda y las columnas quedan solo fragmentos), porque T_j es relativo al máximo de cada capa y ese máximo lo ponen el rosetón y los vitrales. Los artefactos son distintos: en la pirámide, manchas difusas pegadas a la grilla y bordes dentados (`expandir` convierte cada coeficiente aislado en una campana B3 y se rompe la cancelación del aliasing entre capas); en la starlet, terrazas con saltos bruscos (el borde de la máscara aparece directo porque la reconstrucción es solo una suma).
3. **Ganancias:** con escalas finas se marcan rayos y nervios del rosetón, plomos y figuras de los vitrales, bordes de escalones y baranda, y también el grano de la cúpula; con escalas gruesas cambia el contraste entre zonas grandes: el rosetón y los vitrales se aclaran (saturan), aparece un halo oscuro a su alrededor (perfil de la fila 140: el promedio del anillo baja de 0.28–0.31 a 0.19–0.25) y los arcos ganan volumen. La pirámide cambia más la imagen con las mismas g_j y su halo es más ancho y con forma de la grilla gruesa.
4. **Desplazamiento de un píxel:** en la starlet los coeficientes solo se desplazan un píxel (cambio 0 % después de alinear): se aplica el mismo filtro en todas las posiciones y no se descarta ninguna muestra. En la pirámide no: cada reducción se queda con 1 de cada 2 muestras, y cuáles quedan depende de dónde cae la imagen respecto a la grilla. La componente j solo se repite cuando el desplazamiento es múltiplo de 2^j; con s = 1 cambia 0.7–7.5 % según la capa. La suma de todas las capas sí se desplaza exactamente (es la imagen), así que esos cambios son aliasing que se cancela entre capas.

## P2: compresión HDR y recuperación de color

### Decisiones (y de dónde salen)

- **Imágenes:** `cathedral.tif` (1023 × 767) y `belgium.tif` (769 × 1025). La primera tiene vitrales con colores muy intensos y una lámpara que ya viene saturada en el archivo (540 píxeles, 0.069 %, con los tres canales en 5616). La segunda tiene puertas y ventanas con el exterior mucho más claro que el interior. Las dos tienen ~4.2 décadas entre los percentiles 0.1 y 99.9.
- **Luminancia:** la misma de la P1 (fila Y de RGB → XYZ de la clase 4).
- **Normalización:** cada imagen se divide por su max(Y). cathedral llega a 5616 y belgium a 0.65, y los métodos usan eps fijos (1e-6 en el homomórfico, 1e-12 en Durand); dividiendo por max(Y) las dos quedan con Y en (0, 1] y esos eps valen lo mismo en ambas. Dividir todos los canales por el mismo número no cambia las razones entre canales, o sea no cambia el color.
- **Parámetros de los métodos:** los de la cápsula de HDR, fijos en toda la P2 (el enunciado dice que no se evalúa optimizarlos):
  - homomórfico: γH = 1.5, γL = 0.25, D0 = 40, c = 1, eps = 1e-6, salida reescalada con los percentiles 0.5 y 99 (`homomorfico_hdr` de la cápsula).
  - Durand: σs = 2 % del lado mayor, σr = 0.4 (en log10 Y), contraste = 30 (`durand` de la cápsula), bilateral de OpenCV.
- **Implementación:** `src/pregunta2.py` separa la parte de luminancia de la de color (en la cápsula `homomorfico_hdr` y `durand` devuelven directamente la imagen en color con `recolorear`). `test_p2_luminancia_hdr` compara con la versión de la cápsula: diferencia 0 en el homomórfico y ~2e-7 en Durand (la cápsula hace la resta del detalle en float32 y aquí en float64).
- **Mostrar:** las imágenes son lineales, se muestran con gamma 2.2 y recortadas a [0, 1] (`a_pantalla` de la cápsula). El recorte es solo para mostrar.
- **Zonas para los recortes** (`ZONAS_P2`, elegidas mirando la imagen con una grilla, múltiplos de 16):
  - cathedral color: filas 640–800, columnas 240–400 (figuras del vitral: rojo, verde, magenta, cian).
  - cathedral transición: filas 96–256, columnas 320–480 (lámpara encendida contra el arco oscuro, 3.5 décadas en la zona).
  - belgium color: filas 176–336, columnas 608–768 (letrero oscuro con franjas roja y verde). La imagen tiene pocos colores intensos y este es el más fuerte.
  - belgium transición: filas 192–352, columnas 320–480 (marco de la puerta contra el patio, 3.4 décadas).

### test_p2_imagenes

- Con una sola "exposición" lineal (Y / p99 y gamma) los colores se ven reales pero la lámpara y las ventanas quedan quemadas y el resto muy oscuro. Con la compresión log global y color C / Y (β = 1) se ve todo, pero los colores de cathedral quedan muy saturados (magenta y cian casi fluorescentes): al comprimir mucho la luminancia de las zonas oscuras y mantener las razones entre canales, la saturación relativa aumenta (es lo que se estudia en la P2).
- Ningún canal tiene píxeles en 0 en los `.tif` (en `belgium.hdr` sí había, por eso se usa el `.tif`).

### test_p2_luminancia_hdr

- Décadas entre los percentiles 1 y 99 (en el homomórfico se mide en g = exp(s), antes de reescalar, porque al reescalar se resta el percentil 0.5 y los oscuros quedan casi en 0):

  | | Y | homomórfico | Durand |
  |---|---|---|---|
  | cathedral | 3.74 | 2.72 | 1.61 |
  | belgium | 3.46 | 2.34 | 1.24 |

- Durand deja la capa base con log10(30) = 1.48 décadas (venía de 4.21 en cathedral y 5.12 en belgium, k = 0.351 y 0.288) y no toca el detalle (std 0.11–0.12 en log10). Comprime mucho más que el homomórfico.
- Dentro de las zonas el homomórfico casi no comprime y a veces aumenta el rango (cathedral color: 2.22 → 3.00 décadas), porque γH = 1.5 amplifica las frecuencias altas, o sea el contraste local. Durand lleva todas las zonas a ~1 década.
- Halos: en el homomórfico el interior de los paneles de la lámpara queda oscuro con los bordes claros, el vitral queda con los plomos negros, y en belgium los marcos de las puertas quedan oscuros con un halo contra el exterior. Es lo de la clase 20: un borde fuerte de iluminación tiene energía en frecuencias altas y el filtro lo trata como detalle. En Durand la lámpara queda pareja y el contraste se ve natural; en la capa de detalle se ven anillos finos en el borde de los paneles de la lámpara (los halos finos del bilateral que menciona la cápsula), pero en Y' casi no se notan.
- Valores fuera de [0, 1]: el homomórfico queda recortado por construcción (0.5 % en 0 y 1 % en 1, por los percentiles del reescalado). Durand deja el máximo de la base en 1, pero el detalle positivo lo pasa: 2.74 % (cathedral) y 1.11 % (belgium) de los píxeles con Y' > 1, hasta 2.2–2.4. Esto va a importar al reconstruir el color.

### test_p2_medidas

- **Medidas de color** (el enunciado pide una de saturación y una de cambio de tono): S de HSV promedio, y el promedio de la diferencia de H entre la imagen original y la procesada (como H es un ángulo, la diferencia se toma por el lado corto: entre 350° y 10° hay 20°). HSV con las fórmulas de la clase 4 (diapositivas 11 y 12, RGB → HSV y HSV → RGB), sin dividir por 255 porque los valores ya están en [0, 1]. Es el mismo espacio que se usa en la segunda estrategia de color, así las medidas y la estrategia hablan de la misma S.
- **Revisión de las fórmulas:** los colores puros dan H = 0, 60, 120, 180, 240 y 300° con S = 1, el gris da S = 0 y el rojo claro (1, 0.5, 0.5) da S = 0.5. Con 40 000 colores al azar la diferencia con `cv2.cvtColor` es de 1e-3 grados en H y 2e-6 en S (OpenCV trabaja en float32), y la ida y vuelta RGB → HSV → RGB tiene error 1e-15.
- **Se mide en RGB lineal** (antes de la gamma de pantalla): el original es HDR y no tiene una versión "en pantalla" con la que comparar. S = Δ / Cmax y H solo dependen de las razones entre canales, así que multiplicar la imagen por una constante no los cambia (revisado: E vs 7E da diferencias de 1e-13 grados y 2e-16). Por eso se puede comparar el HDR original con la imagen procesada aunque tengan otra escala. Ojo: en lineal la S es más alta que la que se ve en pantalla (la gamma acerca min y max); el HDR original da S promedio 0.59 (cathedral) y 0.43 (belgium). Lo que importa es comparar siempre en lineal.
- **Umbral para el tono:** en un píxel casi gris el tono casi no está definido (clase 4: con Δ = 0 se pone H = 0 por convención) y cambia mucho con muy poco ruido. Para comprobarlo se guardó la vista log global en 8 bits (gamma 2.2) y se midió cuánto cambia H solo por redondear: con S < 0.02 cambia 6–8°, con S entre 0.05 y 0.1 1.3–2.4°, y con S > 0.1 menos de 1.2° (0.2–0.5° en la mayoría de los píxeles). Se usa S > 0.1 en las dos imágenes; así queda afuera solo el ~2 % de los píxeles (98.1 % y 97.8 % se usan).
- En el mapa de H de cathedral, el interior de la lámpara aparece con ruido: son los píxeles saturados en el archivo (los tres canales en el máximo, S ≈ 0).

### test_p2_rgb_por_canal

- **Qué se hizo:** el enunciado pide "mantenga esos parámetros fijos y aplíquelos a las componentes RGB para usar como imagen de comparación". Lo más directo es usar exactamente la misma función que se usa para la luminancia y pasarle R, G y B por separado, como si cada uno fuera una luminancia (`aplicar_por_canal`). La función es la de la cápsula completa, así que cada canal pasa también por su normalización: en el homomórfico, `reescalar` con los percentiles 0.5 y 99 de ese canal; en Durand, el k y el máximo de la base de ese canal. No se agregó nada que no esté en la cápsula.
- **Con qué se compara:** el mismo método solo en la luminancia y el color con la razón C / Y (β = 1, `color_por_razon`, que es el `recolorear` de la cápsula con s = 1 y el mismo eps = 1e-12). Con β = 1 las razones entre canales se mantienen, así que el tono no debería cambiar salvo donde se recorta.
- **Resultados** (medidas contra el HDR original):

  | imagen | método | versión | S antes → después | cambio de tono | % recortado |
  |---|---|---|---|---|---|
  | cathedral | homomórfico | luminancia | 0.589 → 0.586 | 0.08° | 1.32 |
  | cathedral | homomórfico | por canal | 0.589 → 0.543 | 28.45° | 0.00 |
  | cathedral | Durand | luminancia | 0.589 → 0.578 | 0.80° | 10.27 |
  | cathedral | Durand | por canal | 0.589 → 0.314 | 77.45° | 4.93 |
  | belgium | homomórfico | luminancia | 0.430 → 0.426 | 0.10° | 1.16 |
  | belgium | homomórfico | por canal | 0.430 → 0.273 | 27.94° | 0.00 |
  | belgium | Durand | luminancia | 0.430 → 0.428 | 0.09° | 1.53 |
  | belgium | Durand | por canal | 0.430 → 0.372 | 135.68° | 1.66 |

- **Lo que se ve:** con la luminancia los colores quedan como en el original (cambio de tono < 1°, y solo donde hubo recorte). Por canal el color cambia en toda la imagen:
  - homomórfico: la imagen queda más fría, se pierde el tono cálido de la piedra y de las paredes, la lámpara pasa de naranja a rosado claro y el verde del letrero se va hacia cian. B / R promedio pasa de 0.80 a 0.98 en cathedral (en el original es 0.82, pero con la luminancia queda 0.80).
  - Durand: cambia mucho más. cathedral queda gris azulada y la lámpara casi blanca; belgium queda con un tinte cian en todas las paredes (G / R promedio 1.51, en el original 0.87). El cambio de tono de 136° en belgium es porque las paredes tienen poca saturación (tono ~20–30°, anaranjado) y con un cambio chico en las razones entre canales el tono salta al otro lado (cian, ~180°).
- **Por qué pasa (con los números de `rgb_por_canal.txt`):** cada canal queda con su propia escala.
  - Durand belgium: k = 0.309 para R y 0.208 / 0.210 para G y B. Como k = log10(30) / rango de la base, eso quiere decir que la base de G y B tiene más rango (≈ 7.1 décadas contra 4.8 de R) y se comprime más. Como el máximo de la base de cada canal queda en 1, en las zonas que no son las más claras G y B quedan relativamente más altos que R → tinte cian.
  - homomórfico: los percentiles con que se reescala cada canal son distintos (cathedral p99 de g: 14.6 / 19.8 / 12.2 para R, G, B), o sea cada canal se estira distinto.
  - En resumen: el método no sabe que R, G y B son partes del mismo color, los trata como tres imágenes distintas y cada una termina con su propia compresión. La razón R : G : B de cada píxel cambia y por eso cambia el tono. Separando luminancia y color, la compresión se calcula una sola vez (en Y) y se aplica igual a los tres canales a través de la razón C / Y. Es la idea del esquema de Durand de la clase 20 (intensidad y color por separado, el color se multiplica al final).
- **Recorte con la luminancia (β = 1):** cathedral con Durand recorta el 10.27 % de los píxeles, sobre todo por R (8.46 %) y B (5.15 %). Como Y = 0.177 R + 0.813 G + 0.011 B, en un píxel rojo, magenta o azul (vitrales, lámpara naranja) R o B son mayores que Y, la razón C / Y es mayor que 1 y C' = Y' · C / Y se pasa de 1 si Y' es alto. Durand sube mucho los oscuros y deja la parte clara cerca de 1, por eso recorta más que el homomórfico (1.3 %). Hay que tenerlo en cuenta en la estrategia con β: con β > 1 la razón (C / Y)^β crece y debería recortar todavía más.

### test_p2_barrido_beta y test_p2_beta (estrategia 1: razón de luminancia)

- **Qué se hizo:** C' = Y' · (C / (Y + ε))^β para cada canal (`color_por_razon`, el `recolorear` de la cápsula con s = β), ε = 1e-12 (el de la cápsula) y recorte a [0, 1] (también como la cápsula). La luminancia comprimida Y' se calcula una sola vez por imagen y método, con los parámetros fijos.
- **Elección de β:**
  - β = 1: mantiene las razones entre canales (el pedido del enunciado).
  - β = 0.6: el valor por defecto de `recolorear` en la cápsula; la clase 21 (diapositiva 24, Fattal) dice que se usa entre 0.4 y 0.6.
  - β = 1.4: para β > 1 no hay un valor en el material del curso, así que se tomó a la misma distancia de 1 que 0.6, y se revisó con el barrido (β de 0.2 a 2.0) que no fuera un caso extremo. El barrido muestra que 0.6 y 1.4 cambian el tono casi lo mismo (2.05 / 1.94° en cathedral con homomórfico, 1.71 / 1.60° en belgium), o sea son "igual de fuertes" hacia cada lado.
- **Resultados** (contra el HDR original):

  | imagen | método | β = 0.6 | β = 1 | β = 1.4 |
  |---|---|---|---|---|
  | cathedral | homomórfico | S 0.422, tono 2.05°, recorte 1.13 % | S 0.586, 0.08°, 1.32 % | S 0.696, 1.94°, 1.61 % |
  | cathedral | Durand | S 0.419, 2.34°, 6.87 % | S 0.578, 0.80°, 10.27 % | S 0.685, 2.62°, 13.16 % |
  | belgium | homomórfico | S 0.294, 1.71°, 1.08 % | S 0.426, 0.10°, 1.16 % | S 0.526, 1.60°, 1.24 % |
  | belgium | Durand | S 0.296, 1.67°, 1.34 % | S 0.428, 0.09°, 1.53 % | S 0.528, 1.62°, 1.86 % |

  (S del original: 0.589 cathedral, 0.430 belgium)
- **Qué hace β:** es el exponente de la razón C / Y, que es la parte de "color" de cada píxel. Con β = 1 la razón queda igual y la S queda prácticamente la del original. Con β < 1 las razones se acercan a 1 (todos los canales se parecen a Y) y el color se lava: con β = 0.2 la imagen queda casi gris (S 0.17 en cathedral). Con β > 1 las razones se separan y el color se satura.
- **El tono también cambia un poco con β ≠ 1** (~2° con 0.6 y 1.4, ~4–5° con 0.2 y 2.0), aunque el orden de los canales no cambia: el tono de HSV depende de dónde queda el canal del medio entre el máximo y el mínimo, y al elevar a β esa posición se mueve. Es poco comparado con aplicar el método por canal (28–136°).
- **Recorte:** crece con β porque (C / Y)^β crece donde C > Y. En belgium y con el homomórfico es chico (1–3 % hasta β = 2), pero en cathedral con Durand pasa de 10.3 % (β = 1) a 13.2 % (β = 1.4) y 21.9 % (β = 2). En el zoom de los vitrales con β = 2 y Durand, los vidrios rojos quedan como manchas rojas planas (se pierde la textura del vidrio) y aparecen bordes magenta en los plomos. Ese es el problema de subir demasiado β: más colores se salen de [0, 1] y al recortar se pierde detalle y cambia el color.
- **Visualmente:** con β = 0.6 los colores quedan más suaves; en Durand cathedral se ven un poco lavados (pastel). Con β = 1.4 el homomórfico se ve bien en belgium (el letrero rojo se ve más), pero en Durand cathedral los rojos y magentas ya se ven exagerados.

### test_p2_barrido_saturacion y test_p2_saturacion (estrategia 2: S en HSV)

- **Qué se hizo:** se parte de la imagen con la razón de luminancia y β = 1 (mantiene el tono del original), se pasa a HSV con las fórmulas de la clase 4, se multiplica S por un factor sin tocar H ni V y se vuelve a RGB (`ajustar_saturacion`). Se hace en RGB lineal, igual que las medidas.
- **Valores fuera de rango:** si factor · S > 1, S se recorta a 1 y se cuenta cuántos píxeles. Como S y V quedan en [0, 1], las fórmulas de HSV → RGB de la clase dan R, G, B en [0, 1] y no hay que recortar más. El recorte que ya traía la imagen con β = 1 se mantiene (se reporta aparte).
- **Factores:** 1 (identidad, el enunciado pide incluirla), 0.7 y 1.2. Para poder comparar con β de forma justa, se eligieron para que den más o menos la misma S promedio que β = 0.6 y β = 1.4. En el barrido (factores de 0.4 a 2.0) los factores que igualan la S son 0.69–0.73 y 1.19–1.24 según la imagen y el método; el promedio de los 4 casos es 0.707 y 1.218 y se redondeó a 0.7 y 1.2.
- **Comparación con β** (a S promedio parecida):

  | imagen, método | β = 0.6 | S × 0.7 | β = 1.4 | S × 1.2 |
  |---|---|---|---|---|
  | cathedral, homomórfico | S 0.422, tono 2.05°, Y 0.0417 | S 0.410, 0.07°, Y 0.0487 | S 0.696, 1.94°, Y 0.0429 | S 0.699, 0.09°, Y 0.0379 |
  | cathedral, Durand | S 0.419, 2.34°, Y 0.199 | S 0.405, 0.77°, Y 0.245 | S 0.685, 2.62°, Y 0.199 | S 0.691, 0.81°, Y 0.167 |
  | belgium, homomórfico | S 0.294, 1.71°, Y 0.0760 | S 0.298, 0.09°, Y 0.0804 | S 0.526, 1.60°, Y 0.0762 | S 0.509, 0.11°, Y 0.0730 |
  | belgium, Durand | S 0.296, 1.67°, Y 0.250 | S 0.300, 0.06°, Y 0.269 | S 0.528, 1.62°, Y 0.252 | S 0.511, 0.09°, Y 0.240 |

  (Y = luminancia promedio de la imagen reconstruida; con β = 1 es 0.0420, 0.198, 0.0759 y 0.251.)
- **Lo que se ve en los números:**
  - Tono: con S en HSV el tono no cambia (queda el mismo de β = 1, < 1°), porque H no se toca. Con β ≠ 1 cambia ~2°.
  - Luminancia: β mantiene la luminancia promedio casi igual (cambia como máximo 2 %), porque todos los canales siguen multiplicados por Y'. Con S en HSV se mantiene V (el canal más alto), no Y: al subir S bajan los otros dos canales y la imagen se oscurece (S × 1.2: −4 % a −16 %); al bajar S suben y se aclara (S × 0.7: +6 % a +24 %). Es lo de la clase 4: HSV no separa bien luminancia y color (no es perceptualmente uniforme), V no es la luminancia.
  - Recorte: con β = 1.4 se recortan más canales en RGB (cathedral Durand 13.16 % contra 10.27 % con β = 1). Con S × 1.2 no hay recorte nuevo en RGB, pero el 3.7–5.7 % de los píxeles queda con S = 1. En el barrido esto crece rápido: con S × 1.5 ya es el 10–27 % y con S × 2 el 29–80 %.
- **Lo que se ve en las imágenes** (`saturacion_zonas.png`): S × 0.7 y β = 0.6 se ven casi iguales, S × 0.7 un poco más clara. Con S × 1.2 los colores fuertes se ven más oscuros y profundos que con β = 1.4: los vidrios rojos pasan a rojo oscuro y la lámpara a naranja intenso, y en Durand los vidrios rojos quedan con zonas planas (S = 1) y bordes magenta en los plomos.
- **Problemas al subir demasiado** (para la pregunta guiada): con β, más píxeles se salen de [0, 1] y al recortar se pierde la textura y cambia el color (zoom de `barrido_beta`). Con S, cada vez más píxeles llegan a S = 1 y pierden las diferencias de saturación entre ellos (zonas planas), además la imagen se oscurece porque V queda fijo. En los dos casos los colores se ven artificiales.

### Lo que no se alcanzó a hacer (P2)

- Por falta de tiempo no se hizo un script que junte todos los casos en una sola figura (experimento 3) ni uno que resuma todo y elija la estrategia de color de cada método (experimento 5). Los dos se cubren en el informe con lo que ya existe:
  - experimento 3: original en `imagenes/imagenes.png`, luminancia comprimida en `luminancia_hdr/`, reconstrucciones en `rgb_por_canal/`, `beta/` y `saturacion/`, recortes de colores intensos y de transición en los `*_zonas.png`.
  - experimento 5: la elección se argumenta con las tablas de `beta.txt` y `saturacion.txt` (S, cambio de tono, recorte, Y promedio) y los zooms.
- Está dicho también en el README.
