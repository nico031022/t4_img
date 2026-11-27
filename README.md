# T4

Este repositorio contiene la Tarea 4 de IEE2714: representaciones multiescala con pirámide Laplaciana y transformada starlet (P1) y compresión de rango dinámico con recuperación de color (P2).

## Instalación

El código está en Python (3.11). Las librerías que se usan son NumPy, Matplotlib y OpenCV (OpenCV solo se usa para leer las imágenes `.hdr` y `.tif` en punto flotante).

Después de clonar el repositorio, hay que abrir una terminal en la carpeta que contiene este README e instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

Todos los comandos de abajo se ejecutan desde esa misma carpeta, usando `python -m`.

Para abrir el notebook `demostracion.ipynb` se necesita Jupyter (por ejemplo `python -m pip install notebook`) o VS Code con la extensión de Jupyter.

## Organización

- `src/`: implementación de los algoritmos.
  - `comun.py`: lectura de las imágenes HDR, luminancia, compresión logarítmica global y RMSE (lo usan ambas preguntas).
  - `pregunta1.py`: pirámide Laplaciana y transformada starlet.
  - `pregunta2.py`: filtro homomórfico, método de Durand, HSV y las dos estrategias de color.
- `experiments/`: scripts para hacer las pruebas y generar las figuras. `correr_p1.py` y `correr_p2.py` corren todos los de cada pregunta seguidos.
- `demostracion.ipynb`: notebook con una demostración corta de la P1 y la P2 usando las funciones de `src/`.
- `images/profesor/`: imágenes HDR entregadas por el profesor (`memorial.hdr`, `belgium.tif`, `cathedral.tif`, `bigFogMap.tif`). `HDR.fit` no se sube porque pesa 245 MB (está en `.gitignore`) y no se usa en la tarea.
- `results/`: figuras y tablas de cada experimento. Cada script guarda sus resultados en una carpeta con su nombre y al volver a ejecutarlo se sobrescriben con los mismos nombres.
- `informe/notas.md`: notas de lo que se observó en cada experimento y por qué se eligió cada parámetro.

## P1

En la P1 se usa la luminancia de `memorial.hdr` (768 × 512), comprimida con log y normalizada a [0, 1]. La implementación está en `src/pregunta1.py`. Las funciones principales son:

- `cargar_entrada_p1`: lee la imagen, calcula la luminancia y la comprime. Los parámetros (percentiles 0.1 y 99.9, eps = 1e-6 · max(Y) y `N_ESCALAS = 5`) están al principio del archivo.
- `convolucion_1d` y `suavizar`: convolución separable con padding por reflejo. Sirve para B3 normal y para el filtro con huecos de la starlet.
- `reducir` y `expandir`: el REDUCE y el EXPAND (la U del enunciado) de la pirámide, los dos con B3. `expandir` inserta ceros y multiplica por 4 para que una imagen constante quede igual.
- `piramide_laplaciana` y `reconstruir_piramide`: d_j = c_{j-1} − U(c_j) y la vuelta c_{j-1} = d_j + U(c_j).
- `filtro_a_trous`, `starlet` y `reconstruir_starlet`: algoritmo à trous con B3 y 2^(j-1) − 1 ceros entre coeficientes. La reconstrucción es sumar las capas y el residuo.
- `umbral_duro` y `aplicar_ganancias`: lo que se le hace a las capas en los experimentos 2 y 3. Sirven para las dos representaciones.

En `src/comun.py` están `cargar_hdr`, `luminancia`, `compresion_log_global` y `calcular_rmse`, que también se usan en la P2.

Para generar todos los resultados de la P1 de una vez:

```bash
python -m experiments.correr_p1
```

Se demora como medio minuto. Los scripts también se pueden correr por separado, en este orden:

1. Imagen de entrada y reconstrucción sin modificar los coeficientes (RMSE):

```bash
python -m experiments.test_p1_luminancia
python -m experiments.test_p1_reconstruccion
```

2. Experimento 1, las 5 capas y el residuo de cada representación:

```bash
python -m experiments.test_p1_capas
```

3. Experimentos 2 y 3, umbral duro (α = 0.05, 0.1, 0.2 y 0.4) y ganancias por capa (finas y gruesas):

```bash
python -m experiments.test_p1_umbral
python -m experiments.test_p1_ganancias
```

4. Barridos que usé para elegir los parámetros (percentiles y eps de la compresión, α y la intensidad de las ganancias):

```bash
python -m experiments.test_p1_barrido_compresion
python -m experiments.test_p1_barrido_alpha
python -m experiments.test_p1_barrido_ganancias
```

5. Números y figuras para las preguntas guiadas (espectro de cada capa y desplazamiento de la imagen):

```bash
python -m experiments.test_p1_preguntas
```

Los resultados quedan en `results/pregunta1/`, en una carpeta por script (`luminancia`, `reconstruccion`, `capas`, `umbral`, `ganancias`, `barrido_compresion`, `barrido_alpha`, `barrido_ganancias` y `preguntas`). Cada carpeta tiene un `.txt` con los números que se imprimen en la terminal. Cada script tarda unos pocos segundos.

## P2

En la P2 se usan `cathedral.tif` y `belgium.tif`. Cada imagen se divide por su max(Y) para que las dos queden en la misma escala. El filtro homomórfico y Durand son los de la cápsula de HDR, con sus mismos parámetros (fijos en toda la P2). La implementación está en `src/pregunta2.py`:

- `homomorfico_luminancia` y `durand_luminancia`: los dos métodos aplicados solo a la luminancia Y. `comprimir_luminancia` elige uno de los dos por nombre.
- `aplicar_por_canal`: el mismo método aplicado a R, G y B por separado (imagen de comparación).
- `color_por_razon`: primera estrategia de color, C' = Y' · (C / (Y + ε))^β, con ε = 1e-12 y recorte a [0, 1].
- `rgb_a_hsv` y `hsv_a_rgb`: fórmulas de HSV de la clase 4.
- `ajustar_saturacion`: segunda estrategia de color, multiplica S en HSV por un factor (S se recorta a 1).
- `medidas_color`: S promedio y cambio de tono promedio contra el HDR original.

Los parámetros (imágenes, zonas de los recortes y parámetros de los métodos) están al principio de `src/pregunta2.py`.

Para generar todos los resultados de la P2 de una vez:

```bash
python -m experiments.correr_p2
```

Se demora como un minuto y medio. Los scripts por separado, en orden:

1. Imágenes y luminancia comprimida con los dos métodos:

```bash
python -m experiments.test_p2_imagenes
python -m experiments.test_p2_luminancia_hdr
```

2. Medidas de color (revisión de las fórmulas de HSV y elección del umbral para el tono):

```bash
python -m experiments.test_p2_medidas
```

3. Métodos aplicados a R, G y B por separado vs solo a la luminancia:

```bash
python -m experiments.test_p2_rgb_por_canal
```

4. Primera estrategia de color (β = 0.6, 1 y 1.4) y el barrido que usé para elegir β:

```bash
python -m experiments.test_p2_barrido_beta
python -m experiments.test_p2_beta
```

5. Segunda estrategia de color (S × 0.7, 1 y 1.2) y el barrido que usé para elegir los factores:

```bash
python -m experiments.test_p2_barrido_saturacion
python -m experiments.test_p2_saturacion
```

Los resultados quedan en `results/pregunta2/`, una carpeta por script, cada una con un `.txt` con los números.

Por falta de tiempo no hice un script aparte que junte todos los casos en una sola figura o tabla (imagen original, luminancia comprimida y todas las reconstrucciones juntas) ni uno para elegir la estrategia de color de cada método. Esas partes (experimentos 3 y 5) están en el informe usando las figuras y tablas de los scripts de arriba: la imagen original está en `imagenes`, la luminancia comprimida en `luminancia_hdr`, las reconstrucciones en `rgb_por_canal`, `beta` y `saturacion`, y los recortes de colores intensos y de transición de iluminación en los archivos `*_zonas.png` de esas carpetas.
