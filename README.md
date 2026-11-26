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
- `experiments/`: scripts para hacer las pruebas y generar las figuras. `correr_p1.py` corre todos los de la P1 seguidos.
- `demostracion.ipynb`: notebook con una demostración corta de la P1 usando las funciones de `src/`.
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

(pendiente)
