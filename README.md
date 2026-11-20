# T4

Este repositorio contiene la Tarea 4 de IEE2714: representaciones multiescala con pirámide Laplaciana y transformada starlet (P1) y compresión de rango dinámico con recuperación de color (P2).

## Instalación

El código está en Python (3.11). Las librerías que se usan son NumPy, Matplotlib y OpenCV (OpenCV solo se usa para leer las imágenes `.hdr` y `.tif` en punto flotante).

Después de clonar el repositorio, hay que abrir una terminal en la carpeta que contiene este README e instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

Todos los comandos de abajo se ejecutan desde esa misma carpeta, usando `python -m`.

## Organización

- `src/`: implementación de los algoritmos.
  - `comun.py`: lectura de las imágenes HDR, luminancia, compresión logarítmica global y RMSE (lo usan ambas preguntas).
  - `pregunta1.py`: pirámide Laplaciana y transformada starlet.
- `experiments/`: scripts para hacer las pruebas y generar las figuras.
- `images/profesor/`: imágenes HDR entregadas por el profesor (`memorial.hdr`, `belgium.tif`, `cathedral.tif`, `bigFogMap.tif`). `HDR.fit` no se sube porque pesa 245 MB (está en `.gitignore`) y no se usa en la tarea.
- `results/`: figuras y tablas de cada experimento. Cada script guarda sus resultados en una carpeta con su nombre y al volver a ejecutarlo se sobrescriben con los mismos nombres.
- `informe/notas.md`: notas de lo que se observó en cada experimento y por qué se eligió cada parámetro.

## P1

(en progreso)

## P2

(pendiente)
