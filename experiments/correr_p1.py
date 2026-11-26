import time

from experiments import test_p1_luminancia
from experiments import test_p1_reconstruccion
from experiments import test_p1_capas
from experiments import test_p1_umbral
from experiments import test_p1_ganancias
from experiments import test_p1_barrido_compresion
from experiments import test_p1_barrido_alpha
from experiments import test_p1_barrido_ganancias
from experiments import test_p1_preguntas


# todos los scripts de la P1 en el orden del README
LISTA_SCRIPTS = [
    ("test_p1_luminancia", test_p1_luminancia),
    ("test_p1_reconstruccion", test_p1_reconstruccion),
    ("test_p1_capas", test_p1_capas),
    ("test_p1_umbral", test_p1_umbral),
    ("test_p1_ganancias", test_p1_ganancias),
    ("test_p1_barrido_compresion", test_p1_barrido_compresion),
    ("test_p1_barrido_alpha", test_p1_barrido_alpha),
    ("test_p1_barrido_ganancias", test_p1_barrido_ganancias),
    ("test_p1_preguntas", test_p1_preguntas),
]


def main():

    inicio_total = time.time()

    for nombre, script in LISTA_SCRIPTS:

        print("")
        print(f"========== {nombre} ==========")

        inicio = time.time()
        script.main()

        print(f"({nombre} tardo {time.time() - inicio:.1f} s)")

    print("")
    print(f"Listo, todos los scripts de la P1 en {time.time() - inicio_total:.1f} s")


if __name__ == "__main__":
    main()
