import time

from experiments import test_p2_imagenes
from experiments import test_p2_luminancia_hdr
from experiments import test_p2_medidas
from experiments import test_p2_rgb_por_canal
from experiments import test_p2_barrido_beta
from experiments import test_p2_beta
from experiments import test_p2_barrido_saturacion
from experiments import test_p2_saturacion


# todos los scripts de la P2 en el orden del README
LISTA_SCRIPTS = [
    ("test_p2_imagenes", test_p2_imagenes),
    ("test_p2_luminancia_hdr", test_p2_luminancia_hdr),
    ("test_p2_medidas", test_p2_medidas),
    ("test_p2_rgb_por_canal", test_p2_rgb_por_canal),
    ("test_p2_barrido_beta", test_p2_barrido_beta),
    ("test_p2_beta", test_p2_beta),
    ("test_p2_barrido_saturacion", test_p2_barrido_saturacion),
    ("test_p2_saturacion", test_p2_saturacion),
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
    print(f"Listo, todos los scripts de la P2 en {time.time() - inicio_total:.1f} s")


if __name__ == "__main__":
    main()
