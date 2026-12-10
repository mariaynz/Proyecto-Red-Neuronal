import os
import subprocess
import sys

CARPETA = os.path.dirname(os.path.abspath(__file__))

PASOS = [
    ("Red neuronal (pruebas internas)", "red_neuronal.py"),
    ("Parte 1: verificación [2, 2, 2]", "parte1_verificacion.py"),
    ("Parte 2: temperaturas (6 modelos)", "parte2_temperaturas.py"),
    ("Demo del ordinario", "demo_ordinario.py"),
]


def ejecutar(archivo, mostrar_graficas):
    entorno = os.environ.copy()
    if not mostrar_graficas:
        entorno["MPLBACKEND"] = "Agg"
    ruta = os.path.join(CARPETA, archivo)
    if not os.path.exists(ruta):
        print(f"No se encontró {archivo}")
        return False
    resultado = subprocess.run([sys.executable, ruta], cwd=CARPETA, env=entorno)
    return resultado.returncode == 0


def ejecutar_todo():
    estados = []
    for i, (nombre, archivo) in enumerate(PASOS, start=1):
        print("\n" + "=" * 60)
        print(f"PASO {i} DE {len(PASOS)}: {nombre}")
        print("=" * 60)
        estados.append((nombre, ejecutar(archivo, mostrar_graficas=False)))

    print("\n" + "=" * 60)
    print("RESUMEN")
    print("=" * 60)
    for nombre, ok in estados:
        print(f"{'OK   ' if ok else 'ERROR'}  {nombre}")
    print("\nLas gráficas se guardaron en la carpeta figuras/ y las tablas en tablas/.")


def mostrar_menu():
    print("\n" + "=" * 60)
    print("PROYECTO RED NEURONAL")
    print("=" * 60)
    for i, (nombre, _) in enumerate(PASOS, start=1):
        print(f"  {i}. {nombre}")
    print("  5. Ejecutar todo en orden")
    print("  0. Salir")


def main():
    while True:
        mostrar_menu()
        opcion = input("\nElige una opción: ").strip()

        if opcion == "0":
            break
        if opcion == "5":
            ejecutar_todo()
        elif opcion.isdigit() and 1 <= int(opcion) <= len(PASOS):
            nombre, archivo = PASOS[int(opcion) - 1]
            print(f"\n--- {nombre} ---\n")
            ejecutar(archivo, mostrar_graficas=True)
        else:
            print("Opción no válida.")

        input("\nPresiona Enter para volver al menú...")


if __name__ == "__main__":
    main()
