"""Ejecuta los cinco notebooks en orden (equivale a Restart Kernel & Run All en cada uno).

Uso (desde la raíz del proyecto):  python ejecutar_notebooks.py [01 02 ...]
Requiere el dataset en data/raw/Spotify_Tracks_Dataset.csv y las dependencias de requirements.txt.
Duración orientativa en un equipo de 2 núcleos: 01 y 02 ~2 min, 03 ~4 min, 04 ~40 min, 05 ~3 min.
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parent
NOTEBOOKS = ["01_datos_eda", "02_benchmark_lazypredict", "03_genero_pca_segmentacion",
             "04_modelos_optimizacion", "05_evaluacion_conclusiones"]

if __name__ == "__main__":
    elegidos = [n for n in NOTEBOOKS if not sys.argv[1:] or n[:2] in sys.argv[1:]]
    for nombre in elegidos:
        ruta = RAIZ / "notebooks" / f"{nombre}.ipynb"
        nb = nbformat.read(ruta, as_version=4)
        t0 = time.perf_counter()
        NotebookClient(nb, timeout=7200, kernel_name="python3",
                       resources={"metadata": {"path": str(ruta.parent)}}).execute()
        nbformat.write(nb, ruta)
        print(f"[ok] {nombre}: {time.perf_counter() - t0:.0f} s", flush=True)
