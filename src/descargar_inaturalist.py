"""
Descarga fotos de iNaturalist de las 15 especies del proyecto.

Uso (desde la carpeta del proyecto, con el entorno activado):
    python src/descargar_inaturalist.py

Guarda las fotos en data/raw/inaturalist/<especie>/ y un CSV con el autor,
la licencia y la ubicación de cada foto, para poder citarlas.
"""
import time               # para hacer pausas entre peticiones
from pathlib import Path  # para manejar rutas de carpetas y ficheros

import pandas as pd
import requests           # para hacer peticiones a la API

# --- Configuración ---
# Nuestro nombre (inventario de Barcelona) -> nombre que usa iNaturalist
ESPECIES = {
    "Platanus x acerifolia": "Platanus × hispanica",   # sinónimo en iNaturalist
    "Celtis australis": "Celtis australis",
    "Tipuana tipu": "Tipuana tipu",
    "Styphnolobium japonicum": "Styphnolobium japonicum",
    "Pinus pinea": "Pinus pinea",
    "Melia azedarach": "Melia azedarach",
    "Brachychiton populneus": "Brachychiton populneus",
    "Ligustrum lucidum": "Ligustrum lucidum",
    "Jacaranda mimosifolia": "Jacaranda mimosifolia",
    "Cupressus sempervirens": "Cupressus sempervirens",
    "Pinus halepensis": "Pinus halepensis",
    "Cercis siliquastrum": "Cercis siliquastrum",
    "Quercus ilex": "Quercus ilex",
    "Pyrus calleryana": "Pyrus calleryana",
    "Ulmus pumila": "Ulmus pumila",
}
FOTOS_POR_ESPECIE = 5      # empezamos con 5 para probar; luego lo subimos a 300
CARPETA = Path("data/raw/inaturalist")
API = "https://api.inaturalist.org/v1/observations"
# Solo fotos con licencias abiertas (se pueden usar citando al autor)
LICENCIAS = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"


def buscar_fotos(nombre_inat, n):
    """Pide a la API observaciones verificadas de la especie y devuelve hasta n fotos."""
    fotos = []
    pagina = 1
    while len(fotos) < n:
        params = {
            "taxon_name": nombre_inat,
            "quality_grade": "research",  # identificación confirmada por la comunidad
            "photos": "true",             # solo observaciones con foto
            "photo_license": LICENCIAS,
            "per_page": 200,              # máximo de resultados por petición
            "page": pagina,
        }
        resp = requests.get(API, params=params, timeout=30)
        resp.raise_for_status()           # si la API devuelve un error, paramos
        resultados = resp.json()["results"]
        if not resultados:                # no quedan más observaciones
            break
        for obs in resultados:
            foto = obs["photos"][0]       # solo la primera foto de cada observación
            fotos.append({
                "observacion_id": obs["id"],
                "url": foto["url"].replace("square", "medium"),  # versión de ~500 px
                "licencia": foto["license_code"],
                "autor": obs["user"]["login"],
                "ubicacion": obs.get("location"),  # "lat,lon" o vacío
            })
            if len(fotos) >= n:
                break
        pagina += 1
        time.sleep(1)  # pausa de 1 segundo: iNaturalist pide no saturar su API
    return fotos


def descargar(fotos, carpeta):
    """Descarga cada foto de la lista en la carpeta indicada."""
    carpeta.mkdir(parents=True, exist_ok=True)  # crea la carpeta si no existe
    for foto in fotos:
        destino = carpeta / f"{foto['observacion_id']}.jpg"
        if destino.exists():      # si ya la teníamos, no la descargamos otra vez
            continue
        r = requests.get(foto["url"], timeout=30)
        if r.ok:                  # solo guardamos si la descarga fue bien
            destino.write_bytes(r.content)
        time.sleep(0.5)


if __name__ == "__main__":       # esto solo se ejecuta al lanzar el script
    todas = []
    for nuestro_nombre, nombre_inat in ESPECIES.items():
        fotos = buscar_fotos(nombre_inat, FOTOS_POR_ESPECIE)
        print(f"{nuestro_nombre}: {len(fotos)} fotos")
        # Carpeta con guiones bajos en lugar de espacios: Platanus_x_acerifolia
        descargar(fotos, CARPETA / nuestro_nombre.replace(" ", "_"))
        for f in fotos:
            f["especie"] = nuestro_nombre
        todas.extend(fotos)
    # Guardamos la información de todas las fotos (autor, licencia...) en un CSV
    pd.DataFrame(todas).to_csv(CARPETA / "fotos_inaturalist.csv", index=False)
    print("Hecho:", len(todas), "fotos en total")