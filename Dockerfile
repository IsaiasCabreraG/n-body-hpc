FROM python:3.13-slim

# - PYTHONUNBUFFERED: que los print() salgan al instante en `docker logs`
# - MPLBACKEND=Agg: matplotlib no tiene pantalla dentro del contenedor,
#   así que usamos el backend no interactivo (plt.show() no truena, plt.savefig() sí funciona)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# build-essential trae gcc/g++ (para compilar el .pyx) y libgomp (runtime de OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copiamos primero solo requirements para aprovechar el cache de capas de Docker:
# si no cambias dependencias, no se reinstalan en cada build.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Ahora el resto del código (incluye .pyx, setup.py, config.json, Tarea_HPC.py)
COPY . .

# Compila la extensión Cython (estática + OpenMP) DENTRO de la imagen,
# para que el .so quede generado para la arquitectura/glibc del contenedor
# (un .so compilado en tu Mac/Windows no te va a servir aquí).
RUN python setup.py build_ext --inplace

CMD ["python", "Tarea_HPC.py"]