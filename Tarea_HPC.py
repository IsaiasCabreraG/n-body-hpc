#!/usr/bin/env python
# coding: utf-8

# # Instalacion

# In[1]:


import numpy as np
import jax
import jax.numpy as jnp
import time
import tracemalloc
import pandas as pd
from pyJoules.energy_meter import EnergyContext
from pyJoules.device.rapl_device import RaplPackageDomain
import logging
import json
from simulaciones_cython import simular_cython_estatico, simular_cython_openmp

# Silenciar los mensajes molestos de la consola de pyJoules
logging.getLogger("pyJoules").setLevel(logging.ERROR)

import os
import psutil
 
proceso_actual = psutil.Process(os.getpid())



print("Ecosistema base cargado.")
print("Versión de NumPy:", np.__version__)
print("Versión de JAX:", jax.__version__)
print("Dispositivos detectados por JAX (CPU/GPU):", jax.devices())


# # Inicializacion de datos

# In[2]:


with open('config.json', 'r') as f:
    config = json.load(f)

G = config['physical_constants']['G']
DT = config['physical_constants']['DT']
EPSILON = config['physical_constants']['EPSILON']
N_values = config['simulation']['N_values']
np.random.seed(config['simulation']['random_seed'])
N_PARTICULAS = config['simulation']['VALIDATION_SIZE']


# Generar datos iniciales 
posiciones_iniciales = np.random.rand(N_PARTICULAS, 3)    
velocidades_iniciales = np.random.rand(N_PARTICULAS, 3) * 0.1 
masas_iniciales = np.random.rand(N_PARTICULAS) + 0.1      

print(f"Datos iniciales generados para {N_PARTICULAS} partículas.")


# ## Solucion 1: Python simple

# In[3]:


def simular_python_puro(pos_np, vel_np, masas_np, g, dt, epsilon):

    pos = pos_np.tolist()
    vel = vel_np.tolist()
    masas = masas_np.tolist()
    N = len(pos)

    # Listas donde acumularemos las nuevas fuerzas/posiciones
    fuerzas = [[0.0, 0.0, 0.0] for _ in range(N)]

    # Bucle anidado O(N^2) para calcular interacciones par a par
    for i in range(N):
        for j in range(N):
            if i == j:
                continue

            # Calcular el vector distancia r_ij
            rx = pos[j][0] - pos[i][0]
            ry = pos[j][1] - pos[i][1]
            rz = pos[j][2] - pos[i][2]

            # Magnitud de la distancia al cuadrado + factor de suavizado
            dist_sq = rx**2 + ry**2 + rz**2 + epsilon**2
            dist_cubica = dist_sq**1.5

            # Fuerza gravitacional escalar acumulada sobre i debido a j
            f_escalar = g * masas[i] * masas[j] / dist_cubica

            # Sumar componentes del vector fuerza
            fuerzas[i][0] += f_escalar * rx
            fuerzas[i][1] += f_escalar * ry
            fuerzas[i][2] += f_escalar * rz

    # Actualizar posiciones y velocidades (Integrador de Euler-Cromer)
    for i in range(N):
        # ax = Fx / m
        ax = fuerzas[i][0] / masas[i]
        ay = fuerzas[i][1] / masas[i]
        az = fuerzas[i][2] / masas[i]

        # v = v + a * dt
        vel[i][0] += ax * dt
        vel[i][1] += ay * dt
        vel[i][2] += az * dt

        # x = x + v * dt
        pos[i][0] += vel[i][0] * dt
        pos[i][1] += vel[i][1] * dt
        pos[i][2] += vel[i][2] * dt

    return np.array(pos), np.array(vel)

# Ejecución única de prueba
pos_final_puro, vel_final_puro = simular_python_puro(
    posiciones_iniciales, velocidades_iniciales, masas_iniciales, G, DT, EPSILON
)

print("--- VARIANTE 1 LISTA ---")
print("Outcome (Suma de posiciones):", pos_final_puro.sum())


# ## Solucion 2: Vectorización Matricial mediante NumPy

# In[4]:


def simular_numpy_vectorizado(pos, vel, masas, g, dt, epsilon):
    # Creamos copias locales para no mutar los arreglos iniciales directamente
    pos_nueva = pos.copy()
    vel_nueva = vel.copy()

    # 1. Truco de Broadcasting: Expandimos dimensiones para forzar la grilla N x N
    # pos[:, np.newaxis, :]  -> Forma (N, 1, 3)
    # pos[np.newaxis, :, :]  -> Forma (1, N, 3)
    # r_ij será una matriz tridimensional de forma (N, N, 3) con todos los vectores distancia
    r_ij = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]

    # 2. Magnitud de la distancia al cuadrado + factor de suavizado por componente espacial
    # Sumamos a lo largo del último eje (eje de las coordenadas x, y, z)
    # dist_sq tendrá forma (N, N)
    dist_sq = np.sum(r_ij**2, axis=-1) + epsilon**2

    # 3. Calculamos la magnitud cúbica de la distancia: (dist_sq)^1.5
    dist_cubica = dist_sq**1.5

    # 4. Calculamos el escalar de la fuerza acumulada.
    # Expandimos las masas a (N, 1) y (1, N) para que se multipliquen par a par en forma de matriz (N, N)
    # Agregamos np.identity(N) de forma implícita o simplemente confiamos en que i=j dará distancia = epsilon,
    # y luego eliminamos la autofuerza multiplicando las diagonales por 0 para que no altere el sistema.
    f_escalar = g * masas[:, np.newaxis] * masas[np.newaxis, :] / dist_cubica

    # Rellenamos la diagonal con 0 para anular la fuerza de una partícula sobre sí misma (i == j)
    np.fill_diagonal(f_escalar, 0.0)

    # 5. Multiplicamos el escalar por cada componente del vector distancia r_ij
    # f_escalar[:, :, np.newaxis] extiende la matriz (N, N) a (N, N, 1) para multiplicar a (N, N, 3)
    # fuerzas_par_a_par tendrá forma (N, N, 3)
    fuerzas_par_a_par = f_escalar[:, :, np.newaxis] * r_ij

    # 6. Sumamos todas las fuerzas que actúan sobre cada partícula i (sumatoria sobre el eje j)
    # fuerzas_netas tendrá forma (N, 3)
    fuerzas_netas = np.sum(fuerzas_par_a_par, axis=1)

    # 7. Actualización cinemática (Integrador de Euler-Cromer)
    # aceleraciones = fuerzas_netas / masas (masas expandidas a (N, 1) para dividir las componentes x,y,z)
    aceleraciones = fuerzas_netas / masas[:, np.newaxis]

    vel_nueva += aceleraciones * dt
    pos_nueva += vel_nueva * dt

    return pos_nueva, vel_nueva

# Ejecución de prueba y validación del Outcome
pos_final_numpy, vel_final_numpy = simular_numpy_vectorizado(
    posiciones_iniciales, velocidades_iniciales, masas_iniciales, G, DT, EPSILON
)

print("--- VARIANTE 2 LISTA ---")
print("Outcome (Suma de posiciones):", pos_final_numpy.sum())


# ## Solucion 3: Compilación Estática mediante Cython

# In[5]:




# In[6]:


# Clonamos los datos iniciales para no arruinar las variables globales
pos_copia_cython = posiciones_iniciales.copy()
vel_copia_cython = velocidades_iniciales.copy()

# Ejecución de prueba
pos_final_cython, vel_final_cython = simular_cython_estatico(
    pos_copia_cython, vel_copia_cython, masas_iniciales.copy(), G, DT, EPSILON
)

print("--- VARIANTE 3 LISTA ---")
print("Outcome (Suma de posiciones):", pos_final_cython.sum())


# ## Solucion 4: Paralelismo Multi-hilo Nativo con Cython + OpenMP

# In[7]:




# In[8]:


# Clonamos datos frescos
pos_copia_omp = posiciones_iniciales.copy()
vel_copia_omp = velocidades_iniciales.copy()

# Ejecución de prueba
pos_final_omp, vel_final_omp = simular_cython_openmp(
    pos_copia_omp, vel_copia_omp, masas_iniciales.copy(), G, DT, EPSILON
)

print("--- VARIANTE 4 (OpenMP) LISTA ---")
print("Outcome (Suma de posiciones):", pos_final_omp.sum())


# ## Solucion 5: JIT en CPU vía JAX

# In[9]:


import jax
import jax.numpy as jnp

# El decorador mágico que le indica a XLA que compile toda la función a código de máquina
@jax.jit
def simular_jax_jit(pos, vel, masas, g, dt, epsilon):
    N = pos.shape[0]

    # 1. Broadcasting tridimensional (Igual que en NumPy)
    r_ij = pos[None, :, :] - pos[:, None, :]

    # 2. Distancia cuadrada y cúbica
    dist_sq = jnp.sum(r_ij**2, axis=-1) + epsilon**2
    dist_cubica = dist_sq**1.5

    # 3. Fuerza escalar par a par
    f_escalar = g * masas[:, None] * masas[None, :] / dist_cubica

    # 4. Inmutabilidad en JAX: En lugar de usar np.fill_diagonal (que muta el arreglo), 
    # usamos la sintaxis .at[].set() de JAX para crear un nuevo arreglo con la diagonal en 0.
    f_escalar = f_escalar.at[jnp.diag_indices(N)].set(0.0)

    # 5. Fuerzas vectoriales y fuerza neta
    fuerzas_par_a_par = f_escalar[:, :, None] * r_ij
    fuerzas_netas = jnp.sum(fuerzas_par_a_par, axis=1)

    # 6. Integración Cinemática (Creando nuevos arreglos en vez de +=)
    aceleraciones = fuerzas_netas / masas[:, None]
    vel_nueva = vel + aceleraciones * dt
    pos_nueva = pos + vel_nueva * dt

    return pos_nueva, vel_nueva


# In[10]:


# Convertimos explícitamente los datos iniciales al formato inmutable de JAX
pos_jax = jnp.array(posiciones_iniciales)
vel_jax = jnp.array(velocidades_iniciales)
masas_jax = jnp.array(masas_iniciales)

# Ejecución de prueba. 
# Nota: La PRIMERA ejecución siempre tarda un poco más porque aquí ocurre la compilación JIT.
pos_final_jax, vel_final_jax = simular_jax_jit(
    pos_jax, vel_jax, masas_jax, G, DT, EPSILON
)

# Forzamos la sincronización para asegurar que el hardware terminó
pos_final_jax.block_until_ready()

print("--- VARIANTE 5 (JAX JIT) LISTA ---")
print("Outcome (Suma de posiciones):", float(pos_final_jax.sum()))


# ## Solucion 6: RAY

# In[11]:


import ray
import math
import numpy as np

# Inicializamos Ray de forma segura para Jupyter (no falla si corres la celda dos veces)
if not ray.is_initialized():
    print("🚀 Inicializando Ray para N-Cuerpos...")
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    num_cpus = int(ray.cluster_resources().get('CPU', 1))
    print(f"✅ Ray inicializado. CPUs detectadas: {num_cpus}")

# 1. Definimos el "Worker" (Tarea Remota)
# El decorador @ray.remote convierte esta función en un proceso independiente
@ray.remote
def simular_chunk_n_cuerpos(pos_totales, vel_totales, masas_totales, g, dt, epsilon, start_idx, end_idx):
    # Extraemos solo las partículas que este núcleo debe calcular
    pos_chunk = pos_totales[start_idx:end_idx]
    vel_chunk = vel_totales[start_idx:end_idx]
    masas_chunk = masas_totales[start_idx:end_idx]

    # Cálculo vectorial de distancias (Chunk vs Todo el Universo)
    r_ij = pos_totales[np.newaxis, :, :] - pos_chunk[:, np.newaxis, :]
    dist_sq = np.sum(r_ij**2, axis=-1) + epsilon**2
    dist_cubica = dist_sq**1.5

    # Cálculo de fuerza escalar
    f_escalar = g * masas_chunk[:, np.newaxis] * masas_totales[np.newaxis, :] / dist_cubica

    # Anular la autofuerza. Calculamos el offset de la diagonal para este chunk específico.
    for i in range(end_idx - start_idx):
        f_escalar[i, start_idx + i] = 0.0

    fuerzas_par_a_par = f_escalar[:, :, np.newaxis] * r_ij
    fuerzas_netas = np.sum(fuerzas_par_a_par, axis=1)

    aceleraciones = fuerzas_netas / masas_chunk[:, np.newaxis]

    # Integración cinemática local
    vel_nueva = vel_chunk + aceleraciones * dt
    pos_nueva = pos_chunk + vel_nueva * dt

    return pos_nueva, vel_nueva

# 2. Definimos la función principal orquestadora (Para llamar en el Benchmark)
def simular_ray_distribuido(pos, vel, masas, g, dt, epsilon):
    N = pos.shape[0]

    # Estrategia de partición: Creamos el doble de chunks que CPUs para mejor balanceo
    num_cpus = int(ray.cluster_resources().get('CPU', 4))
    num_chunks = num_cpus * 2 
    chunk_size = math.ceil(N / num_chunks)

    # Subir las matrices globales al Almacén de Objetos (Memoria Compartida Zero-Copy)
    pos_ref = ray.put(pos)
    vel_ref = ray.put(vel)
    masas_ref = ray.put(masas)

    # Despachar las tareas asíncronas a los Workers
    futures = []
    for i in range(0, N, chunk_size):
        start_idx = i
        end_idx = min(i + chunk_size, N)
        futures.append(
            simular_chunk_n_cuerpos.remote(pos_ref, vel_ref, masas_ref, g, dt, epsilon, start_idx, end_idx)
        )

    # Recolectar resultados (Esto bloquea hasta que todos terminen)
    resultados = ray.get(futures)

    # Reensamblar los trozos en matrices completas
    pos_final = np.vstack([res[0] for res in resultados])
    vel_final = np.vstack([res[1] for res in resultados])

    return pos_final, vel_final


# In[12]:


# Ejecución de prueba y validación del Outcome
pos_final_ray, vel_final_ray = simular_ray_distribuido(
    posiciones_iniciales, velocidades_iniciales, masas_iniciales, G, DT, EPSILON
)

print("--- VARIANTE 6 (RAY) LISTA ---")
print("Outcome (Suma de posiciones):", pos_final_ray.sum())


# # BenchMarks

# In[13]:

def ejecutar_benchmark():
    # Lista principal para almacenar todas las filas del dataset
    datos_benchmark = []

    print("Iniciando Benchmarking Optimizado... \n")

    for n in N_values:
        print(f"-> Evaluando sistema con N = {n} partículas...")

        # Generar datos frescos y limpios para cada iteración
        pos_base = np.random.rand(n, 3)
        vel_base = np.random.rand(n, 3) * 0.1
        masas_base = np.random.rand(n) + 0.1

        # --- Estructura de Medición para variantes de CPU (Python, NumPy, Cython, Ray) ---
        # Potencia asumida por núcleo lógico, en Watts.
        # Justifícalo en el informe: TDP de tu CPU / nº de núcleos, asumiendo ~100% de uso
        # durante el cálculo (que es razonable para estos benchmarks, que saturan CPU).
        # Ej: un i7 de TDP 65W con 8 núcleos -> ~8 W/núcleo. Ajusta al CPU real que uses.
        POTENCIA_POR_NUCLEO_W = 10.0
        
        
        def _cpu_segundos_hijos():
            """Suma el tiempo de CPU (user+system) de todos los procesos hijos vivos.
            Necesario para RAY: a diferencia de OpenMP (que usa hilos DENTRO del mismo
            proceso, ya cubiertos por proceso_actual.cpu_times()), Ray reparte el trabajo
            en procesos del sistema operativo separados. Si no los sumamos aquí, su
            consumo de CPU queda invisible y el tiempo/energía de Ray saldría ~0.
            """
            total = 0.0
            for hijo in proceso_actual.children(recursive=True):
                try:
                    ct = hijo.cpu_times()
                    total += ct.user + ct.system
                except psutil.NoSuchProcess:
                    # El proceso hijo ya terminó entre que lo listamos y lo medimos
                    continue
            return total
        
        
        def medir_variante(nombre, func, args, usar_ctx=True):
            tracemalloc.start()
        
            cpu_antes = proceso_actual.cpu_times()
            hijos_antes = _cpu_segundos_hijos()
        
            t0 = time.perf_counter()
            func(*args)
            tiempo_ms = (time.perf_counter() - t0) * 1000
        
            cpu_despues = proceso_actual.cpu_times()
            hijos_despues = _cpu_segundos_hijos()
        
            cpu_segundos = (
                (cpu_despues.user - cpu_antes.user)
                + (cpu_despues.system - cpu_antes.system)
                + max(hijos_despues - hijos_antes, 0.0)
            )
        
            energia_j = cpu_segundos * POTENCIA_POR_NUCLEO_W
        
            _, pico_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        
            return tiempo_ms, pico_mem / (1024 * 1024), energia_j



        # # 1. Python Puro
        # t1, m1, e1 = medir_variante("Python", simular_python_puro, (pos_base.copy(), vel_base.copy(), masas_base.copy(), G, DT, EPSILON))
        # tiempo_base = t1
        # datos_benchmark.append({"N": n, "Variante": "1. Python Puro", "Tiempo (ms)": t1, "Speedup (x)": 1.0, "Memoria (MB)": m1, "Energia (J)": e1})

        # # 2. NumPy
        # t2, m2, e2 = medir_variante("NumPy", simular_numpy_vectorizado, (pos_base.copy(), vel_base.copy(), masas_base.copy(), G, DT, EPSILON))
        # datos_benchmark.append({"N": n, "Variante": "2. NumPy", "Tiempo (ms)": t2, "Speedup (x)": tiempo_base/t2, "Memoria (MB)": m2, "Energia (J)": e2})

        # # 3. Cython Estático
        # t3, m3, e3 = medir_variante("Cython", simular_cython_estatico, (pos_base.copy(), vel_base.copy(), masas_base.copy(), G, DT, EPSILON))
        # datos_benchmark.append({"N": n, "Variante": "3. Cython", "Tiempo (ms)": t3, "Speedup (x)": tiempo_base/t3, "Memoria (MB)": m3, "Energia (J)": e3})

        # # 4. Cython + OpenMP
        # t4, m4, e4 = medir_variante("CythonOMP", simular_cython_openmp, (pos_base.copy(), vel_base.copy(), masas_base.copy(), G, DT, EPSILON))
        # datos_benchmark.append({"N": n, "Variante": "4. OpenMP", "Tiempo (ms)": t4, "Speedup (x)": tiempo_base/t4, "Memoria (MB)": m4, "Energia (J)": e4})

        # --- 5. JAX JIT (Sincronización estricta) ---
        pos_jax, vel_jax, masas_jax = jnp.array(pos_base), jnp.array(vel_base), jnp.array(masas_base)
        # Warm-up
        _ = simular_jax_jit(pos_jax, vel_jax, masas_jax, G, DT, EPSILON)[0].block_until_ready()

        t0 = time.perf_counter()
        res = simular_jax_jit(pos_jax, vel_jax, masas_jax, G, DT, EPSILON)
        res[0].block_until_ready() # Bloquea hasta que la GPU/CPU termine el cálculo real
        t5 = (time.perf_counter() - t0) * 1000

        datos_benchmark.append({"N": n, "Variante": "5. JAX JIT", "Tiempo (ms)": t5, "Speedup (x)": tiempo_base/t5, "Memoria (MB)": np.nan, "Energia (J)": np.nan})

        # # 6. RAY
        # t6, m6, e6 = medir_variante("RAY", simular_ray_distribuido, (pos_base.copy(), vel_base.copy(), masas_base.copy(), G, DT, EPSILON))
        # datos_benchmark.append({"N": n, "Variante": "6. RAY", "Tiempo (ms)": t6, "Speedup (x)": tiempo_base/t6, "Memoria (MB)": m6, "Energia (J)": e6})

    df_resultados = pd.DataFrame(datos_benchmark)
    df_resultados.to_csv("resultados.csv", index=False)
    print(df_resultados.to_string())


    # # In[14]:


    # import matplotlib.pyplot as plt
    # import seaborn as sns

    # # Configuración visual general
    # plt.style.use('default')
    # sns.set_theme(style="whitegrid")

    # fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    # fig.suptitle('Análisis de Rendimiento HPC - Simulación N-Cuerpos', fontsize=18, fontweight='bold', y=0.98)

    # colores = ['#e63946', '#f4a261', '#2a9d8f', '#023e8a', '#9b5de5', '#ff006e']
    # marcadores = ['o', 's', '^', 'D', 'v', '*']

    # # 1. Cuadrante Superior Izquierdo: Tiempo vs N (Escala Logarítmica)
    # sns.lineplot(data=df_resultados, x='N', y='Tiempo (ms)', hue='Variante', 
    #             style='Variante', markers=marcadores, dashes=False, palette=colores, 
    #             ax=axs[0, 0], linewidth=2.5, markersize=8)
    # axs[0, 0].set_title('Tiempo de Ejecución vs Escala (Menos es Mejor)', fontsize=14)
    # axs[0, 0].set_yscale('log')
    # axs[0, 0].set_ylabel('Tiempo (ms) - LOG')

    # # 2. Cuadrante Superior Derecho: Speedup vs N
    # sns.lineplot(data=df_resultados, x='N', y='Speedup (x)', hue='Variante', 
    #             style='Variante', markers=marcadores, dashes=False, palette=colores, 
    #             ax=axs[0, 1], linewidth=2.5, markersize=8)
    # axs[0, 1].set_title('Aceleración Relativa a Python (Más es Mejor)', fontsize=14)
    # axs[0, 1].set_ylabel('Speedup (Multiplicador)')

    # # 3. Cuadrante Inferior Izquierdo: Consumo de Memoria vs N
    # sns.lineplot(data=df_resultados, x='N', y='Memoria (MB)', hue='Variante', 
    #             style='Variante', markers=marcadores, dashes=False, palette=colores, 
    #             ax=axs[1, 0], linewidth=2.5, markersize=8)
    # axs[1, 0].set_title('Peak Memory Footprint (Menos es Mejor)', fontsize=14)
    # axs[1, 0].set_yscale('log') # Escala logarítmica para diferenciar JAX/NumPy de Cython
    # axs[1, 0].set_ylabel('Memoria RAM Máxima (MB) - LOG')

    # # 4. Cuadrante Inferior Derecho: Consumo Energético vs N
    # sns.lineplot(data=df_resultados, x='N', y='Energia (J)', hue='Variante', 
    #             style='Variante', markers=marcadores, dashes=False, palette=colores, 
    #             ax=axs[1, 1], linewidth=2.5, markersize=8)
    # axs[1, 1].set_title('Costo Energético del Cálculo (Menos es Mejor)', fontsize=14)
    # axs[1, 1].set_yscale('log')
    # axs[1, 1].set_ylabel('Energía Consumida (Joules) - LOG')

    # # Ajustar las leyendas para que no estorben en los gráficos
    # for ax in axs.flat:
    #     ax.legend(title='', fontsize=9, loc='upper left')

    # plt.tight_layout()
    # plt.savefig("hpc_dashboard_completo.png", dpi=300, bbox_inches='tight')
    # plt.show()
    # return df_resultados


# In[ ]:

if __name__ == "__main__":
    ejecutar_benchmark()



