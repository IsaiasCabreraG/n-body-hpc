import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport sqrt
from cython.parallel import prange

@cython.boundscheck(False)
@cython.wraparound(False)
def simular_cython_estatico(double[:, :] pos, double[:, :] vel, double[:] masas, 
                            double g, double dt, double epsilon):
    
    # 1. Declaración estricta de tipos para variables de control e índices
    cdef int N = pos.shape[0]
    cdef int i, j
    
    # Crear un arreglo de NumPy para almacenar las fuerzas netas y pasarlo a un Memoryview de C
    fuerzas_np = np.zeros((N, 3), dtype=np.float64)
    cdef double[:, :] fuerzas = fuerzas_np
    
    # Variables temporales para la matemática interna (evita re-asignaciones en memoria)
    cdef double rx, ry, rz
    cdef double dist_sq, dist_cubica, f_escalar
    cdef double ax, ay, az

    # 2. Bucles anidados de cálculo par a par a velocidad de C puro
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
                
            # Distancia por componente
            rx = pos[j, 0] - pos[i, 0]
            ry = pos[j, 1] - pos[i, 1]
            rz = pos[j, 2] - pos[i, 2]
            
            # Magnitud cúbica usando la función sqrt nativa de C (libc)
            dist_sq = rx*rx + ry*ry + rz*rz + epsilon*epsilon
            dist_cubica = dist_sq * sqrt(dist_sq)
            
            # Fuerza escalar neta
            f_escalar = g * masas[i] * masas[j] / dist_cubica
            
            # Acumular vectores de fuerza
            fuerzas[i, 0] += f_escalar * rx
            fuerzas[i, 1] += f_escalar * ry
            fuerzas[i, 2] += f_escalar * rz

    # 3. Integrador de Euler-Cromer optimizado en memoria
    # Modificamos directamente sobre el Memoryview recibido (afectará los arreglos de entrada)
    for i in range(N):
        ax = fuerzas[i, 0] / masas[i]
        ay = fuerzas[i, 1] / masas[i]
        az = fuerzas[i, 2] / masas[i]
        
        vel[i, 0] += ax * dt
        vel[i, 1] += ay * dt
        vel[i, 2] += az * dt
        
        pos[i, 0] += vel[i, 0] * dt
        pos[i, 1] += vel[i, 1] * dt
        pos[i, 2] += vel[i, 2] * dt
        
    return np.asarray(pos), np.asarray(vel)


def simular_cython_openmp(double[:, :] pos, double[:, :] vel, double[:] masas, 
                          double g, double dt, double epsilon):
    
    cdef int N = pos.shape[0]
    cdef int i, j
    
    # Arreglo de fuerzas inicializado en ceros
    fuerzas_np = np.zeros((N, 3), dtype=np.float64)
    cdef double[:, :] fuerzas = fuerzas_np
    
    # ATENCIÓN AQUÍ: Cuando usas prange, las variables temporales definidas DENTRO
    # de la función pero FUERA del bucle son "compartidas" por todos los hilos, 
    # lo cual causaría colisiones de memoria masivas (Race conditions).
    # Debemos asegurar que Cython considere estas variables locales y PRIVADAS 
    # para cada hilo declarándolas en la misma línea o dejándolas explícitas.
    # Afortunadamente, Cython deduce automáticamente que si reasignas una variable 
    # dentro del `prange`, debe ser privada por cada hilo.
    cdef double rx, ry, rz, dist_sq, dist_cubica, f_escalar, ax, ay, az

    # 1. LA MAGIA OCURRE AQUÍ: Sustituimos el "range" normal por "prange" con "nogil=True"
    # OpenMP repartirá automáticamente las iteraciones (bloques de N partículas)
    # entre todos los núcleos disponibles en tu procesador.
    for i in prange(N, nogil=True):
        for j in range(N):
            if i == j:
                continue
                
            rx = pos[j, 0] - pos[i, 0]
            ry = pos[j, 1] - pos[i, 1]
            rz = pos[j, 2] - pos[i, 2]
            
            dist_sq = rx*rx + ry*ry + rz*rz + epsilon*epsilon
            dist_cubica = dist_sq * sqrt(dist_sq)
            
            f_escalar = g * masas[i] * masas[j] / dist_cubica
            
            # Acumular vectores de fuerza
            fuerzas[i, 0] += f_escalar * rx
            fuerzas[i, 1] += f_escalar * ry
            fuerzas[i, 2] += f_escalar * rz

    # 2. El segundo bucle (Integración cinemática) no es el cuello de botella (es O(N), no O(N^2)).
    # Sin embargo, también lo paralelizamos por coherencia estructural.
    for i in prange(N, nogil=True):
        ax = fuerzas[i, 0] / masas[i]
        ay = fuerzas[i, 1] / masas[i]
        az = fuerzas[i, 2] / masas[i]
        
        vel[i, 0] += ax * dt
        vel[i, 1] += ay * dt
        vel[i, 2] += az * dt
        
        pos[i, 0] += vel[i, 0] * dt
        pos[i, 1] += vel[i, 1] * dt
        pos[i, 2] += vel[i, 2] * dt
        
    return np.asarray(pos), np.asarray(vel)