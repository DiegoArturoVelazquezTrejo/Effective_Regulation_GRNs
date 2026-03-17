import numpy as np
import pandas as pd
import random
from sklearn.preprocessing import QuantileTransformer
import numpy as np
import math 
import concurrent.futures
import os
import warnings

# Eliminar los warnings
warnings.filterwarnings("ignore")

# Función que normaliza dos dataframes por cuantiles y los separa
def normalizar_por_cuantiles(dataframe_control, mutacion_i):
    # Convertir los nombres de las columnas a cadenas
    dataframe_control.columns = dataframe_control.columns.astype(str)
    mutacion_i.columns = mutacion_i.columns.astype(str)

    # Concatenar los dataframes control y mutado a lo largo de las columnas
    df_concatenado = pd.concat([dataframe_control, mutacion_i], axis=1)
    
    # Crear el transformador de cuantiles
    qt = QuantileTransformer(output_distribution='uniform', random_state=0)
    
    # Ajustar y transformar el dataframe concatenado
    df_concatenado_normalizado = pd.DataFrame(qt.fit_transform(df_concatenado),
                                                index=df_concatenado.index, 
                                                columns=df_concatenado.columns)
    
    # Separar de nuevo el dataframe normalizado en control y mutación
    dataframe_control_normalizado = df_concatenado_normalizado.iloc[:, :dataframe_control.shape[1]]
    mutacion_i_normalizado = df_concatenado_normalizado.iloc[:, dataframe_control.shape[1]:]
    
    return dataframe_control_normalizado, mutacion_i_normalizado

# Función para calcular zscore-robusto 
def calcular_zscore_robusto(control_vec, mutado_vec):
    # Calcular la mediana del vector de control
    mediana_control = np.median(control_vec)
    # Calcular el IQR (rango intercuartílico) del vector de control
    q75, q25 = np.percentile(control_vec, [75, 25])
    iqr_control = q75 - q25
    # Si el IQR es 0, retornar 0
    if iqr_control == 0:
        return 0
    # Calcular el Z-Score robusto para la condición mutada
    zscore_robusto = (np.median(mutado_vec) - mediana_control) / (iqr_control / 1.349)
    return zscore_robusto

# Función para realizar un knock-down de un gen en el sistema
def knock_down_out_gen(c2, ex_inicial, gen_alterado, alpha, T, knock_out = False):
    
    # Inicializar el historial y el estado inicial de ex
    historial = []
    deltas = []
    ex = ex_inicial.copy()
    historial.append(ex)

    ex[gen_alterado] = (alpha) * ex[gen_alterado]
    
    # Iterar sobre el tiempo
    for t in range(1, T+1):
        ex_next = np.ones(len(ex_inicial))  # Inicializar el siguiente estado con 1
        
        for i in range(len(ex_inicial)):
            reguladores = c2[i]
                
            # Calcular el producto de las funciones reguladoras
            f_prod = 1
            for regulador in reguladores:
                f = A / (1 + np.exp(B - C * ex[abs(regulador)])) + 1
                if regulador < 0:
                    f = 1 / f
                if knock_out and abs(regulador) == gen_alterado:
                    # En este caso es un knock-out
                    f = 1
                f_prod *= f
            ex_next[i] = f_prod
        
        # Modificar la expresión del gen alterado con un knock-down
        ex_next[gen_alterado] = (alpha) * ex_next[gen_alterado]
        
        historial.append(ex_next)
        delta = np.median(np.abs(ex - ex_next))
        deltas.append(delta)
        
        ex = ex_next  # Actualizar el estado actual

    # Convertir el historial en un DataFrame para procesarlo
    historial_df = pd.DataFrame(historial).transpose()  # Transponer para tener los genes como filas y los tiempos como columnas
    return historial_df, deltas

# Definir la función que calcula las distancias de wasserstein para una mutación en paralelo
def calcular_z_distances(i, mutacion, N):
    # Leer la mutación i
    mutacion_i = knock_down_out_gen(c2, ex_inicial, i, mutacion, T, knock_out=False)[0]
    # Normalizar ambos dataframes (control y mutación)
    dataframe_control_normalizado, mutacion_i = normalizar_por_cuantiles(dataframe_control, mutacion_i)
    
    # Realizar el cálculo de la distancia de wasserstein para cada gen (fila)
    w_scores = []
    for j in range(N):
        if j == i:
            # Si es el mismo gen que ha sido mutado, establecer la distancia como -infinito para evitar el efecto
            w_scores.append(-math.inf)
        else:
            try: 
                # Calcular la distancia de Wasserstein entre las dos distribuciones
                wscore = calcular_zscore_robusto(dataframe_control_normalizado.iloc[j, :], mutacion_i.iloc[j, :])
            except: 
                wscore = -math.inf
            w_scores.append(wscore)
    return w_scores

# ------------------ Código principal ------------------ #

# Parámetros
N = 1000  # Número de genes
T = 400  # Número de pasos de tiempo
minreg = 18  # Mínimo de reguladores por gen
epsilon = 0.05  # Umbral para detectar "frozen nodes"
FrIn = 0.45  # Fracción de reguladores inhibitorios
A = 5
B = 5
C = 1
margen_aleatorio = 10  # Rango aleatorio para las expresiones iniciales
alpha_mutacion = 0.01  # Factor de mutación

# ------------------ Generación de la red de regulación ------------------ #
import sys 

# La variable ciclo será un parámetro que se le pase al archivo pipeline.py de la forma: python3 pipeline.py {ciclo}
ciclo = int(sys.argv[1])

print(f"Generando la red de regulación red {ciclo}...")

# Creamos el directorio red{ciclo}
if not os.path.exists(f"red{ciclo}"):
    os.makedirs(f"red{ciclo}")

# Vamos a generar un archivo readme.txt en donde pongamos todos los parámetros de la simulación
with open(f"red{ciclo}/readme.txt", "w") as f:
    f.write(f"Parámetros de la simulación:\n")
    f.write(f"N: {N}\n")
    f.write(f"T: {T}\n")
    f.write(f"minreg: {minreg}\n")
    f.write(f"epsilon: {epsilon}\n")
    f.write(f"FrIn: {FrIn}\n")
    f.write(f"A: {A}\n")
    f.write(f"B: {B}\n")
    f.write(f"C: {C}\n")
    f.write(f"margen_aleatorio: {margen_aleatorio}\n")
    f.write(f"alpha_mutacion: {alpha_mutacion}\n")
    
# --------------------------------------------------------------------

frozen_nodes = 100  # Número inicial de nodos "congelados"

intento = 1

# Ciclo mientras haya más de 10 "frozen nodes"
while frozen_nodes > 10:
    print(f"Intento {intento} de generar una red válida...")
    intento += 1 
    # Inicializar la cantidad de reguladores por gen
    c = np.zeros(N, dtype=int)
    for i in range(N):
        c[i] = minreg + round(1 / (np.random.uniform() ** (1 / 2)))
        while c[i] > N:
            c[i] = minreg + round(1 / (np.random.uniform() ** (1 / 2)))

    # Inicializar la lista de reguladores para cada gen
    c2 = {i: [] for i in range(N)}

    for i in range(N):
        lista_numeros = list(range(N))
        random.shuffle(lista_numeros)  # Permutar la lista de números
        for j in range(c[i]):
            r = 1
            if np.random.uniform() < FrIn:
                r = -1
            regulador = lista_numeros[j]
            # Evitar que un gen sea su propio regulador
            if regulador == i:
                regulador = lista_numeros[N - j - 1]
            c2[i].append(regulador * r)

    # Inicializar historial y deltas
    historial = {}
    deltas = []
    ex = np.random.uniform(0, margen_aleatorio, N)
    historial["t-0"] = ex

    # Evolución temporal
    for t in range(1, T+1):
        ex_next = np.ones(N)
        for i in range(N):
            reguladores = c2[i]
            for regulador in reguladores:
                f = (A / (1 + np.exp(B - C * ex[abs(regulador)])) + 1)
                if regulador < 0:
                    f = 1 / f
                ex_next[i] *= f

        historial[f"t-{t}"] = ex_next
        delta = np.median(np.abs(ex - ex_next))
        deltas.append(delta)
        ex = ex_next

    # Convertir historial a DataFrame
    historial_df = pd.DataFrame(historial)
    
    # Últimos 10 pasos de tiempo
    historial_df_r = historial_df.iloc[:, -10:]
    
    # Calcular la desviación estándar por gen
    sd_genes = historial_df_r.std(axis=1)
    
    # Calcular el porcentaje de "frozen nodes"
    frozen_nodes = (np.sum(sd_genes < epsilon) / N) * 100

# Valores iniciales de las expresiones de los genes
ex_inicial = historial_df.iloc[:, 0]

# --------------------------------------------------------------------
# Generamos la red original c2 en un dataframe 
c2_df = {"ReguladorDirecto":[], "BlancoDirecto":[], "Signo":[]}
for i in range(N): 
    reguladoresDirectos = c2[i]
    for regulador in reguladoresDirectos: 
        if regulador < 0:
            c2_df["Signo"].append(-1)
        else:
            c2_df["Signo"].append(1)
        c2_df["ReguladorDirecto"].append(abs(regulador))
        c2_df["BlancoDirecto"].append(i)

c2_df = pd.DataFrame(c2_df)
c2_df.to_csv(f"red{ciclo}/red_directa.csv", index = False, header = True)

# --------------------------------------------------------------------

dataframe_control, deltas = knock_down_out_gen(c2, ex_inicial, 1, 1, T, knock_out=False)

# --------------------------------------------------------------------

dataframe_control.to_csv(f"red{ciclo}/dataframe_control.csv", index = False, header = True)

# --------------------------------------------------------------------
# Crear la matriz de distancias de wasserstein de tamaño N x N
alpha_mutacion = 0.01 # Factor de mutación

w_values_mat = np.zeros((N, N))

# Definir una función explícita en lugar de usar lambda
def calcular_z_distances_parallel(i):
    return calcular_z_distances(i, alpha_mutacion, N)

# Ejecutar el cómputo en paralelo utilizando ProcessPoolExecutor
with concurrent.futures.ProcessPoolExecutor() as executor:
    # Enviar las tareas a ejecutarse en paralelo (mutación en el 10)
    resultados = list(executor.map(calcular_z_distances_parallel, range(N)))


# Convertir los resultados en una matriz y actualizar w_values_mat
w_values_mat = np.array(resultados).T  # Transponer la matriz para que coincida con el formato original

# Establecer la diagonal como infinito para evitar comparaciones con el mismo gen mutado
np.fill_diagonal(w_values_mat, -math.inf)

# Crear un dataframe con los wasserstein-scores
perturbaciones = pd.DataFrame(w_values_mat)

# --------------------------------------------------------------------

perturbaciones = perturbaciones.T
# Agregamos una columna al inicio de symbol y que sea de 0:N
perturbaciones['symbol'] = range(0, len(perturbaciones))
# Movemos la columna symbol a la primera columna
cols = perturbaciones.columns.tolist()
cols = cols[-1:] + cols[:-1]
perturbaciones = perturbaciones[cols]
perturbaciones.to_csv(f"red{ciclo}/perturbaciones.csv", index = False, header = True)