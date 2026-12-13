Arquitectura de Computadores — Grupo 83, equipo 17
Producto matriz-vector dispersa en formato CSC

1. Preparación en Avignon

Descomprimir la entrega de manera que este README, los siete ficheros .c
de los kernels, metricas.h, GeneraMatriz y los scripts Lanza*.sh estén
directamente en ~/ACProyecto/ProyectoArquiComputadores/. Mantener la
subcarpeta scripts/. Los scripts de pruebas utilizan estas rutas:

  Fuentes:    ~/ACProyecto/ProyectoArquiComputadores/
  Matriz:     ~/ACProyecto/matriz_Grupo83-Equipo-17.bin
  Resultados: ~/ACProyecto/prueba_metricas/

Desde la terminal del nodo de acceso:

  cd "$HOME/ACProyecto/ProyectoArquiComputadores"
  mkdir -p output "$HOME/ACProyecto/prueba_metricas"
  matriz="$HOME/ACProyecto/matriz_Grupo83-Equipo-17.bin"

Ejecutar los siguientes ejemplos desde esa carpeta. Si se abre otra
sesión SSH, repetir el cd y la asignación de la variable matriz.
Slurm abre los registros de los scripts Lanza*.sh en output/ antes de
ejecutarlos, por lo que este directorio debe existir al enviar el trabajo.

2. Matriz de entrada

Si la matriz del equipo ya está en la ruta indicada, pasar al apartado 3.
Para generarla por primera vez con el código de apoyo:

  chmod u+x GeneraMatriz
  sbatch --wait -A alumnos --qos=qosalumnos LanzaGenerador.sh Grupo83-Equipo-17

Tras completarse correctamente, colocar la matriz recién generada en la
ruta que esperan los scripts y comprobar que el fichero tiene contenido:

  mv -n matriz_Grupo83-Equipo-17.bin "$matriz"
  ls -lh "$matriz"

3. Compilación y ejecución de los kernels

Los scripts compilan con GCC, enlazan libm y OpenMP y mantienen -O0.
Cada kernel incluye metricas.h. Este es el comando que compila, por
ejemplo, la versión manual del kernel 3:

  gcc -o kernel3opt1 kernel3opt1.c -lm -fopenmp -O0

Para ejecutar los tres kernels originales instrumentados en Stan:

  sbatch -A alumnos --qos=qosalumnos -p stan -c 4 --mem=1G LanzaKernels.sh "$matriz"

El script fija OMP_NUM_THREADS=4. El kernel 1 es secuencial; el kernel 2
usa vectores privados y el kernel 3 usa actualizaciones atómicas. Slurm
escribe la salida y los errores en output/info_nodo_<ID>.out y .err.

Para ejecutar solo las dos optimizaciones del kernel 2 con cuatro hilos:

  sbatch -A alumnos --qos=qosalumnos -p stan -c 4 --mem=1G LanzaPrueba.sh "$matriz"

En ambos kernels paralelos, opt1 identifica el reparto manual y opt2 la
planificación OpenMP. Para ejecutar individualmente cualquier variante,
compilar el fichero correspondiente como en el ejemplo anterior y usar:

  srun -A alumnos --qos=qosalumnos -p stan -n 1 -c 2 --mem=1G -t 00:05:00 env OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE ./kernel3opt1 "$matriz"

4. Reproducir la batería final de la memoria

Cada envío de campana_final.sh compila y ejecuta seis variantes: kernel2,
kernel2opt1, kernel2opt2, kernel3, kernel3opt1 y kernel3opt2. Cada una se
ejecuta con 1, 2, 4, 8 y 16 hilos. El argumento es el número de repetición.
Desde la carpeta del proyecto, estos comandos envían tres trabajos
sucesivos a Stan (30 ejecuciones por trabajo, 90 en total):

  for rep in 1 2 3; do
      sbatch --wait scripts/campana_final.sh "$rep" || break
  done

Para enviar una sola repetición y recuperar el terminal inmediatamente,
usar, por ejemplo, sbatch scripts/campana_final.sh 1. Slurm devuelve el ID.
Para consultar cualquier trabajo, sustituir 12345 por su ID:

  sacct -j 12345 --format=JobID,State,ExitCode

La carpeta ~/ACProyecto/prueba_metricas/final_<ID>_r<rep>/ contiene:

  *.out        Tiempo total del kernel, tiempos y fallos de lectura L1D por hilo.
  *.perf       Energía del paquete de CPU y tiempo transcurrido del programa.
  resumen.tsv  Una cabecera y 30 filas con repetición, hilos, versión,
               tiempo del kernel, tiempo del programa, energía y potencia media.

La potencia media se calcula para cada ejecución como energía del paquete
(J) dividida por tiempo del programa (s). Para reproducir las medias,
agrupar las tres repeticiones por versión y número de hilos. Para L1D,
sumar primero los fallos de los hilos en cada .out y promediar después.

5. Pruebas específicas del kernel 3

Comparación del original y la optimización manual (tres repeticiones
con cada número de hilos). Las salidas y tiempos.tsv se guardan en
~/ACProyecto/prueba_metricas/k3_<ID>/:

  sbatch scripts/pruebas_kernel3_manual.sh

El barrido previo comparó dynamic,256, dynamic,512 y guided,512 con
cuatro hilos. Para que OMP_SCHEDULE seleccione una planificación distinta
en cada prueba, ese experimento requiere schedule(runtime). La versión
final de kernel3opt2.c fija schedule(dynamic, 256). Para reproducir el
barrido, preparar una copia separada del fuente y del script en la
carpeta compartida de pruebas:

  export FUENTES_BARRIDO
  FUENTES_BARRIDO=$(mktemp -d "$HOME/ACProyecto/prueba_metricas/fuentes_barrido_XXXXXX")
  cp metricas.h "$FUENTES_BARRIDO/"
  sed 's/schedule(dynamic, 256)/schedule(runtime)/' kernel3opt2.c > "$FUENTES_BARRIDO/kernel3opt2.c"
  sed 's|^proyecto=.*|proyecto="${FUENTES_BARRIDO:?}"|' scripts/barrido_k3_openmp.sh > "$FUENTES_BARRIDO/barrido.sh"
  sbatch --export=ALL "$FUENTES_BARRIDO/barrido.sh"

Este trabajo genera tiempos.tsv, medias.txt y las salidas individuales en
~/ACProyecto/prueba_metricas/barrido_k3_<ID>/. La campaña del apartado 4
utiliza siempre los fuentes finales del directorio del proyecto.
