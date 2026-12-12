#!/bin/bash
#SBATCH --job-name=k3_manual
#SBATCH --account=alumnos
#SBATCH --qos=qosalumnos
#SBATCH --partition=stan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=1G
#SBATCH --time=00:10:00

set -eu

proyecto="$HOME/ACProyecto/ProyectoArquiComputadores"
matriz="$HOME/ACProyecto/matriz_Grupo83-Equipo-17.bin"
resultados="$HOME/ACProyecto/prueba_metricas/k3_$SLURM_JOB_ID"

mkdir -p "$resultados"
cd "$resultados"
test -r "$matriz"

gcc -o kernel3 "$proyecto/kernel3.c" -lm -fopenmp -O0
gcc -o kernel3opt1 "$proyecto/kernel3opt1.c" -lm -fopenmp -O0

export OMP_DYNAMIC=FALSE

echo "Nodo: $(hostname)"
echo "Trabajo: $SLURM_JOB_ID"
echo "Resultados: $resultados"

printf 'hilos\tversion\trepeticion\ttiempo_s\n' > tiempos.tsv

for hilos in 1 2 4 8 16; do
    export OMP_NUM_THREADS="$hilos"

    for repeticion in 1 2 3; do
        for version in kernel3 kernel3opt1; do
            salida="${version}_${hilos}h_r${repeticion}.out"
            echo "Ejecutando $version con $hilos hilo(s), repetición $repeticion"

            "./$version" "$matriz" > "$salida"
            awk -v h="$hilos" -v v="$version" -v r="$repeticion" \
                '/Tiempo total del kernel:/ {print h "\t" v "\t" r "\t" $5}' \
                "$salida" >> tiempos.tsv
        done
    done
done
