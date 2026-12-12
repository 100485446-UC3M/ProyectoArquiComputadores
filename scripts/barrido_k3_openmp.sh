#!/bin/bash
#SBATCH --job-name=k3_barrido
#SBATCH --account=alumnos
#SBATCH --qos=qosalumnos
#SBATCH --partition=stan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=1G
#SBATCH --time=00:05:00

set -eu

proyecto="$HOME/ACProyecto/ProyectoArquiComputadores"
matriz="$HOME/ACProyecto/matriz_Grupo83-Equipo-17.bin"
resultados="$HOME/ACProyecto/prueba_metricas/barrido_k3_$SLURM_JOB_ID"

mkdir -p "$resultados"
cd "$resultados"
test -r "$matriz"
gcc -o kernel3opt2 "$proyecto/kernel3opt2.c" -lm -fopenmp -O0

export LC_ALL=C
export OMP_NUM_THREADS=4
export OMP_DYNAMIC=FALSE

echo "Nodo: $(hostname) | Trabajo: $SLURM_JOB_ID"
printf 'planificacion\trepeticion\ttiempo_kernel_s\n' > tiempos.tsv

for repeticion in 1 2 3; do
    for plan in dynamic,256 dynamic,512 guided,512; do
        export OMP_SCHEDULE="$plan"
        nombre="${plan/,/_}_r${repeticion}"

        perf stat -a -e power/energy-pkg/ -o "$nombre.perf" \
            ./kernel3opt2 "$matriz" > "$nombre.out"

        awk -v p="$plan" -v r="$repeticion" \
            '/Tiempo total del kernel:/ {print p "\t" r "\t" $5}' \
            "$nombre.out" >> tiempos.tsv
    done
done

awk 'NR > 1 {suma[$1] += $3; n[$1]++}
     END {
         for (p in suma)
             printf "%s\t%.6f s\t%d repeticiones\n", p, suma[p]/n[p], n[p]
     }' tiempos.tsv | sort -k2,2n > medias.txt

cat medias.txt
