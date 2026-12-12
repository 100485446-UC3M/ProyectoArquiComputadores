#!/bin/bash
#SBATCH --job-name=AC_final
#SBATCH --account=alumnos
#SBATCH --qos=qosalumnos
#SBATCH --partition=stan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=1G
#SBATCH --time=00:10:00

set -eu
export LC_ALL=C
export OMP_DYNAMIC=FALSE

rep=${1:?Falta el numero de repeticion}
proyecto="$HOME/ACProyecto/ProyectoArquiComputadores"
matriz="$HOME/ACProyecto/matriz_Grupo83-Equipo-17.bin"
destino="$HOME/ACProyecto/prueba_metricas/final_${SLURM_JOB_ID}_r${rep}"

mkdir -p "$destino"
cd "$destino"
test -r "$matriz"

versiones=(kernel2 kernel2opt1 kernel2opt2 kernel3 kernel3opt1 kernel3opt2)

for version in "${versiones[@]}"; do
    gcc -o "$version" "$proyecto/$version.c" -lm -fopenmp -O0
done

echo "Nodo: $(hostname) | Trabajo: $SLURM_JOB_ID | Repetición: $rep"
printf 'rep\thilos\tversion\tkernel_s\tprograma_s\tenergia_pkg_J\tpotencia_media_W\n' > resumen.tsv

for hilos in 1 2 4 8 16; do
    export OMP_NUM_THREADS="$hilos"

    for version in "${versiones[@]}"; do
        nombre="${version}_${hilos}h"
        echo "Ejecutando $nombre"

        perf stat --no-big-num -a -e power/energy-pkg/ -o "$nombre.perf" \
            "./$version" "$matriz" > "$nombre.out"

        awk -v r="$rep" -v h="$hilos" -v v="$version" '
            /Tiempo total del kernel:/ { kernel = $5 }
            /Joules/ && /energy-pkg/  { energia = $1 }
            /seconds time elapsed/     { duracion = $1 }
            END {
                if (kernel <= 0 || energia <= 0 || duracion <= 0) {
                    print "Revisar medición: " v ", " h " hilos" > "/dev/stderr"
                    exit 1
                }
                printf "%d\t%d\t%s\t%.6f\t%.6f\t%.2f\t%.2f\n",
                       r, h, v, kernel, duracion, energia, energia / duracion
            }' "$nombre.out" "$nombre.perf" >> resumen.tsv
    done
done

