#!/bin/bash
#SBATCH --job-name=ACProy
#SBATCH --partition=stan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:10:00
#SBATCH --output=./output/info_nodo_%j.out
#SBATCH --error=./output/info_nodo_%j.err

echo "=================================================="
echo "INFORMACIÓN DEL NODO ASIGNADO"
echo "=================================================="
echo "Nodo de ejecución : $(hostname)"
echo "ID del Trabajo     : $SLURM_JOB_ID"
echo "=================================================="
echo ""

# Verificar si el número de argumentos ($#) es igual a 0
if [ "$#" -eq 0 ]; then
    echo "Error: No se ha proporcionado ningún argumento de entrada." >&2
    echo "Uso: $0 nombre_matriz" >&2
    exit 1
fi

export OMP_NUM_THREADS=4

gcc -o kernel2opt1_$S kernel2opt1.c -lm -fopenmp -O0 -DS_PARTICION=$S
gcc -o kernel2opt2_$S kernel2opt2.c -lm -fopenmp -O0 -DS_PARTICION=$S

./kernel2opt1_$S $1
./kernel2opt2_$S $1

