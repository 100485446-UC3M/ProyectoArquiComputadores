#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <omp.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <stdint.h>
#include "metricas.h"

// =================================================================
// ESTRUCTURA DE MATRIZ CSC Y LECTURA
// =================================================================

typedef struct {
    int M;              // Numero de filas
    int N;              // Numero de columnas
    size_t nnz;         // Numero total de elementos no nulos
    int *col_ptr;       // Tamano N + 1
    int *row_ind;       // Tamano nnz
    double *values;     // Tamano nnz
} CSCMatrix;

CSCMatrix* load_csc_matrix_bin(const char *filename) {
    FILE *f = fopen(filename, "rb");
    if (!f) {
        printf("Error: No se pudo abrir el archivo '%s'\n", filename);
        return NULL;
    }

    CSCMatrix *mat = (CSCMatrix*)malloc(sizeof(CSCMatrix));

    if (fread(&mat->M, sizeof(int), 1, f) != 1 ||
        fread(&mat->N, sizeof(int), 1, f) != 1 ||
        fread(&mat->nnz, sizeof(size_t), 1, f) != 1) {
        free(mat);
        fclose(f);
        return NULL;
    }

    mat->col_ptr = (int*)malloc((mat->N + 1) * sizeof(int));
    mat->row_ind = (int*)malloc(mat->nnz * sizeof(int));
    mat->values = (double*)malloc(mat->nnz * sizeof(double));

    fread(mat->col_ptr, sizeof(int), mat->N + 1, f);
    fread(mat->row_ind, sizeof(int), mat->nnz, f);
    fread(mat->values, sizeof(double), mat->nnz, f);

    fclose(f);
    return mat;
}

void free_csc_matrix(CSCMatrix *mat) {
    if (mat) {
        free(mat->col_ptr);
        free(mat->row_ind);
        free(mat->values);
        free(mat);
    }
}

// =================================================================
// KERNEL2 ORIGINAL CON MEDICIONES POR HILO
// =================================================================

// Conservamos los bucles, schedule(static), nowait y critical originales.
// t_calculo: tiempo del recorrido de las columnas asignadas al hilo.
// t_extra: espera para entrar en critical y suma del vector local en y.
// fallos_l1: fallos de lectura L1D durante el recorrido de calculo.
// La inicializacion, las reservas y liberaciones y la gestion de Perf
// se incluyen en el tiempo total de la rutina, medido por el llamador.
void spmv_csc_openmp_local(const CSCMatrix *mat, const double *x, double *y,
                           EstadisticasHilo *estadisticas,
                           int *n_hilos_usados) {
    int M = mat->M;
    int N = mat->N;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        y[i] = 0.0;
    }

    #pragma omp parallel
    {
        int id = omp_get_thread_num();
        if (id == 0) {
            // Solo escribe el hilo 0. El llamador lee tras finalizar parallel.
            *n_hilos_usados = omp_get_num_threads();
        }

        double *y_local = (double*)calloc(M, sizeof(double));
        if (M > 0 && y_local == NULL) {
            perror("calloc y_local");
            exit(EXIT_FAILURE);
        }

        // Al abrirlo dentro de parallel, cada hilo mide sus propios accesos.
        int fd_l1_miss = perf_abrir_l1_miss();
        perf_iniciar(fd_l1_miss);
        double inicio_calculo = omp_get_wtime();

        #pragma omp for schedule(static) nowait
        for (int j = 0; j < N; j++) {
            double x_j = x[j];
            int start = mat->col_ptr[j];
            int end = mat->col_ptr[j + 1];

            for (int k = start; k < end; k++) {
                int row = mat->row_ind[k];
                for (int l = 1; l < 100; l++) {
                    y_local[row] += mat->values[k] * x_j / l;
                }
            }
        }

        // nowait permite medir el trabajo de este hilo sin esperar al resto.
        double t_calculo = omp_get_wtime() - inicio_calculo;
        long long fallos_l1 = perf_parar(fd_l1_miss);
        perf_cerrar(fd_l1_miss);

        // El reloj arranca ANTES de critical para incluir la espera de entrada.
        double inicio_extra = omp_get_wtime();

        #pragma omp critical
        {
            for (int i = 0; i < M; i++) {
                y[i] += y_local[i];
            }
        }

        double t_extra = omp_get_wtime() - inicio_extra;

        free(y_local);

        // Cada hilo escribe en su propia posicion del array de estadisticas.
        estadisticas[id].t_calculo = t_calculo;
        estadisticas[id].t_extra = t_extra;
        estadisticas[id].fallos_l1 = fallos_l1;
    }
}

// =================================================================
// EJECUCION Y PRESENTACION DE LAS MEDIDAS
// =================================================================

void execute_benchmark(const char *filename) {
    CSCMatrix *mat = load_csc_matrix_bin(filename);
    if (!mat) return;

    int num_threads = omp_get_max_threads();

    printf("=========================================================\n");
    printf(" Procesando: %s\n", filename);
    printf(" Dimensiones: %d x %d | NNZ: %zu\n", mat->M, mat->N, mat->nnz);
    printf(" Hilos OpenMP disponibles: %d\n", num_threads);
    printf("=========================================================\n");

    double *x = (double*)malloc(mat->N * sizeof(double));
    double *y_seq = (double*)malloc(mat->M * sizeof(double));
    double *y_omp = (double*)malloc(mat->M * sizeof(double));

    for (int j = 0; j < mat->N; j++) {
        x[j] = 1.0;
    }

    // Reservamos una entrada para cada hilo posible del siguiente equipo.
    EstadisticasHilo *estadisticas =
        (EstadisticasHilo*)calloc(num_threads, sizeof(EstadisticasHilo));

    if (estadisticas == NULL) {
        perror("calloc estadisticas");
        free(x);
        free(y_seq);
        free(y_omp);
        free_csc_matrix(mat);
        exit(EXIT_FAILURE);
    }

    int n_hilos_usados = 0;

    // Incluye toda la rutina; excluye cargar el archivo y preparar los datos.
    double inicio_total = omp_get_wtime();
    spmv_csc_openmp_local(mat, x, y_omp, estadisticas, &n_hilos_usados);
    double t_total = omp_get_wtime() - inicio_total;

    printf(" Hilos OpenMP utilizados: %d\n", n_hilos_usados);

    imprimir_estadisticas("SPMV OpenMP con vectores locales:", estadisticas,
                          n_hilos_usados, t_total);

    free(estadisticas);
    free(x);
    free(y_seq);
    free(y_omp);
    free_csc_matrix(mat);
}

int main(int argc, char *argv[]) {
    if (argc > 1) {
        execute_benchmark(argv[1]);
        return 0;
    }

    printf("\n Numero de argumento incorrecto \n");
    printf(" Uso: ./kernel2m nombre_matriz \n\n");
    return 0;
}
