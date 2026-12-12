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
    int M;              // Número de filas
    int N;              // Número de columnas
    size_t nnz;         // Número total de elementos no nulos
    int *col_ptr;       // Tamaño N + 1
    int *row_ind;       // Tamaño nnz
    double *values;     // Tamaño nnz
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

//Usamod esta funcion para conseguir el primer indice k de la porcion a
//--> ¿en que pos de values empieza mi porcion???
static int calcular_limite(int a, int base, int resto){
	int extra= resto;
	if (a<resto){
		extra = a;
	}
	return a*base + extra;
}

//Esta funcion nos permite buscar la clumna que tiene el elemento del indice k
//-->¿si empezamoos en ese k, que xj tenemos que leer ?
static int buscar_columna(const CSCMatrix *mat, int k){
	int izq = 0;
	int der = mat->N;

	while (izq<der) {
		int medio = izq+ (der-izq)/2;

		if (mat->col_ptr[medio+1] <= k){
			izq = medio+1;
		} else {
			der = medio;
		}
	}
	return izq;
}

// =================================================================
// KERNELS DE MULTIPLICACIÓN MATRIZ-VECTOR CON MEDIDA POR HILO
// =================================================================

// 3. SpMV OpenMP Atomic

// Incluimos también estadisticas y hilos para poder imprimir las métricas.
void spmv_csc_openmp_atomic(const CSCMatrix *mat, const double *x, double *y,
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
	//antes solo el primer hilo consultaba cuantos hiloos habia para
	// imprimir el dato
	//ahora hacemos que cada hilo conozca el tmñ del equipo y asi puede 
	//usarlo para calcular el reparto
        int id = omp_get_thread_num();
	int n_threads = omp_get_num_threads();

        if (id == 0) {
            *n_hilos_usados = n_threads;
        }

        // Cada hilo abre su propio contador dentro de la region paralela.
        int fd_l1_miss = perf_abrir_l1_miss();
        perf_iniciar(fd_l1_miss);
        double inicio_calculo = omp_get_wtime();

	int base = mat->nnz /n_threads;
	int resto = mat->nnz % n_threads;

        #pragma omp for schedule(static) nowait
	for (int a = 0; a<n_threads; a++){
		int inicio = calcular_limite(a, base, resto);
		int fin = calcular_limite(a+1, base, resto);
		if (inicio == fin) {
			continue;
		}

		int primera_columna = buscar_columna(mat, inicio);

		for (int j = primera_columna; j< N && mat ->col_ptr[j] < fin; j++) {
			double x_j = x[j];
			int start = mat->col_ptr[j];
			int end = mat->col_ptr[j+1];

			//procesamos solo la parte de la columna que cae en 
			// la prorcion
			if (start<inicio) {
				start = inicio;
			}
			if (end > fin) {
				end = fin;
			}

			for (int k = start; k<end; k++){
				int row = mat->row_ind[k];

				for (int l=1; l<100; l++) {
					#pragma omp atomic
					y[row] += mat-> values[k]*x_j/l;
				}
			}
		}
	}
        // nowait evita incluir la barrera final en el tiempo de calculo.
        double t_calculo = omp_get_wtime() - inicio_calculo;
        long long fallos_l1 = perf_parar(fd_l1_miss);
        perf_cerrar(fd_l1_miss);

        estadisticas[id].t_calculo = t_calculo;
        estadisticas[id].t_extra = 0.0;
        estadisticas[id].fallos_l1 = fallos_l1;
    }
}

// =================================================================
// EVALUACIÓN DE BENCHMARK
// =================================================================

void execute_benchmark(const char *filename) {
    CSCMatrix *mat = load_csc_matrix_bin(filename);
    if (!mat) return;

    int num_threads = omp_get_max_threads();

    printf("=========================================================\n");
    printf(" Procesando: %s\n", filename);
    printf(" Dimensiones: %d x %d | NNZ: %lu\n", mat->M, mat->N, mat->nnz);
    printf(" Hilos OpenMP disponibles: %d\n", num_threads);
    printf("=========================================================\n");

    double *x = (double*)malloc(mat->N * sizeof(double));
    double *y_seq = (double*)malloc(mat->M * sizeof(double));
    double *y_omp = (double*)malloc(mat->M * sizeof(double));

    for (int j = 0; j < mat->N; j++) {
        x[j] = 1.0;
    }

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

    //Empezamos a medir el tiempo total
    double inicio_total = omp_get_wtime();
    // 3. Ejecución OpenMP Atomic
    spmv_csc_openmp_atomic(mat, x, y_omp, estadisticas, &n_hilos_usados);
    double t_total = omp_get_wtime() - inicio_total;

    printf(" Hilos OpenMP utilizados: %d\n", n_hilos_usados);

    imprimir_estadisticas("SPMV OpenMP con operaciones atomicas:", estadisticas,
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
    else{
        printf("\n Número de argumento incorrecto \n");
        printf(" Uso:  ./kernel3  nombre_matriz \n\n");
    }

    return 0;
}
