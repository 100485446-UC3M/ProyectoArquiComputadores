// En este archivo de cabcera vamos a definir los valores que necesitamos para poder análizar el rendimiento.

// Nos permite llamar a las funciones desde otros ficheros.
#ifndef MEDICION_H
#define MEDICION_H


#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>

#include <linux/perf_event.h>

#define MAX_HILOS 256 //Control sobre el número de hilos

// Esta estructura nos muestra las métricas del hilo
typedef struct {
    double   t_calculo;   // segundos en la parte de cálculo              
    double   t_extra;     // segundos en otras secciones, como critical.
    long long fallos_l1;  // fallos de lectura L1D en la parte de cálculo
    char     pad[64 - 2 * sizeof(double) - sizeof(long long)];
} EstadisticasHilo;

// Esta estructura nos permite medir el tiempo sin utilizar OpenMP
static inline double tiempo_ahora(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Esta función nos muestra la cantidad de fallos de la caché L1D
static inline int perf_abrir_l1_miss(void){
    struct perf_event_attr pe; // Esta estrucutra está definida en perf_event.h
    memset(&pe, 0, sizeof(pe)); // Inicializamos todo a 0
    pe.type           = PERF_TYPE_HW_CACHE; // Indicamos que queremos medir un evento de la caché hardware
    pe.size           = sizeof(pe);
    pe.config         = PERF_COUNT_HW_CACHE_L1D |
                        (PERF_COUNT_HW_CACHE_OP_READ << 8) | //Solo nos interesan las lecturas
                        (PERF_COUNT_HW_CACHE_RESULT_MISS << 16); // Esto activa el bit correspondiente a los fallos de lectura
    pe.disabled       = 1;   // Arranca parado 
    pe.exclude_kernel = 1;   // No nos interesan eventos del kernel de Linux
    pe.exclude_hv     = 1;  // No nos interesan eventos de la máquina virtual


    // Argumentos (llamada al sistema, evento, pid del que hace la llamada, cualquier cpu, grupo de contadores, flags)
   int fd = (int)syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);
   if (fd <0){
	perror("perf_event_open :(((");
   }
   return fd; 
}


//Pone a cero y arranca el contador
static inline void perf_iniciar(int fd){
    if (fd < 0) return; //Si no existe
    // ioctl permite mandar comando al contador
    ioctl(fd, PERF_EVENT_IOC_RESET, 0);
    ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
}

// Para el contador y devuelve su valor (-1 si no hay contador válido)
static inline long long perf_parar(int fd){
    long long valor = -1; // Nos sirve como indicador de error
    if (fd < 0) return valor;

    ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);

    if (read(fd, &valor, sizeof(valor)) != (ssize_t)sizeof(valor)) // Tiene que haber tomado el mismo tamaño, si no, error
        valor = -1;
    return valor;
}

// Liberamos recursos
static inline void perf_cerrar(int fd){
    if (fd >= 0) close(fd);}


// Mostramos en pantalla las estadósticas
static inline void imprimir_estadisticas(const char *nombre,
                                         const EstadisticasHilo *est,
                                         int n_hilos, double t_total)
{
    printf("%s\n", nombre);
    printf("Tiempo total del kernel: %.6f segundos\n", t_total);
    // Formato de tabla (%6s reserva 6 caracteres, %14s reserva 14 caracteres ...)
    printf("%6s %14s %14s %16s\n", "Hilo", "t_calculo(s)", "t_extra(s)",
           "Fallos L1D");
    for (int i = 0; i < n_hilos; i++)
        printf("%6d %14.6f %14.6f %16lld\n", i, est[i].t_calculo,
               est[i].t_extra, est[i].fallos_l1);
}

#endif /* MEDICION_H */
