#ifndef NPZ_H
#define NPZ_H

#include <stddef.h>

enum { NPY_F64, NPY_I64, NPY_I32, NPY_I16, NPY_U32 };

typedef struct {
    char name[100];
    int dtype;
    size_t count;      /* number of elements */
    size_t strlen;     /* chars per element for NPY_U32 */
    unsigned char *data;
    unsigned char *own;  /* separately owned buffer (inflated), NULL otherwise */
} NpyArr;

typedef struct {
    const char *name;
    int dtype;
    size_t count;
    const void *data;
    size_t strlen;     /* for NPY_U32: number of characters */
} NpyOut;

int npz_read(const char *path, NpyArr **out, int *countp);
void npz_free(NpyArr *a, int n);
int npz_write(const char *path, const NpyOut *arrs, int n);

#endif
