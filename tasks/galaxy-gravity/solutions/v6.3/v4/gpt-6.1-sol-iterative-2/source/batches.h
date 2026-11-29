#pragma once

using BatchKernel = void (*)(const double * const *,const double * const *,
    double * const *,double * const *,const double *,const double *,const double *,const double *);

BatchKernel get_batch_kernel(int order);
void single_batch_m2l8(const double *,const double *,double *,double *,double,double,double,double);
void single_batch_m2l10(const double *,const double *,double *,double *,double,double,double,double);
