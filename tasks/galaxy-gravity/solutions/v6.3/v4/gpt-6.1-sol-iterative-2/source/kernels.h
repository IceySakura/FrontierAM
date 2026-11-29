#pragma once

struct Kernel {
    int order, nm, nl;
    void (*m2l)(const double *,const double *,double *,double *,double,double,double,double);
    void (*particle)(double *,double,double,double,double);
    void (*m2m)(double *,const double *,double,double,double);
    void (*l2l)(double *,const double *,double,double,double);
    void (*l2p)(const double *,int,int,double,double,double,
                const double *,const double *,const double *,double *,double *,double *);
    void (*m2p)(const double *,int,int,double,double,double,
                const double *,const double *,const double *,double *,double *,double *);
    void (*leaf_moment)(double *,int,int,double,double,double,
                const double *,const double *,const double *,const double *);
};

const Kernel &get_kernel(int order);
void multipole_powers(const double *mom, double *powers, int max_degree, double radius);
