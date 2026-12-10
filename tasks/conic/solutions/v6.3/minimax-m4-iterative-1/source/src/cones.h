/* cones.h */
#ifndef CONIC_CONES_H
#define CONIC_CONES_H

typedef struct {
    double *S, *Z, *Sinv, *Sinvhalf, *Zinvhalf, *Ginv, *G, *Km, *Kinv, *D, *Dinv;
    double *tmp1, *tmp2, *tmp3, *ev;
    double *Hd;
} psdblk;

typedef struct {
    int ncones, m;
    const int *type, *dim, *start;
    int *off;
    double *work;
    int *pd;
    psdblk *psd;
} conedata;

void cone_init(conedata *K, const problem *pr);
void cone_free(conedata *K);
void cone_set_unit(conedata *K, double *s, double *z, const double *b, double sz);
void cone_scaling(conedata *K, const double *s, const double *z, double mu);
void cone_h_apply(conedata *K, const double *s, const double *z, const double *v, double *out);
void cone_h_block(conedata *K, int c, const double *s, const double *z, const double *v, double *out);
void cone_hinv_dense(conedata *K, int c, const double *s, const double *z, double *H);
void cone_hinv_apply_op(conedata *K, const double *s, const double *z, const double *v, double *out);
void cone_nrc(conedata *K, const double *s, const double *z, double sigma_mu,
              const double *ds, const double *dz, double *out);
double cone_maxstep(conedata *K, const double *v, const double *dv, int dual);
double cone_violation(conedata *K, const double *v, int dual, double scale);

#endif
