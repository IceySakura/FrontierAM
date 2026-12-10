/* main.c -- command line driver */
#include "common.h"

int solve_problem(problem *pr, const char *outpath, double tlimit, int verbose);

int main(int argc, char **argv)
{
    const char *in = NULL, *out = NULL;
    int i, verbose = 0;
    double tlimit = 30.0;
    problem *pr;
    int status;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--input") && i + 1 < argc) in = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--verbose")) verbose = 1;
        else if (!strcmp(argv[i], "--tlimit") && i + 1 < argc) tlimit = atof(argv[++i]);
    }
    if (!in || !out) {
        fprintf(stderr, "usage: solver --input IN.npz --output OUT.npz\n");
        return 2;
    }
    pr = read_problem(in);
    if (!pr) {
        /* cannot even read the input: emit an unresolved result */
        write_result(out, "unresolved", NULL, 0, NULL, 0, NULL, 0, 0.0, 0.0);
        return 0;
    }
    status = solve_problem(pr, out, tlimit, verbose);
    (void)status;
    return 0;
}
