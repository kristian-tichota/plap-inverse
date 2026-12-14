/* Some versions of libclang leave SUNLinearSolver and its ops opaque
   in the Rust bindings. Use the same headers as the linked SUNDIALS. */
#include <sundials/sundials_linearsolver.h>

static SUNLinearSolver_Type thomas_type(SUNLinearSolver solver) {
    (void)solver;
    return SUNLINEARSOLVER_DIRECT;
}

static SUNLinearSolver_ID thomas_id(SUNLinearSolver solver) {
    (void)solver;
    return SUNLINEARSOLVER_CUSTOM;
}

void plap_thomas_init(SUNLinearSolver solver, void *content,
                      int (*setup)(SUNLinearSolver, SUNMatrix),
                      int (*solve)(SUNLinearSolver, SUNMatrix, N_Vector, N_Vector, sunrealtype),
                      SUNErrCode (*destroy)(SUNLinearSolver)) {
    solver->content = content;
    solver->ops->gettype = thomas_type;
    solver->ops->getid = thomas_id;
    solver->ops->setup = setup;
    solver->ops->solve = solve;
    solver->ops->free = destroy;
}

void *plap_thomas_content(SUNLinearSolver solver) {
    return solver->content;
}
