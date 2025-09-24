/*
 * This header file declares functions and data structures used in the `symnmf.c` file,
 * which implements the main command-line interface for the SymNMF algorithm in C.
 */

#ifndef SYMNMF_H
#define SYMNMF_H

#include <stdio.h>
#include "symnmf_utils.h"


/*
 * Print standard error message and exit with code 1.
 */
void handle_error(void);

/* Struct to hold program arguments */
typedef struct ProgramArgs {
    char* goal;
    char* filename;
} ProgramArgs;

/*
 * Validate and parse CLI args: expects program sym|ddg|norm and filename.
 */
ProgramArgs parse_args(int argc, char* argv[]);

/*
 * Count rows and columns in an open CSV file; returns 0 on success.
 */
int count_lines_and_columns(FILE* fp, int* out_rows, int* out_cols);

/*
 * Read matrix of given shape from an open CSV file; returns NULL on error.
 */
double** read_matrix_from_file(FILE* fp, int rows, int cols);

#endif /* SYMNMF_H */
