/*
 * This file implements the main command-line interface for the SymNMF algorithm in C.
 * It handles argument parsing, file reading, matrix dimension validation,
 * and orchestrates the computation of the similarity matrix (sym), the diagonal degree matrix (ddg),
 * or the normalized similarity matrix (norm) based on the specified goal.
 * It also includes error handling for invalid inputs or file operations.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "symnmf.h" 

/*
 * Print standard error message and exit with code 1.
 */
void handle_error() {
    printf("%s\n", "An Error Has Occurred");
    exit(1);
}

/*
 * Validate and parse CLI args: expects program sym|ddg|norm and filename.
 */
ProgramArgs parse_args(int argc, char* argv[]) {
    ProgramArgs args;
    if (argc != 3) {
        handle_error();
    }
    args.goal = argv[1];
    args.filename = argv[2];
    return args;
}

/*
 * Count lines and column count in CSV (comma-separated) file.
 * Returns 0 on success; 1 on error.
 */
int count_lines_and_columns(FILE* fp, int* out_rows, int* out_cols) {
    char* line = NULL;
    size_t len = 0;
    ssize_t read;
    int row_count = 0, col_count = -1;
    int i, current_cols;

    while ((read = getline(&line, &len, fp)) != -1) {
        if (read == 1 && line[0] == '\n') continue;

        current_cols = 1; 
        for (i = 0; i < read; i++) {
            if (line[i] == ',') current_cols++;
        }

        if (col_count == -1) {
            col_count = current_cols;
        } else if (current_cols != col_count) {
            free(line);
            return 1; 
        }
        row_count++;
    }
    free(line);

    if (row_count == 0 || col_count == -1) {
        return 1; 
    }

    *out_rows = row_count;
    *out_cols = col_count;
    return 0;
}

/* Read a matrix of shape rows x cols from an open CSV file.
 * Returns allocated matrix or NULL on parse/allocation error.
 */
double** read_matrix_from_file(FILE* fp, int rows, int cols) {
    char* line = NULL, *endptr, *token;
    size_t len = 0;
    ssize_t read;
    int row = 0, col;
    double** matrix;
    double val;
    matrix = allocate_matrix(rows, cols);
    if (matrix == NULL) return NULL;

    while ((read = getline(&line, &len, fp)) != -1 && row < rows) {
        col = 0;
        token = strtok(line, ",\n");
        while (token != NULL && col < cols) {
            val = strtod(token, &endptr);
            if (*endptr != '\0' && *endptr != '\n') {
                free_matrix(matrix, row + 1);
                free(line);
                return NULL;
            }
            matrix[row][col] = val;
            token = strtok(NULL, ",\n");
            col++;
        }
        if (col != cols) {
            free_matrix(matrix, row + 1);
            free(line);
            return NULL; 
        }
        row++;
    }
    free(line);
    if (row != rows) {
        free_matrix(matrix, row);
        return NULL; 
    }
    return matrix;
}

int main(int argc, char* argv[]) {
    ProgramArgs args;
    FILE* fp;
    int n=0, d=0;
    double** X, **result = NULL;
    args = parse_args(argc, argv);

    fp = fopen(args.filename, "r");
    if (fp == NULL) {
        handle_error();
    }
    if (count_lines_and_columns(fp, &n, &d) != 0) {
        fclose(fp);
        handle_error();
    }

    rewind(fp);
    X = read_matrix_from_file(fp, n, d);
    fclose(fp);

    if (X == NULL) handle_error();
    if (strcmp(args.goal, "sym") == 0) {
        result = sym(X, n, d);
    } else if (strcmp(args.goal, "ddg") == 0) {
        result = ddg(X, n, d);
    } else if (strcmp(args.goal, "norm") == 0) {
        result = norm(X, n, d);
    } else {
        free_matrix(X, n);
        handle_error();
    }
    if (result == NULL) handle_error();

    print_matrix(result, n, n);
    free_matrix(result, n);
    return 0;
}

