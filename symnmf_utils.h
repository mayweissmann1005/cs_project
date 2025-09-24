/*
 * This header file declares utility functions for the SymNMF algorithm.
 */

#ifndef SYMNMF_UTILS_H
#define SYMNMF_UTILS_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define EPSILON 0.0001
#define MAX_ITER 300

/*
 * Free a dynamically allocated matrix with given number of rows.
 */
void free_matrix(double** matrix, int rows);

/*
 * Allocate a rows x cols matrix initialized to zeros. Returns NULL on failure.
 */
double** allocate_matrix(int rows, int cols);

/*
 * Free up to four matrices, each with its own row count. NULL pointers are ignored.
 */
void cleanup_all(double** A, int rows_A, double** B, int rows_B, double** C, int rows_C, double** D, int rows_D);

/*
 * Copy values from src (n x k) into dest (n x k).
 */
void copy_matrix_values(double** dest, double** src, int n, int k);

/*
 * Print a matrix with 4 digits after the decimal point.
 */
void print_matrix(double** matrix, int rows, int cols);

/*
 * Return sum of squared differences between A and B (Frobenius norm squared).
 */
double frobenius_norm(double** A, double** B, int rows, int cols);

/*
 * Compute C = A (m x n) * B (n x p). Returns newly allocated C or NULL.
 */
double** multiply_matrices(double** A, double** B, int m, int n, int p);  

/*
 * Return transpose of A (rows x cols) as a newly allocated matrix.
 */      
double** transpose_matrix(double** A, int rows, int cols);

/*
 * Raise diagonal matrix D to a scalar power.
 */
double** matrix_power_diag(double** D, int n, double power);                    

/*
 * Return squared Euclidean distance between two d-dimensional points.
 */
double squared_euclidean_distance(double* X, double* Y, int d);

/*
 * Compute symmetric similarity matrix from data X (n x d).
 */
double** compute_similarity_matrix(double** X, int n, int d);   

/*
 * Compute diagonal degree matrix D from similarity matrix A.
 */
double** compute_diagonal_degree(double** A, int n);       

/*
 * Compute normalized similarity matrix: D^{-1/2} A D^{-1/2}.
 */
double** normalize_similarity_matrix(double** A, double** D, int n);   

/*
 * Perform one multiplicative update step on H using W.
 */
void update_H(double** H, double** W, int n, int k);

/*
 * Check convergence of H via Frobenius norm squared threshold eps.
 */
int has_converged(double** H_old, double** H_new, int n, int k, double eps);

/*
 * Return similarity matrix A from data X.
 */
double** sym(double** X, int n, int d);

/*
 * Return diagonal degree matrix D computed from A(X).
 */
double** ddg(double** X, int n, int d);

/*
 * Return normalized similarity matrix W = D^{-1/2} A D^{-1/2} from X.
 */
double** norm(double** X, int n, int d);

/*
 * Run SymNMF iterations starting from initial_H and similarity W, return final H.
 */
double** symnmf(double** initial_H, double** W, int n, int k); /* W is the result of norm */

#endif /* SYMNMF_UTILS_H */
