/*
 * This file contains utility functions for the SymNMF algorithm.
 * It includes functions for memory management (allocation and freeing of matrices),
 * matrix operations (multiplication, transposition, calculating matrix power of a diagonal matrix),
 * printing matrices, and various computations required for SymNMF such as squared Euclidean distance,
 * computing the similarity matrix (A), the diagonal degree matrix (D),
 * and the normalized similarity matrix (W). It also includes functions for updating
 * the H matrix and checking for convergence in the SymNMF iterative process.
 */

#include "symnmf_utils.h"

/*
 * Free a dynamically allocated matrix with given number of rows.
 */
void free_matrix(double** matrix, int rows) {
    int i;
    if (matrix == NULL) return;

    for (i = 0; i < rows; i++) {
        free(matrix[i]);
    }
    free(matrix);
}

/*
 * Allocate a rows x cols matrix initialized to zeros. Returns NULL on failure.
 */
double** allocate_matrix(int rows, int cols) {
    int i;
    double** matrix = (double**) malloc(rows * sizeof(double*));
    if (matrix == NULL) {
        return NULL;
    }

    for (i = 0; i < rows; i++) {
        matrix[i] = (double*) calloc(cols, sizeof(double));
        if (matrix[i] == NULL) {
            /* Free previously allocated rows */
            free_matrix(matrix, i);
            return NULL;
        }
    }

    return matrix;
}

/*
 * Free up to four matrices, each with its own row count. NULL pointers are ignored.
 */
void cleanup_all(double** A, int rows_A, double** B, int rows_B, double** C, int rows_C,double** D, int rows_D) {
    if (A != NULL) free_matrix(A, rows_A);
    if (B != NULL) free_matrix(B, rows_B);
    if (C != NULL) free_matrix(C, rows_C);
    if (D != NULL) free_matrix(D, rows_D);
}

/*
 * Copy values from src (n x k) into dest (n x k).
 */
void copy_matrix_values(double** dest, double** src, int n, int k) {
    int i, j;
    for (i = 0; i < n; i++)
        for (j = 0; j < k; j++)
            dest[i][j] = src[i][j];
}

/*
 * Print a matrix with 4 digits after the decimal point.
 */
void print_matrix(double** matrix, int rows, int cols) {
    int i, j;
    for (i = 0; i < rows; i++) {
        for (j = 0; j < cols; j++) {
            printf("%.4f", matrix[i][j]);
            if (j < cols - 1) {
                printf(",");
            }
        }
        printf("\n");
    }
}

/*
 * Return sum of squared differences between A and B (Frobenius norm squared).
 */
double frobenius_norm(double** A, double** B, int rows, int cols) {
    double sum = 0.0;
    int i, j;

    for (i = 0; i < rows; i++) {
        for (j = 0; j < cols; j++) {
            double diff = A[i][j] - B[i][j];
            sum += diff * diff;
        }
    }

    return sum;
}

/*
 * Compute C = A (m x n) * B (n x p). Returns newly allocated C or NULL.
 */
double** multiply_matrices(double** A, double** B, int m, int n, int p) {
    int i, j, k;
    double sum;
    double** C = allocate_matrix(m, p);
    if (C == NULL) {
        return NULL;
    }

    for (i = 0; i < m; i++) {
        for (j = 0; j < p; j++) {
            sum = 0.0;
            for (k = 0; k < n; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }

    return C;
}

/*
 * Return transpose of A (rows x cols) as a newly allocated matrix.
 */
double** transpose_matrix(double** A, int rows, int cols) {
    double** T = allocate_matrix(cols, rows);
    int i, j;
    if (T == NULL) {
        return NULL;
    }

    for (i = 0; i < rows; i++) {
        for (j = 0; j < cols; j++) {
            T[j][i] = A[i][j];
        }
    }

    return T;
}

/*
 * Raise diagonal matrix D to a scalar power.
 */
double** matrix_power_diag(double** D, int n, double power) {
    double** D_pow = allocate_matrix(n, n);
    double v;
    int i;

    if (D_pow == NULL) {
        return NULL;
    }

    for (i = 0; i < n; i++) {
        v = D[i][i];
        D_pow[i][i] = (v > 0.0) ? pow(v, power) : 0.0;
    }

    return D_pow;
}

/*
 * Return squared Euclidean distance between two d-dimensional points.
 */
double squared_euclidean_distance(double* X, double* Y, int d) {
    double sum = 0.0;
    double diff;
    int i;
    for (i = 0; i < d; i++) {
        diff = X[i] - Y[i];
        sum += (diff * diff);
    }
    return sum;
}

/*
 * Compute symmetric similarity matrix from data X (n x d).
 */
double** compute_similarity_matrix(double** X, int n, int d) {
    int i, j;
    double dist_sq, a;
    double** A = allocate_matrix(n, n);
    if (A == NULL) return NULL;

    for (i = 0; i < n; i++) {
        for (j = i; j < n; j++) {
            if (i == j) {
                A[i][j] = 0.0; /* self-similarity */
                continue;
            }
            dist_sq = squared_euclidean_distance(X[i], X[j], d);
            a = exp(-0.5 * dist_sq);
            A[i][j] = a;
            A[j][i] = a; /* symmetry */
        }
    }
    return A;
}

/*
 * Compute diagonal degree matrix D from similarity matrix A.
 */
double** compute_diagonal_degree(double** A, int n) {
    int i, j;
    double row_sum;
    double** D = allocate_matrix(n, n);
    if (D == NULL) return NULL;

    for (i = 0; i < n; i++) {
        row_sum = 0.0;
        for (j = 0; j < n; j++) {
            row_sum += A[i][j];
        }
        D[i][i] = row_sum;
    }

    return D;
}

/*
 * Compute normalized similarity matrix: D^{-1/2} A D^{-1/2}.
 */
double** normalize_similarity_matrix(double** A, double** D, int n) {
    double** D_sqrt_inv;
    double** temp;
    double** norm_A;

    D_sqrt_inv = matrix_power_diag(D, n, -0.5);
    if (D_sqrt_inv == NULL) return NULL;

    temp = multiply_matrices(D_sqrt_inv, A, n, n, n);
    if (temp == NULL) {
        free_matrix(D_sqrt_inv, n);
        return NULL;
    }
    norm_A = multiply_matrices(temp, D_sqrt_inv, n, n, n);

    cleanup_all(D_sqrt_inv, n, temp, n, NULL, 0, NULL, 0);
    return norm_A;
}

/*
 * Perform one multiplicative update step on H using W.
 */
void update_H(double** H, double** W, int n, int k) {
    const double beta = 0.5;
    int i, j;
    double** Ht;
    double** HHt;
    double** WH;
    double** HHtH;
    double numerator, denominator, ratio, factor;

    Ht = transpose_matrix(H, n, k);
    HHt = multiply_matrices(H, Ht, n, k, n);
    WH = multiply_matrices(W, H, n, n, k);
    HHtH = multiply_matrices(HHt, H, n, n, k);

   for (i = 0; i < n; i++) {
        for (j = 0; j < k; j++) {
            numerator = WH[i][j];
            denominator = HHtH[i][j];
            if (denominator != 0.0) {
                ratio = numerator / denominator;
                factor = (1.0 - beta) + beta * ratio;
                H[i][j] = H[i][j] * factor;
            }
        }
    }
    cleanup_all(Ht, k, HHt, n, WH, n, HHtH, n);
}

/*
 * Check convergence of H via Frobenius norm squared threshold eps.
 */
int has_converged(double** H_old, double** H_new, int n, int k, double eps) {
    double diff = frobenius_norm(H_new, H_old, n, k);
    return diff < eps;
}

/*
 * Return similarity matrix A from data X.
 */
double** sym(double** X, int n, int d){
    double** result;
    result = compute_similarity_matrix(X, n, d);
    free_matrix(X, n);
    return result;
}

/*
 * Return diagonal degree matrix D computed from A(X).
 */
double** ddg(double** X, int n, int d){
    double** A;
    double** result;
    A = compute_similarity_matrix(X, n, d);
    if (A == NULL) {
        free_matrix(X, n);
        return NULL;
    }
    result = compute_diagonal_degree(A, n);
    cleanup_all(X, n, A, n, NULL, 0, NULL, 0);
    return result;
}

/*
 * Return normalized similarity matrix W = D^{-1/2} A D^{-1/2} from X.
 */
double** norm(double** X, int n, int d){
    double** A;
    double** D;
    double** result;
    A = compute_similarity_matrix(X, n, d);
    if (A == NULL) {
        free_matrix(X, n);
        return NULL;
    }
    D = compute_diagonal_degree(A, n);
    if (D == NULL) {
        cleanup_all(X, n, A, n, NULL, 0, NULL, 0);
        return NULL;
    }
    result = normalize_similarity_matrix(A, D, n);
    cleanup_all(X, n, A, n, D, n, NULL, 0);
    return result;
}

/*
 * Run SymNMF iterations starting from initial_H and similarity W, return final H.
 */
double** symnmf(double** initial_H, double** W, int n, int k) {
    int iter = 0;
    double **H, **H_next;

    H = allocate_matrix(n, k);
    if (H == NULL) {
        cleanup_all(initial_H, n, W, n, NULL, 0, NULL, 0);
        return NULL;
    }

    copy_matrix_values(H, initial_H, n, k);

    while (iter < MAX_ITER) {
        H_next = allocate_matrix(n, k);
        if (H_next == NULL) {
            cleanup_all(H, n, initial_H, n, W, n, NULL, 0);
            return NULL;
        }

        copy_matrix_values(H_next, H, n, k);
        update_H(H_next, W, n, k);

        if (has_converged(H, H_next, n, k, EPSILON)) {
            cleanup_all(initial_H, n, W, n, H, n, NULL, 0);
            return H_next;
        }

        free_matrix(H, n);
        H = H_next;
        iter++;
    }
    cleanup_all(initial_H, n, W, n, NULL, 0, NULL, 0);
    return H;
}
    
    
    


    
    







