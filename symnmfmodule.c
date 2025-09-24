/*
 * This file serves as a Python C extension module, providing an interface
 * between Python and the C implementations of the SymNMF algorithm and its
 * related matrix computations. It includes functions for converting data
 * between Python list-of-lists and C double-pointer matrices, and exposes
 * C functions like `symnmf`, `sym`, `ddg`, and `norm` to Python.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "symnmf_utils.h"

/*
 * Convert a Python list-of-lists to a newly allocated C matrix.
 * On success returns 0 and sets out_matrix, out_rows, out_cols; on failure returns 1.
 */
int parse_pylist_to_matrix(PyObject *py_list, double ***out_matrix, int *out_rows, int *out_cols) {
    Py_ssize_t n, d, i, j;
    PyObject *first_row;
    double **matrix;

    if (!PyList_Check(py_list)) return 1;

    n = PyList_Size(py_list);
    if (n == 0) return 1;

    first_row = PyList_GetItem(py_list, 0);
    if (!PyList_Check(first_row)) return 1;

    d = PyList_Size(first_row);
    matrix = allocate_matrix(n, d);
    if (!matrix) return 1;

    for (i = 0; i < n; i++) {
        PyObject *row;
        row = PyList_GetItem(py_list, i);
        if (!PyList_Check(row) || PyList_Size(row) != d) {
            free_matrix(matrix, i);
            return 1;
        }

        for (j = 0; j < d; j++) {
            PyObject *item;
            item = PyList_GetItem(row, j);
            matrix[i][j] = PyFloat_AsDouble(item);
            if (PyErr_Occurred()) {
                free_matrix(matrix, i + 1);
                return 1;
            }
        }
    }

    *out_matrix = matrix;
    *out_rows = (int)n;
    *out_cols = (int)d;
    return 0;
}

/*
 * Convert a C matrix (rows x cols) to a Python list-of-lists of floats.
 */
PyObject *convert_matrix_to_pylist(double **matrix, int rows, int cols) {
    PyObject *py_list;
    int i, j;
    py_list = PyList_New(rows);
    for (i = 0; i < rows; i++) {
        PyObject *row;
        row = PyList_New(cols);
        for (j = 0; j < cols; j++) {
            PyObject *val;
            val = PyFloat_FromDouble(matrix[i][j]);
            PyList_SetItem(row, j, val);
        }
        PyList_SetItem(py_list, i, row);
    }
    return py_list;
}

/* Python binding: symnmf(H_init, W) -> H */
static PyObject *py_symnmf(PyObject *self, PyObject *args) {
    PyObject *py_H, *py_W;
    double **H = NULL, **W = NULL, **result = NULL;
    int n, k, n_W, d;

    if (!PyArg_ParseTuple(args, "OO", &py_H, &py_W)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    if (parse_pylist_to_matrix(py_H, &H, &n, &k) != 0 ||
        parse_pylist_to_matrix(py_W, &W, &n_W, &d) != 0 || n != n_W) {
        cleanup_all(H, n, W, n_W, NULL, 0, NULL, 0);
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    result = symnmf(H, W, n, k);
    if (!result) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    PyObject *py_result = convert_matrix_to_pylist(result, n, k);
    free_matrix(result, n);
    return py_result;
}

/* Python binding: sym(X) -> A */
static PyObject *py_sym(PyObject *self, PyObject *args) {
    PyObject *py_X;
    double **X = NULL, **A = NULL;
    int n, d;

    if (!PyArg_ParseTuple(args, "O", &py_X)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }
    if (parse_pylist_to_matrix(py_X, &X, &n, &d) != 0) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    A = sym(X, n, d);
    if (!A) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    PyObject *py_result = convert_matrix_to_pylist(A, n, n);
    free_matrix(A, n);
    return py_result;
}

/* Python binding: ddg(X) -> D */
static PyObject *py_ddg(PyObject *self, PyObject *args) {
    PyObject *py_X;
    double **X = NULL, **D = NULL;
    int n, d;

    if (!PyArg_ParseTuple(args, "O", &py_X)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }
    if (parse_pylist_to_matrix(py_X, &X, &n, &d) != 0) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    D = ddg(X, n, d);
    if (!D) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    PyObject *py_result = convert_matrix_to_pylist(D, n, n);
    free_matrix(D, n);
    return py_result;
}

/* Python binding: norm(X) -> W */
static PyObject *py_norm(PyObject *self, PyObject *args) {
    PyObject *py_X;
    double **X = NULL, **W = NULL;
    int n, d;

    if (!PyArg_ParseTuple(args, "O", &py_X)) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }
    if (parse_pylist_to_matrix(py_X, &X, &n, &d) != 0) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    W = norm(X, n, d);
    if (!W) {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    PyObject *py_result = convert_matrix_to_pylist(W, n, n);
    free_matrix(W, n);
    return py_result;
}

static PyMethodDef symnmfMethods[] = {
    {"symnmf", (PyCFunction)py_symnmf, METH_VARARGS, "Run SymNMF algorithm"},
    {"sym",    (PyCFunction)py_sym,    METH_VARARGS, "Compute similarity matrix"},
    {"ddg",    (PyCFunction)py_ddg,    METH_VARARGS, "Compute diagonal degree matrix"},
    {"norm",   (PyCFunction)py_norm,   METH_VARARGS, "Compute normalized similarity matrix"},
    {NULL, NULL, 0, NULL}
};

/* Module definition for symnmfmodule */
static struct PyModuleDef symnmfmodule = {
    PyModuleDef_HEAD_INIT,
    "symnmfmodule",
    NULL,
    -1,
    symnmfMethods
};

/* Initialize symnmfmodule */
PyMODINIT_FUNC PyInit_symnmfmodule(void) {
    PyObject *m = PyModule_Create(&symnmfmodule);
    if (!m) {
        PyErr_SetString(PyExc_ImportError, "An Error Has Occurred");
        return NULL;
    }
    return m;
}