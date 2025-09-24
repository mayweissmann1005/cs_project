"""
This file serves as the main Python interface for the SymNMF algorithm.
It handles command-line argument parsing, reading input data from files,
initializing the H matrix, and orchestrating calls to the underlying C extension
(`symnmfmodule.c`) for core SymNMF computations (similarity, diagonal degree, normalized similarity, and SymNMF iterations).
It also includes utility functions for error handling and matrix printing.
"""

import sys
import numpy as np
import pandas as pd
import symnmfmodule 

EPSILON = 0.0001
MAX_ITER = 300
SEED = 1234

def print_error(msg="An Error Has Occurred"):
    """Print a standardized error message and terminate the program.

    Parameters
    ----------
    msg : str, optional
        Message to print before exiting. Defaults to "An Error Has Occurred".
    """
    print(msg)
    sys.exit(1)

def read_input_matrix(filename):
    """Read a CSV file without header into a list of lists of floats.

    Parameters
    ----------
    filename : str
        Path to the CSV file.

    Returns
    -------
    list[list[float]]
        Matrix read from the file as Python lists.
    """
    try:
        df = pd.read_csv(filename, header=None)
        return df.values.tolist()
    except Exception:
        print_error()

def print_matrix(matrix):
    """Print a matrix with 4-decimal formatting and comma-separated values.

    Parameters
    ----------
    matrix : list[list[float]]
        Matrix to print.
    """
    for row in matrix:
        print(','.join(f"{val:.4f}" for val in row))

def parse_cmd_args():
    """Parse command-line arguments.

    Expects exactly 3 arguments after the program name: k, goal, filename.

    Returns
    -------
    tuple[str, str, int]
        (goal, filename, k)

    Raises
    ------
    SystemExit
        If arguments are invalid.
    """
    if len(sys.argv) != 4:
        print_error()

    goal = sys.argv[2]
    filename = sys.argv[3]

    if goal not in {"sym", "ddg", "norm", "symnmf"}:
        print_error()
    
    if goal == "symnmf":
        try:
            k = int(sys.argv[1])
            if k <= 0:
                print_error()
        except Exception:
            print_error()
    else:
        k = None

    return goal, filename, k

def initialize_H(W, k):
    """Initialize nonnegative factor matrix H for SymNMF.

    Parameters
    ----------
    W : list[list[float]]
        Normalized similarity matrix.
    k : int
        Number of clusters (columns in H).

    Returns
    -------
    list[list[float]]
        Initialized H of shape (n, k).
    """
    np.random.seed(SEED)
    W_array = np.array(W)
    n = W_array.shape[0]
    m = np.mean(W_array)
    bound = 2 * np.sqrt(m / k)
    H = np.random.uniform(low=0.0, high=bound, size=(n, k))
    return H.tolist()

def run_goal(goal, X, k):
    """Dispatch and run the requested goal using the C extension module.

    Parameters
    ----------
    goal : str
        One of {"sym", "ddg", "norm", "symnmf"}.
    X : list[list[float]]
        Input data matrix.
    k : int
        Number of clusters when goal is "symnmf".

    Returns
    -------
    list[list[float]]
        Resulting matrix for the goal.
    """
    try:
        if goal == "sym":
            returnValue = symnmfmodule.sym(X)
        elif goal == "ddg":
            returnValue = symnmfmodule.ddg(X)
        elif goal == "norm":
            returnValue = symnmfmodule.norm(X)
        elif goal == "symnmf":
            if k >= len(X):
                print_error()
            W = symnmfmodule.norm(X)
            H_init = initialize_H(W, k)
            returnValue = symnmfmodule.symnmf(H_init, W)
        else:
            print_error()
    except Exception:
        print_error()
    
    if returnValue is None:
        print_error()
    return returnValue

def main():
    goal, filename, k = parse_cmd_args()
    X = read_input_matrix(filename)

    if not X:
        print_error()
    
    result = run_goal(goal, X, k)
    print_matrix(result)
    return 0

if __name__ == "__main__":
    main()