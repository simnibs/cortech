import numpy.typing as npt
import scipy

def _smooth_laplacian_prepare(
    A: scipy.sparse.csr_array, select: npt.NDArray | None = None
) -> tuple[npt.NDArray, scipy.sparse.csr_array, npt.NDArray, npt.NDArray | None]:
    """Precompute a few things needed when applying Laplacian smoothing
    steps.
    """
    A = A[select] if select is not None else A
    # normalize rows (full A is symmetric)
    A = scipy.sparse.diags_array(1.0 / A.sum(1)) @ A
    return A

def _smooth_laplacian_step(
    x: npt.NDArray,
    a: float,
    A: scipy.sparse.csr_array,
    select: npt.ArrayLike | None = None,
):
    """Perform a single Laplacian smoothing steps, i.e.,

        x_i = x_i + a * sum_{j in N(i)} (w_ij * (x_j - x_i))

    where N(i) is the neighborhood of i. Here we use w_ij = 1/|N(i)| where
    |N(i)| is the number of neighbors of i.

    Parameters
    ----------
    x : npt.NDArray
        The array to smooth (can be the vertex coordinates or a function
        defined on the vertices).
    a : float
        Step size.
    A :
        Vertex adjacency matrix.
    """
    x_ = x if select is None else x[select]
    return a * (A @ x_ - x_)

def smooth_laplacian(
    array: npt.NDArray,
    A: scipy.sparse.csr_array,
    a: float = 0.33,
    n_iter: int = 1,
    select: npt.NDArray | None = None,
):
    """Perform a number of Laplacian smoothing steps.

    select
        Apply smoothing only to this subset.
    protect_border_edges
        Do not modify border edges.

    """
    A = _smooth_laplacian_prepare(A, select)
    for _ in range(n_iter):
        if select is None:
            array += _smooth_laplacian_step(array, a, A)
        else:
            array[select] += _smooth_laplacian_step(array, a, A, select)

    return array

def smooth_taubin(
    array: npt.NDArray,
    A: scipy.sparse.csr_array,
    a: float = 0.33,
    b: float = -0.34,
    n_iter: int = 1,
    select: npt.NDArray | None = None,
):
    """Perform Taubin smoothing, i.e., Laplacian smoothing step with
    positive weight (`a`) followed by a Laplacian step with negative weight
    (`b`).

    References
    ----------
    https://graphics.stanford.edu/courses/cs468-01-fall/Papers/taubin-smoothing.pdf
    """
    assert 0 < a < -b, "a should be between 0 and -b."

    # if array is None:
    #     apply_to_vertices = True
    #     array = self.vertices if inplace else self.vertices.copy()
    # else:
    #     apply_to_vertices = False
    #     assert array.shape[0] == self.n_vertices
    #     array = array if inplace else array.copy()

    A = _smooth_laplacian_prepare(A, select)
    for _ in range(n_iter):
        if select is None:
            array += _smooth_laplacian_step(array, a, A) # regular step
            array += _smooth_laplacian_step(array, b, A) # Taubin step
        else:
            array[select] += _smooth_laplacian_step(array, a, A, select)
            array[select] += _smooth_laplacian_step(array, b, A, select)

    return array
