import numpy as np
from numba import njit
from eval_gated_fusion import base_matrices,normalized
from phase2a_common import I,II,IR,J,LOG,R,TRI
B = 5000
NORM = 'LogitSum-Norm'
TRINORM = 'TriLogitSum-Norm'
STAT_WORKERS = 6

def parallel_draws(kernel, executor):
    compiled = njit(nogil=True)(kernel.py_func)
    # Force compilation before handing independent resampling slices to the worker threads.
    def run(counts, *args):
        if len(counts) == 1:
            return compiled(counts, *args)
        if not compiled.signatures:
            compiled(counts[:1], *args)
        parts = [executor.submit(compiled, chunk, *args) for chunk in np.array_split(counts, STAT_WORKERS)]
        return np.concatenate([part.result() for part in parts], axis=0)
    return run


def fusion_matrices(panel, valid=None):
    z, p = panel.z, panel.p
    missing = valid is not None
    if valid is None:
        valid = panel.valid
    matrices = dict(z)
    for prefix, r, i in (("", R, I), ("Indep-", IR, II)):
        if r not in z:
            continue
        matrices.update({prefix + "ProbAvg": (p[r] + p[i]) / 2,
                         prefix + LOG: z[r] + z[i],
                         prefix + NORM: normalized(z[r], valid) + normalized(z[i], valid)})
        if J in z and missing:
            matrices[prefix + TRI] = z[r] + z[i] + z[J]
            matrices[prefix + TRINORM] = sum(normalized(z[m], valid) for m in (r, i, J))
        elif J in z:
            matrices.update({prefix + name: matrix for name, matrix in base_matrices(panel, r, i).items()
                             if name != J})
    return matrices




def size_masks(panel):
    labels = np.array([q["stratum"] for q in panel.queries])
    return {label: labels == label for label in ("<=9", "10-14", ">=15")}


