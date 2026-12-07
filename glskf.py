"""Generalized Least Squares Kernelized Tensor Factorization for the RGB image demo."""

import numpy as np
from numpy.fft import rfft, irfft
from scipy.linalg import khatri_rao

def cov_matern(d, loghyper, x):
    ell = np.exp(loghyper[0])
    sf2 = np.exp(2 * loghyper[1])
    def f(t):
        if d == 1: return 1
        if d == 3: return 1 + t
        if d == 5: return 1 + t * (1 + t / 3)
        if d == 7: return 1 + t * (1 + t * (6 + t) / 15)
    def m(t):
        return f(t) * np.exp(-t)
    dist_sq = ((x[:, None] - x[None, :]) / ell) ** 2
    return sf2 * m(np.sqrt(d * dist_sq))

def bohman(loghyper, x):
    range_ = np.exp(loghyper[0])
    dis = np.abs(x[:, None] - x[None, :])
    r = np.minimum(dis / range_, 1)
    k = (1 - r) * np.cos(np.pi * r) + np.sin(np.pi * r) / np.pi
    k[k < 1e-16] = 0
    k[np.isnan(k)] = 0
    return k

def unfold(tensor, mode):
    return np.reshape(np.moveaxis(tensor, mode, 0), (tensor.shape[mode], -1), order='F')

def fold(mat, dim, mode):
    index = [mode] + [i for i in range(dim.shape[0]) if i != mode]
    return np.moveaxis(np.reshape(mat, list(dim[index]), order='F'), 0, mode)

# ── Factor-matrix CG ─────────────────────────────────────────────────────────

def Ap_operatorT(vec, maskT, KrU, KrU_T, Qu, rho, R, M):
    X = vec.reshape(R, M, order='F')
    temp = KrU @ X
    temp *= maskT
    Ap1 = KrU_T @ temp
    Ap2 = rho * (X @ Qu)
    return (Ap1 + Ap2).ravel(order='F')

def cg_factorT(Qu, rho, KrU, mask_matrixT, YR_tilde, priorvalue, max_iter=30):
    R, M = YR_tilde.shape
    Y_flat = YR_tilde.ravel(order='F')
    x = priorvalue.copy()
    KrU_T = KrU.T
    Ax = Ap_operatorT(x, mask_matrixT, KrU, KrU_T, Qu, rho, R, M)
    r = Y_flat - Ax
    p = r.copy()
    rsold = np.dot(r, r)
    approxE = np.zeros(max_iter)
    for i in range(max_iter):
        Ap = Ap_operatorT(p, mask_matrixT, KrU, KrU_T, Qu, rho, R, M)
        alpha = rsold / np.dot(p, Ap)
        x += alpha * p
        r -= alpha * Ap
        rsnew = np.dot(r, r)
        approxE[i] = np.sqrt(rsnew)
        if approxE[i] < 1e-4:
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x, approxE[:i+1]

# ── Local-component CG with precomputed rfft spectra ─────────────────────────

def _embed_circulant_rfft(col, fft_len):
    """Embed Toeplitz first column into circulant and compute rfft once."""
    c = np.concatenate([col, [0.0], col[:0:-1]])
    c_padded = np.pad(c, (0, fft_len - len(c)))
    return rfft(c_padded)

def _toeplitz_rfft_mv_batch(col_rfft, fft_len, n, X):
    """Apply Toeplitz matvec using a precomputed rfft spectrum."""
    X_padded = np.pad(X, ((0, fft_len - n), (0, 0)))
    return irfft(col_rfft[:, None] * rfft(X_padded, axis=0), n=fft_len, axis=0)[:n]

def kronecker_fft_precomputed(K3, K2_rfft, fft_len2, K1_rfft, fft_len1, vec, d1, d2, d3):
    """Kronecker (K3 ⊗ K2 ⊗ K1) matvec using precomputed rfft spectra for K1, K2."""
    X = vec.reshape((d1, d2, d3), order='F')
    # mode-1
    X = _toeplitz_rfft_mv_batch(K1_rfft, fft_len1, d1, X.reshape(d1, -1)).reshape(d1, d2, d3)
    # mode-2
    X = _toeplitz_rfft_mv_batch(K2_rfft, fft_len2, d2,
                                 X.transpose(1, 0, 2).reshape(d2, -1)).reshape(d2, d1, d3).transpose(1, 0, 2)
    # mode-3 (small, direct dense multiply)
    X = np.tensordot(X, K3, axes=([2], [0]))
    return X.ravel(order='F')

def Ap_operatorL(vec, pos_obs, K3, K2_rfft, fft_len2, K1_rfft, fft_len1, gamma, x_buf, d1, d2, d3):
    """Operator A = (K3 ⊗ K2 ⊗ K1) restricted to observed indices, plus gamma*I."""
    x_buf[:] = 0.0
    x_buf[pos_obs] = vec
    Ap1 = kronecker_fft_precomputed(K3, K2_rfft, fft_len2, K1_rfft, fft_len1, x_buf, d1, d2, d3)
    return Ap1[pos_obs] + gamma * vec

def cg_local(gamma, K3, K2_rfft, fft_len2, K1_rfft, fft_len1,
             pos_obs, YR_tilde, priorvalue, x_buf, max_iter=40):
    d1, d2, d3 = YR_tilde.shape
    Y_obs = YR_tilde.ravel(order='F')[pos_obs]
    x = priorvalue.copy()
    Ax = Ap_operatorL(x, pos_obs, K3, K2_rfft, fft_len2, K1_rfft, fft_len1, gamma, x_buf, d1, d2, d3)
    r = Y_obs - Ax
    p = r.copy()
    rsold = np.dot(r, r)
    approxE = np.zeros(max_iter)
    for i in range(max_iter):
        Ap = Ap_operatorL(p, pos_obs, K3, K2_rfft, fft_len2, K1_rfft, fft_len1, gamma, x_buf, d1, d2, d3)
        alpha = rsold / np.dot(p, Ap)
        x += alpha * p
        r -= alpha * Ap
        rsnew = np.dot(r, r)
        approxE[i] = np.sqrt(rsnew)
        if approxE[i] < 1e-4:
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x, approxE[:i+1]


def GLSKF(I, Omega, lengthscaleU, lengthscaleR, varianceU, varianceR,
          tapering_range, d_MaternU, d_MaternR, R, rho, gamma,
          maxiter, K0, epsilon):
    """Complete a three-way image tensor using the CPU real-FFT implementation.

    Parameters
    ----------
    I, Omega : arrays of shape (height, width, channels)
        Full reference image and binary observation mask (1 = observed).
        The image experiment centers on the positive observed intensities.
        The reference image is used to report mean channel PSNR.
    lengthscaleU, lengthscaleR : pairs of floats
        Spatial Matérn length scales for the global factors and local residual,
        respectively, in grid units.
    varianceU, varianceR : pairs of floats
        Positive spatial kernel scales. The Matérn covariance uses their squares.
    tapering_range : float
        Support radius of the local Bohman taper in grid units.
    d_MaternU, d_MaternR : {1, 3, 5, 7}
        Twice the Matérn smoothness for the global and local terms.
    R : int
        CP rank of the global component.
    rho, gamma : floats
        Regularization parameters for the factor and residual updates.
    maxiter, K0 : ints
        Maximum number of outer iterations and number of global-only iterations.
    epsilon : float
        Stopping threshold for the change in completion divided by the
        Frobenius norm of the centered observations.

    Returns
    -------
    completed, local_component, global_component : arrays with the shape of I
        The completion retains the observations. Each returned component
        includes the training mean for visualization.

    The factor initialization uses NumPy's random state, as in the notebook.
    """
    N = np.array(I.shape)
    D = I.ndim
    maxP = float(np.max(I))

    Omega = Omega.astype(bool)
    pos_miss = np.where(Omega == 0)
    num_obser = np.sum(Omega)
    # precompute all three unfoldings and their transposes once
    mask_matrix  = [unfold(Omega, d) for d in range(D)]
    mask_matrixT = [mm.T for mm in mask_matrix]
    mask_flat    = [mm.ravel(order='F') for mm in mask_matrix]
    pos_obs      = [np.where(mf == 1) for mf in mask_flat]
    idx = np.sum(mask_matrix[2], axis=0) > 0

    # The reference image experiment centers on positive observed intensities.
    train_matrix = I * Omega
    train_matrix = train_matrix[train_matrix > 0]
    if train_matrix.size == 0:
        raise ValueError("Image centering requires at least one positive observed intensity.")
    train_mean = np.mean(train_matrix)
    Isubmean = I - train_mean
    T = Isubmean * Omega

    hyper_Ku = [[np.log(lengthscaleU[d]), np.log(varianceU[d])] for d in range(2)]
    hyper_Kr = [[np.log(lengthscaleR[d]), np.log(varianceR[d]), np.log(tapering_range)]
                for d in range(2)]

    Ku, Kr = [None] * D, [None] * D
    invKu  = [None] * D

    x = np.arange(1, N[0] + 1)
    Ku[0]    = cov_matern(d_MaternU, hyper_Ku[0], x)
    invKu[0] = np.linalg.inv(Ku[0])
    TaperM   = bohman([hyper_Kr[0][2]], x)
    Kr[0]    = cov_matern(d_MaternR, hyper_Kr[0][:2], x) * TaperM

    x = np.arange(1, N[1] + 1)
    Ku[1]    = cov_matern(d_MaternU, hyper_Ku[1], x)
    invKu[1] = np.linalg.inv(Ku[1])
    TaperM   = bohman([hyper_Kr[1][2]], x)
    Kr[1]    = cov_matern(d_MaternR, hyper_Kr[1][:2], x) * TaperM

    invKu[2] = np.eye(N[2])
    Kr[2]    = np.eye(N[2])

    # ── precompute rfft spectra for the two large Toeplitz kernels ──────────
    d1, d2, d3 = int(N[0]), int(N[1]), int(N[2])
    fft_len1 = 2 * d1
    fft_len2 = 2 * d2
    Kr0_rfft = _embed_circulant_rfft(Kr[0][:, 0], fft_len1)   # fixed throughout
    Kr1_rfft = _embed_circulant_rfft(Kr[1][:, 0], fft_len2)   # fixed throughout
    x_buf    = np.zeros(d1 * d2 * d3)                          # reused scatter buffer

    X = T.copy()
    X[pos_miss] = T.sum() / num_obser
    U = [0.1 * np.random.randn(N[d], R) for d in range(D)]
    M_unfold1 = U[0] @ khatri_rao(U[2], U[1]).T
    M = fold(M_unfold1, N, 0)
    UTvector   = [U[d].T.ravel(order='F') for d in range(D)]
    Rtensor    = np.zeros(N)
    Rvector_temp = np.zeros(d1 * d2 * d3)
    X[pos_miss] = M[pos_miss] + Rtensor[pos_miss]

    d_all      = np.arange(D)
    train_norm = np.linalg.norm(T)
    last_ten   = T.copy()
    psnrf      = np.zeros(maxiter)
    approxU    = [None] * D
    it = 0

    while True:
        Gtensor      = X - Rtensor
        Gtensor_mask = Gtensor * Omega

        # precompute unfoldings of Gtensor_mask for all modes
        Gtensor_unfold = [unfold(Gtensor_mask, d) for d in range(D)]

        for d in range(D):
            dsub = np.delete(d_all, d)
            KrU  = khatri_rao(U[dsub[1]], U[dsub[0]])
            HG   = KrU.T @ Gtensor_unfold[d].T
            UTvector[d], approxU[d] = cg_factorT(
                invKu[d], rho, KrU, mask_matrixT[d], HG, UTvector[d])
            U[d] = UTvector[d].reshape(R, N[d], order='F').T

        M_unfold1 = U[0] @ khatri_rao(U[2], U[1]).T
        M = fold(M_unfold1, N, 0)
        X[pos_miss] = M[pos_miss] + Rtensor[pos_miss]

        if it >= K0:
            Ltensor_mask = (X - M) * Omega
            Rvector_temp[pos_obs[0]], approxE = cg_local(
                gamma, Kr[2],
                Kr1_rfft, fft_len2, Kr0_rfft, fft_len1,
                pos_obs[0], Ltensor_mask, Rvector_temp[pos_obs[0]], x_buf)
            Rvector = kronecker_fft_precomputed(
                Kr[2], Kr1_rfft, fft_len2, Kr0_rfft, fft_len1,
                Rvector_temp, d1, d2, d3)
            Rtensor = Rvector.reshape(N, order='F')
            Rtensor_unfold3_obs = unfold(Rtensor, 2)[:, idx]
            Kr[2] = np.cov(Rtensor_unfold3_obs)
        else:
            Rtensor[:] = 0.0

        X[pos_miss] = M[pos_miss] + Rtensor[pos_miss]
        Xori      = X + train_mean
        Xrecovery = np.clip(Xori, 0, maxP)

        psnr_vals = []
        for c in range(d3):
            mse = np.linalg.norm(I[:, :, c].astype(float) - Xrecovery[:, :, c], 'fro') ** 2 / (d1 * d2)
            psnr_vals.append(10 * np.log10(maxP**2 / mse))
        psnrf[it] = np.mean(psnr_vals)

        it += 1
        print(f"Epoch = {it}, PSNR = {psnrf[it-1]:.4f}")

        tol = np.linalg.norm(X - last_ten) / train_norm
        last_ten = X.copy()
        if tol < epsilon or it >= maxiter:
            break

    return Xori, Rtensor + train_mean, M + train_mean
