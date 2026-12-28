# ═════════════════════════════════════════════════════════════════════════════
# qnm_lib.py — FDM (numba) + método de matrizes rápido + cola para o dataset
#
# PARTE 1  FDM: genelist, findrvalue_vetorizado (iguais ao notebook), V_potencial e
#          getEvo (= getEvo_numba do notebook; rc virou argumento, prints com verbose).
# PARTE 2  matrixmethod_rapido.py, copiado sem alteração, exceto 2 linhas no bloco 2b que
#          descartam ω ≈ 0 (o ω = 0 artificial do lado V = 0; refinar ele derruba o job).
# PARTE 3  cola: sortear_params (o seu sorteio), rstar_do_corte, frequencias_matriz,
#          processar_massa (roda as N_IC amostras de uma massa e devolve os resultados).
#
# Requer: numpy, numba, mpmath
# ═════════════════════════════════════════════════════════════════════════════
import math
import time
import warnings
from fractions import Fraction

import numpy as np
from mpmath import mp
from numba import njit


# ═════════════════════════════════════════════════════════════════════════════
# PARTE 1 — FDM (leapfrog em r*, compilado com numba)
# ═════════════════════════════════════════════════════════════════════════════

def genelist(a, b, n):
    return np.linspace(a, b, int(n))


def findrvalue_vetorizado(rstarlist, M, tol=1e-14, max_iter=100):
    """
    Resolve r* = r + 2M*ln(r/(2M) - 1) para r, dado um array de r*,
    usando Newton-Raphson vetorizado (substitui a bisseção ponto a ponto).
    """
    # chute inicial: para r grande, r* ≈ r (assintoticamente)
    r = np.maximum(rstarlist, 2 * M * 1.001)

    for it in range(max_iter):
        f_r = r + 2 * M * np.log(r / (2 * M) - 1) - rstarlist
        flinha = 1.0 + 2 * M / (r - 2 * M)

        r_new = r - f_r / flinha

        # segurança: nunca deixar cair em r <= 2M (log diverge)
        # a derivada fica muito grande perto do horizonte e o passo de Newton pode ser desproporcional.
        # Se isso acontecer para algum elemento do array, em vez de aceitar esse
        # valor, vamos forçar a média entre o valor atual e 2M.
        r_new = np.where(r_new <= 2 * M, (r + 2 * M) / 2, r_new)

        delta = np.max(np.abs(r_new - r))
        # analisa a diferença maxima entre os valores antigos e novos para todos os elementos do array
        r = r_new

        if delta < tol:
            break
        # else:
        #     # print(f"AVISO: Newton não convergiu em {max_iter} iterações.")
        #     # print(f"Maior delta residual: {delta:.3e}")

    return r

def V_potencial(rlist, L, M, rc):
    """Igual ao do notebook; rc agora vem como argumento (antes era variável global)."""
    return np.where(
        rlist <= rc,
        (1.0 - 2 * M / rlist) * (L * (L + 1) / rlist**2 - 6 * M / rlist**3),
        0.0,
    )


@njit(cache=True)
def _evolui_numba(psi0, psi1, HV, c, a0, b0, length, N, psi_collect):
    """Loop de tempo do getEvo, compilado. Mesmas contas, na mesma ordem do original."""
    for ii in range(1, length + 1):
        # janela do original (encolhe 1 ponto de cada lado por passo)
        # ∩ faixa onde ψ pode ser ≠ 0 (fora dela o original calcula 0 exato)
        lo = max(ii, a0 - ii)
        hi = min(N - ii, b0 + ii + 1)
        for j in range(lo, hi):
            p = psi1[j]
            t = p * 2.0                      # 2 * psi1[1:-1]
            r = t - psi0[j]                  # - psi0[1:-1]
            r = r - HV[j] * p                # - (ht**2) * Vv * psi1[1:-1]
            s = psi1[j - 1] - t              # (psi1[:-2] - 2 * psi1[1:-1]
            s = s + psi1[j + 1]              #  + psi1[2:])
            psi0[j] = r + s * c              # + (ht**2 / hr**2) * (...)
        psi0, psi1 = psi1, psi0              # psi0 <- psi1 antigo, psi1 <- novo
        psi_collect[ii - 1] = psi1[length]   # = psi1[length - ii] do original (ponto central)


def getEvo(tmax, rsv, numMax, M, L, pertubation_params, rc, verbose=False):
    """getEvo_numba do notebook. Mudanças: rc é argumento e os prints só saem com verbose=True."""
    av, bv = pertubation_params

    rsmax = 2 * tmax
    rstarlist = genelist(rsv - rsmax/2.0, rsv + rsmax/2.0, numMax)

    hr = float(np.diff(rstarlist[:2])[0])
    ht = 0.5 * hr
    if verbose:
        print(f"ht: {ht}")

    inicio = time.time()
    rlist = findrvalue_vetorizado(rstarlist, M)
    if verbose:
        print(f"Tempo de execução para encontrar rlist0: {time.time() - inicio:.6f} segundos")
        if np.any(rlist <= rc):
            idx_rc = np.argmin(np.abs(rlist - rc))
            print(f"AVISO: O ponto rc = {rc} foi atingido pela malha!")
            print(f"   -> Ponto no grid mais próximo: r = {rlist[idx_rc]:.14f} (Índice: {idx_rc})")
            print(f"   -> Ponto r* correspondente: r* = {rstarlist[idx_rc]:.6f}")
        else:
            print(f"O valor rc = {rc} não foi atingido na malha (r_min = {rlist.min():.4f})")

    Vv = V_potencial(rlist, L, M, rc)

    N = len(rlist)
    length = int((numMax - 1) / 2)
    psi_collect = np.zeros(length)

    HV = (ht**2) * Vv                        # o original fazia (ht**2) * Vv a cada passo
    c = ht**2 / hr**2
    psi0 = np.zeros(N)
    psi1 = ht * np.exp(-((rstarlist - av)**2) / (2 * (bv**2)))

    nz = np.flatnonzero(psi1)                # onde a gaussiana inicial não é 0.0 exato
    a0, b0 = (int(nz[0]), int(nz[-1])) if nz.size else (length, length - 1)

    inicio_loop = time.time()
    _evolui_numba(psi0, psi1, HV, c, a0, b0, length, N, psi_collect)
    if verbose:
        print(f"Tempo de execução do loop: {time.time() - inicio_loop:.6f} segundos")
    return ht, psi_collect



# ═════════════════════════════════════════════════════════════════════════════
# PARTE 2 — matrixmethod_rapido.py (única alteração: descarta ω ≈ 0 no bloco 2b)
# ═════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# Precisão e validação  (iguais à versão anterior)
# ─────────────────────────────────────────────────────────────────────────────

def _to_mpf(v):
    """Converte int, Fraction, str ("1/20"), float, mpf ou complexo real em mpf."""
    if isinstance(v, str):
        v = Fraction(v)
    if isinstance(v, Fraction):
        return mp.mpf(v.numerator) / v.denominator
    if isinstance(v, (complex, mp.mpc)):
        return mp.mpf(v.real)
    return mp.mpf(v)


def to_working_precision(value, prec):
    """toWorkingPrecision[value, prec] := SetPrecision[value, prec]"""
    with mp.workdps(prec):
        return _to_mpf(value)


def _is_real_number(v):
    """TrueQ[NumericQ[v] && Im[N[v]] == 0]"""
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float, Fraction, mp.mpf)):
        return True
    if isinstance(v, (complex, mp.mpc)):
        return v.imag == 0
    if isinstance(v, str):
        try:
            Fraction(v)
            return True
        except ValueError:
            return False
    return False


def _int_ge(v, k):
    """IntegerQ[v] && v >= k  (sem aceitar True/False)."""
    return isinstance(v, int) and not isinstance(v, bool) and v >= k


def validParametersQ(dn, prec, rt, ellL, deltaL, spinL, deltaS, massL, deltaM):
    if not (_int_ge(dn, 2) and _int_ge(prec, 2)):
        return False
    if not all(_is_real_number(v) for v in (rt, ellL, deltaL, spinL, deltaS, massL, deltaM)):
        return False
    mL, dM = _to_mpf(massL), _to_mpf(deltaM)
    return mL > 0 and mL + dM > 0


# ─────────────────────────────────────────────────────────────────────────────
# Montagem das matrizes  (mesmas fórmulas; matrizes como listas de listas)
# ─────────────────────────────────────────────────────────────────────────────

def stopPointX(rt, mass, prec):
    """x do degrau: u = W(e^(r*/2M − 1)), x = u/(1+u)."""
    with mp.workdps(prec):
        u = mp.re(mp.lambertw(mp.exp(rt / (2 * mass) - 1)))
        return u / (1 + u)


def chebyshevGrid(dn, b0, b1, prec):
    """dn+1 nós de Chebyshev-Lobatto em [b0, b1]."""
    with mp.workdps(prec):
        b0, b1 = mp.mpf(b0), mp.mpf(b1)
        return [b0 + (b1 - b0) * (1 - mp.cos(mp.pi * j / dn)) / 2 for j in range(dn + 1)]


def derivativeMatrices(nodes, prec):
    """D1 e D2 pseudoespectrais (fórmula baricêntrica), calculadas juntas."""
    with mp.workdps(prec):
        x = [mp.mpf(v) for v in nodes]
        n = len(x)
        w = [1 / mp.fprod(x[j] - x[k] for k in range(n) if k != j) for j in range(n)]
        D1 = [[mp.mpf(0)] * n for _ in range(n)]
        D2 = [[mp.mpf(0)] * n for _ in range(n)]
        for i in range(n):
            row = D1[i]
            for j in range(n):
                if i != j:
                    row[j] = (w[j] / w[i]) / (x[i] - x[j])
            row[i] = -mp.fsum(row[j] for j in range(n) if j != i)
        for i in range(n):
            row1, row2 = D1[i], D2[i]
            for j in range(n):
                if i != j:
                    row2[j] = 2 * row1[j] * (row1[i] - 1 / (x[i] - x[j]))
            row2[i] = -mp.fsum(row2[j] for j in range(n) if j != i)
        return D1, D2


def localCoefficientMatrix(degree, nodes, d1, d2, ell, spin, mass, prec):
    """(c00 + ω c10 + ω² c20) Φ + (c01 + ω c11) Φ' + c02 Φ'' = 0, numa região.
    diag(c)·D = linha i de D vezes c[i]  →  feito direto, sem produto de matrizes."""
    with mp.workdps(prec):
        x = nodes
        n = len(x)
        I = mp.mpc(0, 1)
        if degree == 0:
            out = []
            for i, xi in enumerate(x):
                c00 = -ell * (ell + 1) + (spin ** 2 - 1) * (1 - xi)
                c01 = (1 - xi) * (1 - 3 * xi)
                c02 = xi * (1 - xi) ** 2
                row = [c01 * a + c02 * b for a, b in zip(d1[i], d2[i])]
                row[i] += c00
                out.append(row)
            return out
        if degree == 1:
            out = []
            for i, xi in enumerate(x):
                c10 = 8 * I * mass * (1 - xi)
                c11 = 4 * I * mass * (1 - 2 * (1 - xi) ** 2)
                row = [c11 * a for a in d1[i]]
                row[i] += c10
                out.append(row)
            return out
        if degree == 2:
            out = [[mp.mpf(0)] * n for _ in range(n)]
            for i, xi in enumerate(x):
                out[i][i] = 16 * mass ** 2 * (2 - xi)
            return out
        raise ValueError("degree deve ser 0, 1 ou 2")


def globalCoefficientMatrix(degree, dn, leftLocal, rightLocal, d1Left, d1Right, interfaceRatio):
    """Cola esquerda + direita; linha dn = interface Φ'_L − ratio·Φ'_R = 0 (só em A0)."""
    n = 2 * dn + 1
    out = [[mp.mpf(0)] * n for _ in range(n)]
    for i in range(dn):                                  # esquerda, sem a última linha
        out[i][0:dn + 1] = leftLocal[i][:]
    for i in range(1, dn + 1):                           # direita, sem a primeira linha
        out[dn + i][dn:n] = rightLocal[i][:]
    if degree == 0:                                      # interface
        out[dn][0:dn + 1] = d1Left[dn][:]
        for j in range(dn + 1):
            out[dn][dn + j] -= interfaceRatio * d1Right[0][j]
    return out


def buildMatrices(dn, prec, rtSTOP, LL, dL, sL, ds, ML, dM):
    """Passos ①–⑦ da versão anterior: devolve A0, A1, A2 globais (listas, precisão alta)."""
    wprec = max(prec, 16)
    with mp.workdps(wprec):
        rt, ellL, deltaL, spinL, deltaS, massL, deltaM = (
            to_working_precision(v, wprec) for v in (rtSTOP, LL, dL, sL, ds, ML, dM))
        ellR, spinR, massR = ellL + deltaL, spinL + deltaS, massL + deltaM

        xLSTOP = stopPointX(rt, massL, wprec)
        xRSTOP = stopPointX(rt, massR, wprec)
        factorL = xLSTOP * (1 - xLSTOP) ** 2 / (2 * massL)      # dx/dr* à esquerda
        factorR = xRSTOP * (1 - xRSTOP) ** 2 / (2 * massR)      # dx/dr* à direita
        ratio = factorR / factorL

        xleft = chebyshevGrid(dn, 0, xLSTOP, wprec)
        xright = chebyshevGrid(dn, xRSTOP, 1, wprec)
        d1left, d2left = derivativeMatrices(xleft, wprec)
        d1right, d2right = derivativeMatrices(xright, wprec)

        coeffs = []
        for degree in range(3):
            localLeft = localCoefficientMatrix(degree, xleft, d1left, d2left, ellL, spinL, massL, wprec)
            localRight = localCoefficientMatrix(degree, xright, d1right, d2right, ellR, spinR, massR, wprec)
            coeffs.append(globalCoefficientMatrix(degree, dn, localLeft, localRight,
                                                  d1left, d1right, ratio))
        return coeffs                                    # [A0, A1, A2]


# ─────────────────────────────────────────────────────────────────────────────
# Etapa rápida: autovalores aproximados em precisão dupla
# ─────────────────────────────────────────────────────────────────────────────

def coarseEigenvalues(A0, A1, A2, sigma=0.1234 + 0.3456j):
    """Mesma linearização e mesmo deslocamento σ da versão anterior, em numpy:
    α = [[A0, A1], [0, I]],  β = [[0, −A2], [I, 0]],  C = (α − σβ)⁻¹β,  ω = σ + 1/μ.
    Devolve os ω finitos como complex do Python (≈ 4 a 9 dígitos corretos)."""
    a0, a1, a2 = (np.asarray(M, dtype=complex) if isinstance(M, np.ndarray) else _to_numpy(M)
                  for M in (A0, A1, A2))
    n = a0.shape[0]
    I, Z = np.eye(n), np.zeros((n, n))
    alpha = np.block([[a0, a1], [Z, I]])
    beta = np.block([[Z, -a2], [I, Z]])
    C = np.linalg.solve(alpha - sigma * beta, beta)
    mus = np.linalg.eigvals(C)
    tol = 1e-10 * np.max(np.abs(mus))                    # μ ≈ 0  ↔  ω infinito
    return [complex(sigma + 1 / mu) for mu in mus if abs(mu) > tol]


# ─────────────────────────────────────────────────────────────────────────────
# Etapa precisa: refinar um autovalor em precisão alta  (precisão MISTA)
# ─────────────────────────────────────────────────────────────────────────────
#
# Problema: achar ω com T(ω) v = 0,  T(ω) = A0 + ω A1 + ω² A2   (n×n, n = 2dn+1)
#
# Método: iteração inversa residual (Neumaier, 1985), em precisão mista
#   ω₀  = palpite da etapa rápida (4 a 9 dígitos corretos)
#   T₀⁻¹ = inversa de T(ω₀) em precisão DUPLA (numpy)            ← só para corrigir
#   v   = T₀⁻¹·1,   w = T₀⁻ᵀ·1      (autovetores direito/esquerdo aproximados)
#   repetir:
#     ω ← raiz de  wᵀ T(ω) v = 0  mais próxima do ω atual       (2º grau, precisão ALTA)
#     r = T(ω) v                                                 (resíduo, precisão ALTA)
#     v ← v − T₀⁻¹ r,  normalizado                               (correção, precisão dupla)
#   pare quando ω parar de mudar
#
# Por que funciona: o resíduo r é calculado com `prec` dígitos, e é ele que define
# onde a iteração para (r = 0 ⟺ T(ω)v = 0). A correção T₀⁻¹ r só precisa apontar
# na direção certa, e para isso a precisão dupla basta. Cada volta ganha alguns
# dígitos, até o limite dado por `prec` e pelo condicionamento do problema.
#
# Custo por volta: 2 produtos matriz-vetor em mpmath (O(n²)) + 1 produto em numpy.
# Nenhuma operação O(n³) em mpmath.
# ─────────────────────────────────────────────────────────────────────────────

def _to_numpy(M):
    return np.array([[complex(z) for z in row] for row in M])


def refineEigenvalue(A0, A1, A2, omega0, prec, floats=None, maxit=25):
    """Refina um autovalor de (A0 + ω A1 + ω² A2) v = 0 até ~prec dígitos.
    A0, A1, A2: listas em precisão alta.  floats: as mesmas em numpy (opcional)."""
    a0, a1, a2 = floats if floats is not None else (_to_numpy(A0), _to_numpy(A1), _to_numpy(A2))
    with mp.workdps(prec):
        n = len(A0)
        a2d = [A2[i][i] for i in range(n)]               # A2 é diagonal
        tol = mp.mpf(10) ** (-(prec - 2))                # meta: ~prec dígitos
        noise = mp.mpf(10) ** (-(prec // 2))             # estagnar abaixo disso = limite numérico
        ones = np.ones(n)

        def float_system(om):
            """T₀⁻¹ em precisão dupla e o vetor esquerdo w = T₀⁻ᵀ·1.
            Se T(ω) for singular em precisão dupla (ω já exato nessa precisão),
            desloca ω um pouquinho: T₀ só serve para corrigir, não precisa ser exato."""
            for eps in (0.0, 1e-12, 1e-10, 1e-8):
                om_e = om * (1 + eps)
                try:
                    T0inv = np.linalg.inv(a0 + om_e * a1 + om_e * om_e * a2)
                    return T0inv, T0inv.T @ ones
                except np.linalg.LinAlgError:
                    continue
            raise np.linalg.LinAlgError("T(ω) singular mesmo após deslocar ω")

        omega = mp.mpc(omega0.real, omega0.imag)
        T0inv, w_f = float_system(complex(omega0))
        v_f = T0inv @ ones
        p = int(np.argmax(np.abs(v_f)))
        v_f = v_f / v_f[p]
        v = [mp.mpc(z.real, z.imag) for z in v_f]
        w = [mp.mpc(z.real, z.imag) for z in w_f]

        last_step, stalls = None, 0
        for _ in range(maxit):
            A0v = [mp.fdot(row, v) for row in A0]        # precisão alta
            A1v = [mp.fdot(row, v) for row in A1]
            A2v = [d * x for d, x in zip(a2d, v)]
            a, b, c = mp.fdot(w, A2v), mp.fdot(w, A1v), mp.fdot(w, A0v)
            disc = mp.sqrt(b * b - 4 * a * c)
            new = min(((-b + disc) / (2 * a), (-b - disc) / (2 * a)), key=lambda z: abs(z - omega))
            step = abs(new - omega)
            omega = new
            r = [x + omega * y + omega * omega * z for x, y, z in zip(A0v, A1v, A2v)]
            d = T0inv @ np.array([complex(z) for z in r])    # correção (precisão dupla)
            v = [vi - mp.mpc(di.real, di.imag) for vi, di in zip(v, d)]
            v = [vi / v[p] for vi in v]
            if step <= tol * abs(omega):
                break                                    # convergiu
            if last_step is not None and step > 0.5 * last_step:
                if step <= noise * abs(omega):
                    break                                # parou de melhorar: limite numérico
                stalls += 1
                if stalls >= 3:                          # não converge (modo muito mal
                    break                                # condicionado): desiste; o filtro nn decide
            last_step = step
            # atualiza T₀⁻¹ e w no ω atual (barato em numpy) → convergência bem mais rápida
            T0inv, w_f = float_system(complex(omega))
            w = [mp.mpc(z.real, z.imag) for z in w_f]
        return omega


# ─────────────────────────────────────────────────────────────────────────────
# Ordenação, régua e filtro  (iguais à versão anterior)
# ─────────────────────────────────────────────────────────────────────────────

def _chop(z, tol):
    re, im = mp.re(z), mp.im(z)
    if abs(re) < tol:
        re = mp.mpf(0)
    if abs(im) < tol:
        return re
    return mp.mpc(re, im)


def sortAndWrapModes(raw):
    tol = mp.mpf("1e-10")
    valid = [z for z in raw if not (mp.isinf(z) or mp.isnan(z))]
    valid = sorted(valid, key=lambda z: -mp.im(z) - tol * mp.re(z))
    return [[_chop(z, tol)] for z in valid]


def StepRWPrecisionFromDifference(omega1, omega2, digits_if_equal=None):
    """Algarismos significativos em comum entre omega1 e omega2."""
    if digits_if_equal is None:
        digits_if_equal = mp.dps
    d = abs(omega1 - omega2)
    if d == 0:
        return digits_if_equal
    digits = math.floor(-mp.log10(d))
    average = abs((omega1 + omega2) / 2)
    scale = 0 if average == 0 else math.floor(mp.log10(average))
    return digits + scale


def StepRWPrecisionFromMinimalDifference(singleMode, refModes, digits_if_equal=None):
    if not singleMode or not refModes:
        return -math.inf
    omega = singleMode[0]
    closest = min((m[0] for m in refModes), key=lambda z: abs(z - omega))
    return StepRWPrecisionFromDifference(omega, closest, digits_if_equal)


# ─────────────────────────────────────────────────────────────────────────────
# Núcleo e porta de entrada
# ─────────────────────────────────────────────────────────────────────────────

def stepRWCommonModesCore(dn0, dn1, prec, rtSTOP, LL, dL, sL, ds, ML, dM, nn,
                          returnDetails=False, verbose=False):
    def log(msg):
        if verbose:
            print(msg)

    # Bloco 1: validação
    if (not (_int_ge(dn0, 2) and _int_ge(dn1, 2) and _int_ge(prec, 2) and _int_ge(nn, 0))
            or not validParametersQ(dn0, prec, rtSTOP, LL, dL, sL, ds, ML, dM)):
        raise ValueError(
            'Specify all of "dn1", "dn2", "prec", "rtSTOP", "LL", "dL", "sL", "ds", '
            '"ML", "dM", "nn". Grid counts must be integers >= 2, prec an integer >= 2, '
            'nn a nonnegative integer, and the masses must be positive.')
    wprec = max(prec, 16)
    t0 = time.time()

    # Bloco 2a: matrizes em precisão alta (as duas grades)
    probA = buildMatrices(dn0, prec, rtSTOP, LL, dL, sL, ds, ML, dM)
    probB = buildMatrices(dn1, prec, rtSTOP, LL, dL, sL, ds, ML, dM)
    log(f"[{time.time() - t0:7.1f} s] matrizes montadas ({2*dn0+1}×{2*dn0+1} e {2*dn1+1}×{2*dn1+1})")

    # Bloco 2b: espectros aproximados (precisão dupla)
    floatA = tuple(_to_numpy(M) for M in probA)
    floatB = tuple(_to_numpy(M) for M in probB)
    coarseA = coarseEigenvalues(*floatA)
    coarseB = coarseEigenvalues(*floatB)
    # ω ≈ 0 nunca é QNM (vem do lado com V = 0, onde A0 tem uma linha nula); se passar no filtro
    # grosseiro, o refinamento chega a ω = 0 exato, T(0) = A0 é singular e dá LinAlgError
    coarseA = [z for z in coarseA if abs(z) > 1e-8]
    coarseB = [z for z in coarseB if abs(z) > 1e-8]
    log(f"[{time.time() - t0:7.1f} s] espectros aproximados: {len(coarseA)} e {len(coarseB)} autovalores")

    # Bloco 3: espectro vazio
    if not coarseA or not coarseB:
        print("At least one run produced no numerical eigenvalues; "
              "there are no modes to compare.")
        empty = {"AA": [], "BB": [], "DD": []}
        return empty if returnDetails else []

    # Bloco 4: lista maior (referência) e menor (percorrida)
    if len(coarseA) >= len(coarseB):
        (maxC, maxP, maxF), (minC, minP, minF) = (coarseA, probA, floatA), (coarseB, probB, floatB)
    else:
        (maxC, maxP, maxF), (minC, minP, minF) = (coarseB, probB, floatB), (coarseA, probA, floatA)

    # Bloco 5a: filtro grosseiro em precisão dupla (só para escolher quem refinar)
    nn_coarse = min(nn, 2)
    maxWrapped = [[z] for z in maxC]
    candidates = [z for z in minC
                  if StepRWPrecisionFromMinimalDifference([z], maxWrapped, 15) >= nn_coarse]
    log(f"[{time.time() - t0:7.1f} s] {len(candidates)} candidatos para refinar (de {len(minC)})")

    # Bloco 5b: refinar candidato e parceiro em precisão alta; filtro final com nn
    refinedMin, refinedMax, DD = {}, {}, []
    for k, z in enumerate(candidates, 1):
        partner = min(maxC, key=lambda q: abs(q - z))
        wmin = refineEigenvalue(*minP, z, wprec, floats=minF)
        wmax = refineEigenvalue(*maxP, partner, wprec, floats=maxF)
        refinedMin[z], refinedMax[partner] = wmin, wmax
        with mp.workdps(wprec):
            digs = StepRWPrecisionFromDifference(wmin, wmax, wprec)
        if digs >= nn:
            DD.append(wmin)
        log(f"[{time.time() - t0:7.1f} s]   {k}/{len(candidates)}  ω ≈ {z:.6f}  →  {digs} dígitos em comum")

    with mp.workdps(wprec):
        DD = sortAndWrapModes(DD)
        log(f"[{time.time() - t0:7.1f} s] pronto: {len(DD)} modos em DD")
        if not returnDetails:
            return DD
        # AA, BB: espectros completos; refinados onde houve refinamento,
        # os demais (espúrios) ficam com a precisão dupla da etapa rápida
        def full(coarse, refined):
            return sortAndWrapModes([refined.get(z, mp.mpc(z.real, z.imag)) for z in coarse])
        refA = refinedMin if minC is coarseA else refinedMax
        refB = refinedMin if minC is coarseB else refinedMax
        return {"AA": full(coarseA, refA), "BB": full(coarseB, refB), "DD": DD}


def StepRWCommonModes(dn1, dn2, prec, rtSTOP, LL, dL, sL, ds, ML, dM, nn, *,
                      ReturnDetails=False, verbose=False):
    """Porta de entrada (parâmetros por nome ou por posição).
    ReturnDetails=True → {"AA", "BB", "DD"};  verbose=True → mostra o tempo de cada etapa."""
    return stepRWCommonModesCore(dn1, dn2, prec, rtSTOP, LL, dL, sL, ds, ML, dM, nn,
                                 returnDetails=bool(ReturnDetails), verbose=bool(verbose))



# ═════════════════════════════════════════════════════════════════════════════
# PARTE 3 — Cola para o dataset (FDM + método de matrizes com os mesmos parâmetros)
# ═════════════════════════════════════════════════════════════════════════════

def sortear_params(M, rng, cfg):
    """O seu sorteio: (a, b, rsv, rc) escalados com M, com ruído."""
    aGaussiana = M * rng.uniform(*cfg["mi_range"])
    bGaussiana = M * rng.uniform(*cfg["var_range"])
    rsv = aGaussiana
    rc = cfg["rc_factor"] * M * rng.uniform(1 - cfg["incerteza_rel"], 1 + cfg["incerteza_rel"])
    return aGaussiana, bGaussiana, rsv, rc


def rstar_do_corte(M, rc, dps=50):
    """rc está em r (como no V_potencial do FDM); o método de matrizes recebe r*:
    r* = rc + 2M ln(rc/(2M) − 1), calculado em mpmath para não perder dígitos."""
    with mp.workdps(dps):
        M_, rc_ = mp.mpf(M), mp.mpf(rc)
        return rc_ + 2 * M_ * mp.log(rc_ / (2 * M_) - 1)


def frequencias_matriz(M, rc, cfg):
    """Mesmo potencial do FDM no método de matrizes:
    esquerda Regge-Wheeler (ℓ = L, s = −2, massa M) até o corte, direita V = 0 (ℓ = 0, s = −1).

    Cada modo físico aparece duas vezes no DD: ω e o espelho −ω* (mesmo |Re|, mesmo Im).
    Por isso cada ω vira o par (|Re ω|, |Im ω|), e pares repetidos contam uma vez só.
    Também sai o ω = 0 artificial (vem do lado V = 0) e modos com Re ≈ 0 (não oscilam).
    Devolve (re, im, rtSTOP) só do modo fundamental (o menos amortecido):
    re = |Re ω₀|, im = |Im ω₀|; NaN se nenhum modo passou no filtro nn."""
    rt = rstar_do_corte(M, rc)
    try:
        DD = StepRWCommonModes(cfg["dn1"], cfg["dn2"], cfg["prec"], rt,
                               cfg["L"], -cfg["L"], -2, 1, M, 0, cfg["nn"])
    except np.linalg.LinAlgError:
        # rede de segurança: matriz singular no refinamento → esta amostra fica com ω = NaN
        # (o script principal imprime "NaN em ω: ..."), em vez de derrubar o job inteiro
        return np.nan, np.nan, float(rt)
    pares = []
    for m in DD:
        z = complex(m[0])
        re, im = abs(z.real), abs(z.imag)
        if abs(z) < 1e-8 or re < 1e-8:                       # ω = 0 artificial / sem oscilação
            continue
        if any(abs(re - r) <= 1e-8 * re and abs(im - q) <= 1e-8 * max(im, 1e-300) for r, q in pares):
            continue                                         # espelho de um modo já guardado
        pares.append((re, im))
    if not pares:
        return np.nan, np.nan, float(rt)
    re0, im0 = min(pares, key=lambda p: p[1])                # fundamental = menos amortecido
    return re0, im0, float(rt)


def processar_massa(i, M, params, cfg):
    """Roda as N_IC amostras de uma massa. params[k] = (a, b, rsv, rc) já sorteados.
    Para cada amostra: FDM (usa a, b, rsv, rc) e método de matrizes (usa só M e rc)."""
    N_IC = len(params)
    length = int((cfg["numMax"] - 1) / 2)

    psi = np.zeros((N_IC, length), dtype=cfg["psi_dtype"])
    ht, rt = np.zeros(N_IC), np.zeros(N_IC)
    omega_re, omega_im = np.full(N_IC, np.nan), np.full(N_IC, np.nan)

    for k, (a, b, rsv, rc) in enumerate(params):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ht[k], psi[k] = getEvo(cfg["tmax"], rsv, cfg["numMax"], M, cfg["L"], (a, b), rc)
        omega_re[k], omega_im[k], rt[k] = frequencias_matriz(M, rc, cfg)

    return i, dict(psi=psi, ht=ht, rtSTOP=rt, omega_re=omega_re, omega_im=omega_im)
