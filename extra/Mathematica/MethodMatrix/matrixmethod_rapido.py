# ═════════════════════════════════════════════════════════════════════════════
# matrixmethod_rapido.py — versão otimizada do matrixmethod.py
#
# MESMO RACIOCÍNIO, MESMAS FÓRMULAS. A única mudança de estratégia é ONDE se
# gasta a precisão alta:
#
#   versão antiga:  autovalores de α (82×82 … 202×202) em mpmath  →  ~1400 s (dn = 50)
#                   (mp.inverse + mp.eig em Python puro: centenas de milhões de operações)
#
#   versão nova:    1. monta A0, A1, A2 em precisão alta (como antes; agora O(n²))
#                   2. autovalores APROXIMADOS em precisão dupla (numpy, milissegundos)
#                   3. filtro grosseiro: só os candidatos que já concordam entre as
#                      duas grades em precisão dupla (≥ 2 dígitos)
#                   4. REFINA só esses candidatos até `prec` dígitos, direto na
#                      equação (A0 + ω A1 + ω² A2) Φ = 0: resíduo em mpmath (O(n²)),
#                      correções em numpy  →  nenhuma operação O(n³) em mpmath
#                   5. filtro final com nn, nos valores refinados (como antes)
#
#   O resultado é o mesmo problema discreto do Mathematica, resolvido até `prec`
#   dígitos — só que sem calcular em alta precisão os ~200 autovalores espúrios
#   que o filtro jogaria fora de qualquer jeito.
#
# Outras otimizações (sem mudar nada no resultado):
#   • diag(c)·D virou "multiplicar a linha i de D por c[i]"   (O(n²) em vez de O(n³))
#   • D1 e D2 calculadas juntas (antes D1 era calculada duas vezes)
#   • matrizes como listas Python em vez de mp.matrix (acesso muito mais rápido)
#
# ÁRVORE DE CHAMADAS
#
# StepRWCommonModes(…, ReturnDetails, verbose)
# └── stepRWCommonModesCore
#     ├── _int_ge, validParametersQ (_is_real_number, _to_mpf)        validação
#     ├── buildMatrices(dn0) e buildMatrices(dn1)                     precisão alta
#     │   ├── to_working_precision (_to_mpf)
#     │   ├── stopPointX                      r* → x  (Lambert W)
#     │   ├── chebyshevGrid                   nós de Chebyshev-Lobatto
#     │   ├── derivativeMatrices              D1 e D2 juntas
#     │   ├── localCoefficientMatrix          A0/A1/A2 locais  (escala de linhas)
#     │   └── globalCoefficientMatrix         cola + interface
#     ├── coarseEigenvalues (×2)                                      precisão dupla
#     │       α, β, deslocamento σ, numpy.linalg.eigvals
#     ├── filtro grosseiro (StepRWPrecisionFromMinimalDifference, ≥ 2 dígitos)
#     ├── refineEigenvalue (×2 por candidato)                         precisão mista
#     │       resíduo T(ω)v em mpmath (O(n²)) + correção em numpy
#     ├── StepRWPrecisionFromDifference       filtro final com nn
#     └── sortAndWrapModes (_chop)
#
# Requer: mpmath, numpy
# ═════════════════════════════════════════════════════════════════════════════
import math
import time
from fractions import Fraction

import numpy as np
from mpmath import mp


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


if __name__ == "__main__":
    t = time.time()
    res = StepRWCommonModes(dn1=50, dn2=51, prec=20, rtSTOP=5, LL=2, dL=0, sL=-2, ds=0,
                            ML=Fraction(1, 2), dM=Fraction(1, 20), nn=10,
                            ReturnDetails=True, verbose=True)
    print(f"len(AA)={len(res['AA'])}  len(BB)={len(res['BB'])}  "
          f"len(DD)={len(res['DD'])}  ({time.time() - t:.1f} s)")
    for (w,) in res["DD"]:
        print(mp.nstr(w, 20))
