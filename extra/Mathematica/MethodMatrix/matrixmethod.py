# ═════════════════════════════════════════════════════════════════════════════
# ÁRVORE DE CHAMADAS — matrixmethod.py
# ═════════════════════════════════════════════════════════════════════════════
#
# StepRWCommonModes(dn1, dn2, prec, rtSTOP, LL, dL, sL, ds, ML, dM, nn, *, ReturnDetails)  [1×]
# │   porta de entrada (aceita nome ou posição)           → DD  ou  {"AA","BB","DD"}
# │
# └── stepRWCommonModesCore(dn0, dn1, prec, …, nn, returnDetails)                         [1×]
#     │   o núcleo: valida, calcula 2 espectros, filtra   → DD  ou  {"AA","BB","DD"}
#     │
#     ├── _int_ge(v, k)                                                                  [4×]
#     │       v é inteiro (não bool) e ≥ k?                → True / False
#     │
#     ├── validParametersQ(dn, prec, rt, ellL, dL, sL, ds, ML, dM)                        [1×]
#     │   │   parâmetros válidos?                          → True / False
#     │   ├── _is_real_number(v)                                                         [7×]
#     │   │       é número real? (int, float, Fraction, mpf, str, complexo com Im = 0)
#     │   └── _to_mpf(v)                                                                 [2×]
#     │           converte ML e dM em mpf para comparar com 0
#     │
#     ├── StepRWCompute(dn, prec, rtSTOP, LL, dL, sL, ds, ML, dM)        [2×: dn0 → AA, dn1 → BB]
#     │   │   um espectro inteiro                          → [[ω₁], [ω₂], …]  (~80 / ~84)
#     │   │
#     │   ├── validParametersQ(…)                                         [1× por espectro]
#     │   │   ├── _is_real_number(v)                                      [7×]
#     │   │   └── _to_mpf(v)                                              [2×]
#     │   │
#     │   ├── to_working_precision(value, prec)                           [7×]
#     │   │   │   parâmetro → mpf com wprec dígitos
#     │   │   └── _to_mpf(v)                                              [7×]
#     │   │
#     │   ├── stopPointX(rt, mass, prec)                                  [2×: massL, massR]
#     │   │   │   r* → x do degrau em cada régua           → xLSTOP, xRSTOP
#     │   │   ├── mp.exp
#     │   │   ├── mp.lambertw                                             (W de Lambert)
#     │   │   └── mp.re
#     │   │
#     │   │   (factorL, factorR, ratio: contas diretas, sem função)
#     │   │
#     │   ├── chebyshevGrid(dn, b0, b1, prec)                             [2×: esquerda, direita]
#     │   │   │   nós de Chebyshev-Lobatto em [b0, b1]     → xleft, xright  (21 nós cada)
#     │   │   ├── mp.cos
#     │   │   └── mp.pi
#     │   │
#     │   ├── derivativeMatrix(order, nodes, prec)                        [4×: 1/2 × esq/dir]
#     │   │   │   matriz de derivação pseudoespectral      → d1left, d2left, d1right, d2right (21×21)
#     │   │   ├── mp.fprod                                                (pesos wⱼ)
#     │   │   ├── mp.zeros
#     │   │   └── mp.fsum                                                 (diagonal = −Σ linha)
#     │   │
#     │   ├── localCoefficientMatrix(degree, nodes, d1, d2, ell, spin, mass)   [6×: 3 graus × esq/dir]
#     │   │   │   a equação numa região                    → A0/A1/A2 local  (21×21)
#     │   │   ├── mp.mpc                                                  (unidade imaginária I)
#     │   │   └── mp.diag
#     │   │
#     │   ├── globalCoefficientMatrix(degree, dn, esq, dir, d1L, d1R, ratio)   [3×: um por grau]
#     │   │   │   cola esquerda + direita + interface      → A0/A1/A2 global (41×41) → coeffs
#     │   │   └── mp.zeros
#     │   │
#     │   │   (mp.eye, mp.zeros: identidade e zero para os blocos)
#     │   │
#     │   ├── _block2x2(A, B, C, D)                                       [2×: α e β]
#     │   │   │   ArrayFlatten: 4 blocos → 1 matriz        → α, β  (82×82)
#     │   │   └── mp.zeros
#     │   │
#     │   ├── generalizedEigenvalues(alpha, beta, sigma)                  [1×]
#     │   │   │   resolve α v = ω β v (deslocamento σ)     → [ω₁, ω₂, …]  (~80, sem os ∞)
#     │   │   ├── mp.mpc                                                  (σ)
#     │   │   ├── mp.inverse                                              ((α − σβ)⁻¹)
#     │   │   └── mp.eig                                                  (autovalores μ; a mais lenta)
#     │   │
#     │   └── sortAndWrapModes(raw)                                       [1×]
#     │       │   filtra ∞/NaN, ordena, limpa, embrulha     → [[ω₁], [ω₂], …]
#     │       ├── mp.isinf, mp.isnan
#     │       ├── mp.im, mp.re                                            (chave de ordenação)
#     │       └── _chop(z, tol)                                           [~80×: um por ω]
#     │           │   zera partes < 10⁻¹⁰
#     │           └── mp.re, mp.im, mp.mpc
#     │
#     │   (bloco 3: AA ou BB vazio? → aviso e retorno vazio)
#     │   (bloco 4: modesMax / modesMin por tamanho — sem função)
#     │
#     └── StepRWPrecisionFromMinimalDifference(singleMode, refModes)     [~80×: um por modo da menor]
#         │   acha o vizinho mais próximo e mede         → nº de dígitos em comum (ou −∞)
#         │
#         └── StepRWPrecisionFromDifference(omega1, omega2)              [~80×]
#             │   a régua: algarismos significativos iguais  → digits + scale
#             └── mp.log10
#
# ═════════════════════════════════════════════════════════════════════════════
# LEGENDA
#   [n×]   quantas vezes é chamada numa execução (dn = 20/21)
#   →      o que a função devolve
#   mp.…   função pronta do mpmath (folha da árvore)
#
# CONTAGEM TOTAL (uma execução)
#   StepRWCompute ................... 2×   (o trabalho pesado, cada um ~49 s no seu teste)
#   derivativeMatrix ................ 8×   (4 por espectro)
#   localCoefficientMatrix ......... 12×   (6 por espectro)
#   globalCoefficientMatrix ......... 6×   (3 por espectro)
#   generalizedEigenvalues .......... 2×   (1 por espectro; o mp.eig dentro dele domina o tempo)
#   StepRWPrecisionFromMinimalDifference / FromDifference ... ~80× cada (o filtro)
# ═════════════════════════════════════════════════════════════════════════════
import math
from mpmath import mp
from fractions import Fraction

DEBUG_PREC = False   # ligue para True quando quiser conferir

def _log_prec(nome):
    if DEBUG_PREC:
        print(f"{nome}: rodando com mp.dps = {mp.dps}")

def to_working_precision(value, prec):
    with mp.workdps(prec):
        # com mp.workdps declarado, a precisão é ajustado dentro da função, mas não afeta globalmente
        return _to_mpf(value)

def chebyshevGrid(dn_integer, b0, b1, prec_integer):
    with mp.workdps(prec_integer):
        b0, b1 = mp.mpf(b0), mp.mpf(b1)
        return [b0 + (b1 - b0) * (1 - mp.cos(mp.pi * j / dn_integer)) / 2 for j in range(dn_integer + 1)]

def stopPointX(rt_, mass_, prec_integer):
    with mp.workdps(prec_integer):
        u = mp.re(mp.lambertw(mp.exp(rt_ / (2 * mass_) - 1)))
        return u / (1 + u)


def derivativeMatrix(order, nodes, prec):
    """Matriz de derivação pseudoespectral (order = 1 ou 2) nos nós dados."""
    # (c00 + ω c10 + ω² c20) Φ + (c01 + ω c11) Φ′ + c02 Φ″ = 0

    # nós da grade: x₀, x₁, ..., x_dn                     (xleft ou xright)
    #         │  ideia: por dn+1 pontos passa UM polinômio de grau dn;
    #         │         derivar Φ = derivar esse polinômio e ler nos nós
    #         ▼
    # passo 1 — pesos:   wⱼ = 1 / ∏ₖ≠ⱼ (xⱼ − xₖ)                (um número por nó) peso baricentrico
    #         ▼
    # passo 2 — fora da diagonal:   D1[i,j] = (wⱼ/wᵢ) / (xᵢ − xⱼ),   i ≠ j veio da derivada do polinomio de lagrande
    #         ▼
    # passo 3 — diagonal:   D1[i,i] = −Σⱼ≠ᵢ D1[i,j]              (derivada de constante = 0)
    #         ▼
    # D1   ((dn+1)×(dn+1))            →  D1 · Φ = Φ'  nos nós
    #         │  passo 4 — segunda derivada:
    #         │     D2[i,j] = 2·D1[i,j]·(D1[i,i] − 1/(xᵢ − xⱼ)),   D2[i,i] = −Σⱼ≠ᵢ D2[i,j]
    #         ▼
    # D2   ((dn+1)×(dn+1))            →  D2 · Φ = Φ''  nos nós
    _log_prec(f"derivativeMatrix(order={order})")
    with mp.workdps(prec):
        x = [mp.mpf(v) for v in nodes]
        n = len(x)
        # Passo 1: pesos baricêntricos
        w = [1 / mp.fprod(x[j] - x[k] for k in range(n) if k != j) for j in range(n)]
        # Passos 2 e 3: D1
        D1 = mp.zeros(n, n)
        for i in range(n):
            for j in range(n):
                if i != j:
                    D1[i, j] = (w[j] / w[i]) / (x[i] - x[j])
            D1[i, i] = -mp.fsum(D1[i, j] for j in range(n) if j != i)
        if order == 1:
            return D1
        # Passo 5: D2
        D2 = mp.zeros(n, n)
        for i in range(n):
            for j in range(n):
                if i != j:
                    D2[i, j] = 2 * D1[i, j] * (D1[i, i] - 1 / (x[i] - x[j]))
            D2[i, i] = -mp.fsum(D2[i, j] for j in range(n) if j != i)
        return D2


def localCoefficientMatrix(degree, nodes, d1, d2, ell, spin, mass):
    # (c00 + ω c10 + ω² c20) Φ + (c01 + ω c11) Φ′ + c02 Φ″ = 0

    # ─────────────────────────────────────────────────────────────────────────────
    # localCoefficientMatrix — exemplo com a grade esquerda, dn = 2 (matrizes 3×3)
    # parâmetros: ℓ = 2, s = −2, M = 1/2
    #
    # ENTRADAS
    #   nós x (xleft) = [ 0,  0.373,  0.745 ]
    #
    #        ┌ -4.025   5.367  -1.342 ┐            ┌  7.201  -14.402   7.201 ┐
    #   D1 = │ -1.342   0       1.342 │       D2 = │  7.201  -14.402   7.201 │
    #        └  1.342  -5.367   4.025 ┘            └  7.201  -14.402   7.201 ┘
    #
    # COEFICIENTES EM CADA NÓ  (cada linha vira a diagonal de uma matriz)
    #                                   x=0      x=0.373   x=0.745
    #   c00 = −ℓ(ℓ+1) + (s²−1)(1−x)     -3       -4.118    -5.236
    #   c01 = (1−x)(1−3x)                1       -0.074    -0.315
    #   c02 = x(1−x)²                    0        0.147     0.048    ← zera no horizonte
    #   c10 = 8iM(1−x)                   4i       2.509i    1.019i
    #   c11 = 4iM(1−2(1−x)²)            -2i       0.426i    1.741i
    #   c20 = 16M²(2−x)                  8        6.509     5.019
    #
    # ── degree = 0 ──  A0 = diag(c00) + diag(c01)·D1 + diag(c02)·D2
    #
    #   ┌ -3      0       0     ┐   ┌ -4.025   5.367  -1.342 ┐   ┌  0       0       0     ┐
    #   │  0     -4.118   0     │ + │  0.099   0      -0.099 │ + │  1.056  -2.112   1.056 │
    #   └  0      0      -5.236 ┘   └ -0.422   1.689  -1.267 ┘   └  0.348  -0.696   0.348 ┘
    #         diag(c00)                  diag(c01)·D1                 diag(c02)·D2
    #                                (linha i de D1 × c01[i])     (linha 0 = 0: horizonte)
    #
    #        ┌ -7.025   5.367  -1.342 ┐
    #   A0 = │  1.155  -6.230   0.957 │
    #        └ -0.074   0.993  -6.155 ┘
    #
    # ── degree = 1 ──  A1 = diag(c10) + diag(c11)·D1
    #
    #   ┌ 4i      0        0      ┐   ┌  8.050i  -10.734i   2.683i ┐
    #   │ 0       2.509i   0      │ + │ -0.571i    0        0.571i │
    #   └ 0       0        1.019i ┘   └  2.335i   -9.341i   7.006i ┘
    #         diag(c10)                       diag(c11)·D1
    #
    #        ┌ 12.050i  -10.734i   2.683i ┐
    #   A1 = │ -0.571i    2.509i   0.571i │
    #        └  2.335i   -9.341i   8.025i ┘
    #
    # ── degree = 2 ──  A2 = diag(c20)          (sem derivada: só diagonal)
    #
    #        ┌ 8       0       0     ┐
    #   A2 = │ 0       6.509   0     │
    #        └ 0       0       5.019 ┘
    #
    # OBSERVAÇÕES
    #   • diag(c)·D  =  cada linha i de D multiplicada pelo coeficiente do nó i
    #   • c02 = 0 em x = 0  →  linha 0 de diag(c02)·D2 some  (condição de contorno automática)
    #   • A1 é toda imaginária (vem de ∂t → −iω);  A0 e A2 são reais
    #   • a grade direita usa o mesmo esquema, com xright e ℓ+dL, s+ds, M+dM
    #   • com dn = 20, as matrizes são 21×21, com a mesma estrutura
    # ─────────────────────────────────────────────────────────────────────────────
    _log_prec(f"localCoefficientMatrix(degree={degree})")
    x = nodes                                    # With[{x = nodes}, ...]
    I = mp.mpc(0, 1)                             # unidade imaginária
    if degree == 0:
        c00 = [-ell*(ell + 1) + (spin**2 - 1)*(1 - xi) for xi in x]
        c01 = [(1 - xi)*(1 - 3*xi)                     for xi in x]
        c02 = [xi*(1 - xi)**2                          for xi in x]
        return mp.diag(c00) + mp.diag(c01)*d1 + mp.diag(c02)*d2
    if degree == 1:
        c10 = [8*I*mass*(1 - xi)               for xi in x]
        c11 = [4*I*mass*(1 - 2*(1 - xi)**2)    for xi in x]
        return mp.diag(c10) + mp.diag(c11)*d1
    if degree == 2:
        c20 = [16*mass**2*(2 - xi) for xi in x]
        return mp.diag(c20)
    raise ValueError("degree deve ser 0, 1 ou 2")

# globalCoefficientMatrix tem como objetivo combinar duas matrizes de operadores diferenciais, uma definida à esquerda e outra à direita, em uma única matriz global, introduzindo uma condição de interface entre as duas regiões.

def globalCoefficientMatrix(degree, dn, leftLocal, rightLocal, d1Left, d1Right, interfaceRatio):

    # ─────────────────────────────────────────────────────────────────────────────
    # globalCoefficientMatrix — exemplo com dn = 2, degree = 0
    #
    # ENTRADAS (3×3 cada)
    #                 ┌ -7.025   5.367  -1.342 ┐                ┌  1.217  -10.433   4.052 ┐ ← descartada
    #   leftLocal  =  │  1.155  -6.230   0.957 │   rightLocal = │  1.652   -7.304   0.070 │
    #                 └ -0.074   0.993  -6.155 ┘ ← descartada   └  0.000    0.000  -6.000 ┘
    #
    #   d1Left[2, :]  (última linha: Φ'_L no degrau)    = [  1.342   -5.367    4.025 ]
    #   d1Right[0, :] (primeira linha: Φ'_R no degrau)  = [-10.778   14.371   -3.593 ]
    #   interfaceRatio = factorR/factorL = 1.0513
    #
    # PASSO 0 — n = 2·dn + 1 = 5;  out = matriz 5×5 de zeros
    #
    #   incógnitas (colunas):   ΦL0    ΦL1    Φ*     ΦR1    ΦR2
    #                            └ esquerda ┘   ↑     └ direita ┘
    #                                       degrau (índice dn = 2, compartilhado)
    #
    # PASSO 1 — linhas 0..1 de out  ←  linhas 0..1 da esquerda  (colunas 0..2)
    #
    #        ┌ -7.025   5.367  -1.342   0       0     ┐
    #        │  1.155  -6.230   0.957   0       0     │
    #   out =│  0       0       0       0       0     │
    #        │  0       0       0       0       0     │
    #        └  0       0       0       0       0     ┘
    #
    # PASSO 2 — linhas 3..4 de out  ←  linhas 1..2 da direita  (colunas 2..4)
    #
    #        ┌ -7.025   5.367  -1.342   0       0     ┐
    #        │  1.155  -6.230   0.957   0       0     │
    #   out =│  0       0       0       0       0     │
    #        │  0       0       1.652  -7.304   0.070 │
    #        └  0       0       0       0      -6.000 ┘
    #
    # PASSO 3 — linha 2 (interface), só se degree == 0
    #   3a) colunas 0..2  ←  d1Left[2, :]
    #        linha 2 = [ 1.342  -5.367   4.025   0        0     ]
    #   3b) colunas 2..4  −=  1.0513 × d1Right[0, :]
    #        col 2:  4.025 − 1.0513×(−10.778) =  15.356
    #        col 3:  0     − 1.0513×( 14.371) = −15.108
    #        col 4:  0     − 1.0513×(−3.593)  =   3.777
    #        linha 2 = [ 1.342  -5.367  15.356  -15.108   3.777 ]
    #
    # RESULTADO (A0 global, 5×5)
    #
    #        ┌ -7.025   5.367  -1.342    0        0     ┐  ← equação esquerda em xL0
    #        │  1.155  -6.230   0.957    0        0     │  ← equação esquerda em xL1
    #   out =│  1.342  -5.367  15.356  -15.108    3.777 │  ← INTERFACE: Φ'_L − ratio·Φ'_R = 0
    #        │  0       0       1.652   -7.304    0.070 │  ← equação direita em xR1
    #        └  0       0       0        0       -6.000 ┘  ← equação direita em xR2
    #
    # OBSERVAÇÕES
    #   • a coluna 2 (Φ*) é das duas regiões  →  Φ contínua no degrau, automaticamente
    #   • a última linha da esquerda e a primeira da direita (equação no degrau)
    #     são descartadas; no lugar delas entra a linha de interface
    #   • degree = 1 e 2: passos 1 e 2 iguais, mas a linha 2 fica toda ZERO
    #     (a condição de interface não tem ω)
    #   • com dn = 20: duas matrizes 21×21  →  uma matriz 41×41
    # ─────────────────────────────────────────────────────────────────────────────
    n = 2 * dn + 1
    out = mp.zeros(n, n)                              # ConstantArray[0, {n, n}]

    # linhas 0..dn-1  ←  linhas 0..dn-1 da esquerda (descarta a última)
    for i in range(dn):
        for j in range(dn + 1):
            out[i, j] = leftLocal[i, j]

    # linhas dn+1..n-1  ←  linhas 1..dn da direita (descarta a primeira)
    for i in range(1, dn + 1):
        for j in range(dn + 1):
            out[dn + i, dn + j] = rightLocal[i, j]

    # linha dn: condição de interface (só em A0)
    if degree == 0:
        for j in range(dn + 1):
            out[dn, j] = d1Left[dn, j]                # Φ'_L no degrau
        for j in range(dn + 1):
            out[dn, dn + j] -= interfaceRatio * d1Right[0, j]   # − ratio · Φ'_R no degrau
    # out o matriz global de coeficientes para o grau especificado, combinando as regiões esquerda e direita com a condição de interface.
    return out


def _is_real_number(v):
    """Equivale a TrueQ[NumericQ[v] && Im[N[v]] == 0]."""
    if isinstance(v, bool):                                  # True/False não contam
        return False
    if isinstance(v, (int, float, Fraction, mp.mpf)):        # reais
        return True
    if isinstance(v, (complex, mp.mpc)):                     # complexo: só se Im = 0
        return v.imag == 0
    if isinstance(v, str):                                   # "1/20", "0.05"
        try:
            Fraction(v)
            return True
        except ValueError:
            return False
    return False

def _to_mpf(v):
    """Converte um número real aceito acima para mp.mpf (para poder comparar)."""
    if isinstance(v, str):
        v = Fraction(v)
    if isinstance(v, Fraction):
        return mp.mpf(v.numerator) / v.denominator
    if isinstance(v, (complex, mp.mpc)):
        return mp.mpf(v.real)
    return mp.mpf(v)

def validParametersQ(dn, prec, rt, ellL, deltaL, spinL, deltaS, massL, deltaM):
    # IntegerQ[dn] && dn >= 2
    if not (isinstance(dn, int) and not isinstance(dn, bool) and dn >= 2):
        return False
    # IntegerQ[prec] && prec >= 2
    if not (isinstance(prec, int) and not isinstance(prec, bool) and prec >= 2):
        return False
    # And @@ (TrueQ[NumericQ[#] && Im[N[#]] == 0] & /@ {...})
    if not all(_is_real_number(v) for v in (rt, ellL, deltaL, spinL, deltaS, massL, deltaM)):
        return False
    # TrueQ[massL > 0 && massL + deltaM > 0]
    mL, dM = _to_mpf(massL), _to_mpf(deltaM)
    # ter to_mpf é so para garantir que na passar valor para variavel se passasse "1/2" na massa, nao dar erro no tipo de variavel
    return mL > 0 and mL + dM > 0



def _chop(z, tol):
    """Equivale a Chop: zera partes real/imaginária menores que tol."""
    re, im = mp.re(z), mp.im(z)
    if abs(re) < tol:
        re = mp.mpf(0)
    if abs(im) < tol:
        im = mp.mpf(0)
    return mp.mpc(re, im)

def sortAndWrapModes(raw):
    tol = mp.mpf("1e-10")
    # 1. Select: só números finitos (descarta ∞ e NaN, o "Indeterminate")
    valid = [z for z in raw if not (mp.isinf(z) or mp.isnan(z))]
    # 2. SortBy com a mesma chave, ordena com a parte imaginária crescente
    valid = sorted(valid, key=lambda z: -mp.im(z) - tol * mp.re(z))
    # 3 e 4. Chop e List /@
    return [[_chop(z, tol)] for z in valid]


def _block2x2(A, B, C, D):
    """ArrayFlatten[{{A, B}, {C, D}}] para quatro mp.matrix do mesmo tamanho."""
    s = A.rows
    M = mp.zeros(2 * s, 2 * s)
    for i in range(s):
        for j in range(s):
            M[i, j] = A[i, j]
            M[i, s + j] = B[i, j]
            M[s + i, j] = C[i, j]
            M[s + i, s + j] = D[i, j]
    return M

def generalizedEigenvalues(alpha, beta, sigma=None):
    """Eigenvalues[{alpha, beta}]: omega tal que alpha.v == omega beta.v.
    Usa deslocamento: (alpha - sigma beta)^-1 beta v = 1/(omega - sigma) v,
    que funciona mesmo quando alpha é singular (ex.: L = 0 num dos lados).
    mu ~ 0 corresponde a omega infinito (descartado)."""
    # ═════════════════════════════════════════════════════════════════════════════
    # generalizedEigenvalues(alpha, beta)  —  mapa detalhado
    #
    #   exemplo A (normal):        α = [[2, −3], [0, 1]]   β = [[0, −1], [1, 0]]
    #                              (vem de 2 − 3ω + ω² = 0  →  raízes 1 e 2)
    #   exemplo B (β singular):    α = [[1, 2], [3, 4]]    β = [[1, 0], [0, 0]]
    #                              (2ª linha de β = 0, como a linha de interface de A2)
    #   σ = 0.5 nos exemplos  (no código: σ = 0.1234 + 0.3456i)
    # ═════════════════════════════════════════════════════════════════════════════
    #
    # ── PASSO 0: o problema ─────────────────────────────────────────────────────
    #
    # α v = ω β v                                  problema GENERALIZADO (duas matrizes)
    #   queremos v ≠ 0  ⟺  det(α − ω β) = 0
    #   o mpmath só tem mp.eig(C), que resolve C v = μ v  (UMA matriz)
    #   → é preciso transformar duas matrizes em uma
    #
    #         │  por que não fazer C = β⁻¹ α ?
    #         │    β é SINGULAR (linha de interface de A2 = 0) → β⁻¹ não existe
    #         │  por que não fazer C = α⁻¹ β ?
    #         │    α pode ser singular (ex.: ℓ = 0 de um lado) → α⁻¹ pode não existir
    #         │  solução: inverter uma COMBINAÇÃO que sempre é invertível: α − σβ
    #         ▼
    # ── PASSO 1: escolher σ ─────────────────────────────────────────────────────
    #
    # σ = um número complexo qualquer que NÃO seja autovalor
    #   se σ fosse autovalor, det(α − σβ) = 0  →  sem inversa
    #   σ = 0 é a PIOR escolha (α singular ⟺ ω = 0 é autovalor)
    #   Im σ > 0: os QNMs têm Im ω < 0  →  σ fica no outro semiplano, longe deles
    #
    #   código:  sigma = mp.mpc("0.1234", "0.3456")
    #
    #         │  subtrair σ β v dos dois lados de  α v = ω β v
    #         ▼
    # ── PASSO 2: deslocar ───────────────────────────────────────────────────────
    #
    # α v − σ β v = ω β v − σ β v
    # (α − σβ) v = (ω − σ) β v                     ainda generalizado, mas agora
    #                                               (α − σβ) é invertível
    #
    #   A:  α − 0.5β = ┌  2    −2.5 ┐      B:  α − 0.5β = ┌ 0.5   2 ┐
    #                  └ −0.5   1   ┘                     └ 3     4 ┘
    #                  det = 0.75 ≠ 0 ✓                   det = −4 ≠ 0 ✓
    #
    #         │  multiplicar os dois lados pela inversa de (α − σβ)
    #         ▼
    # ── PASSO 3: inverter ───────────────────────────────────────────────────────
    #
    # v = (ω − σ) (α − σβ)⁻¹ β v
    #
    #   A:  (α − 0.5β)⁻¹ = ┌ 1.333  3.333 ┐   B:  (α − 0.5β)⁻¹ = ┌ −1      0.5   ┐
    #                      └ 0.667  2.667 ┘                      └  0.75  −0.125 ┘
    #
    #   código:  mp.inverse(alpha - sigma * beta)
    #            (a etapa mais cara junto com o eig: matriz 82×82 com dn = 20)
    #
    #         │  dividir por (ω − σ)  e dar nomes:
    #         │     C = (α − σβ)⁻¹ β         μ = 1/(ω − σ)
    #         ▼
    # ── PASSO 4: o problema comum ───────────────────────────────────────────────
    #
    # C v = μ v                                    problema COMUM (uma matriz)
    #   mesmo v do problema original; só o autovalor mudou de "nome": ω → μ
    #
    #   A:  C = ┌ 3.333  −1.333 ┐               B:  C = ┌ −1     0 ┐
    #           └ 2.667  −0.667 ┘                       └  0.75  0 ┘
    #                                                   (2ª coluna = 0, herdada de β)
    #
    #   código:  C = mp.inverse(alpha - sigma * beta) * beta
    #
    #         │  mp.eig(C): por dentro, o algoritmo QR
    #         │    rotações sucessivas deixam C TRIANGULAR (forma de Schur)
    #         │    os autovalores ficam na diagonal  →  μ₁, μ₂, …, μₙ
    #         ▼
    # ── PASSO 5: autovalores μ ──────────────────────────────────────────────────
    #
    # μ₁, μ₂, …, μₙ                                um por linha de C
    #                                               (dn = 20: n = 82;  dn = 21: n = 86)
    #   A:  μ = 2,  μ = 0.667
    #   B:  μ = −1, μ = 0        ← μ = 0 por causa da coluna zero de C (β singular)
    #
    #   código:  mus = mp.eig(C, left=False, right=False)
    #            left/right=False: só os valores, sem os autovetores v
    #
    #         │  μ = 1/(ω − σ)  →  quando ω → ∞,  μ → 0
    #         │  então μ ≈ 0 NÃO é modo físico: é o "ω infinito" da linha zero de A2
    #         ▼
    # ── PASSO 6: descartar μ ≈ 0 ────────────────────────────────────────────────
    #
    # tol = 10^(−dps/2)                            "zero na prática"
    #   dps = 50  →  tol = 10⁻²⁵
    #   (metade dos dígitos: margem para o erro de arredondamento do eig)
    # tol: não existe no Mathematica. Lá, o QZ devolve os ω infinitos como
    # ComplexInfinity, removidos no sortAndWrapModes. Aqui, eles aparecem como
    # μ ≈ 0 (μ = 1/(ω − σ)), e precisam ser removidos antes de fazer 1/μ.
    #
    #   A:  2 e 0.667  >  tol  →  ficam os dois
    #   B:  −1  >  tol → fica;     0  <  tol → DESCARTADO
    #
    #   código:  tol = mp.mpf(10) ** (-(mp.dps // 2))
    #            ... if abs(mu) > tol
    #
    #         │  desfazer o deslocamento:  μ = 1/(ω − σ)  ⟺  ω = σ + 1/μ
    #         ▼
    # ── PASSO 7: voltar para ω ──────────────────────────────────────────────────
    #
    # ω = σ + 1/μ                                  o σ some aqui: só serviu para a inversão
    #
    #   A:  0.5 + 1/2 = 1         0.5 + 1/0.667 = 2
    #   B:  0.5 + 1/(−1) = −0.5
    #
    #   código:  return [sigma + 1 / mu for mu in mus if abs(mu) > tol]
    #
    #         │  conferir no problema original:  det(α − ω β) = 0 ?
    #         ▼
    # ── PASSO 8: fechar o ciclo ─────────────────────────────────────────────────
    #
    # det(α − ω β) = 0  ✓                          (o mesmo ponto de partida)
    #   A:  2 − 3·1 + 1² = 0 ✓        2 − 3·2 + 2² = 0 ✓
    #   B:  det(α − ωβ) = 4(1 − ω) − 6  →  ω = −0.5 ✓   (e o ∞ já foi descartado)
    #
    #         ▼
    # values = [ω₁, ω₂, …]                         frequências candidatas
    #   ainda na ordem arbitrária do mp.eig, ainda com os espúrios
    #   → próxima etapa: sortAndWrapModes (ordena, Chop, embrulha em [ω])
    #   → depois: filtro nn entre dn1 e dn2 (separa físicos de espúrios)
    #
    # ═════════════════════════════════════════════════════════════════════════════
    # RESUMO DAS TRANSFORMAÇÕES
    #   α v = ω β v  →  (α − σβ) v = (ω − σ) β v  →  C v = μ v  →  μ  →  ω = σ + 1/μ
    #   2 matrizes       deslocar                    1 matriz      eig    voltar
    #
    # TAMANHOS (dn = 20)
    #   α, β, α − σβ, C  :  82 × 82
    #   μ                :  82 valores  →  ~80 ω  (alguns μ ≈ 0 descartados)
    # ═════════════════════════════════════════════════════════════════════════════
    if sigma is None:
        sigma = mp.mpc("0.1234", "0.3456")      # valor "genérico", longe dos autovalores típicos
    C = mp.inverse(alpha - sigma * beta) * beta
    mus = mp.eig(C, left=False, right=False)
    tol = mp.mpf(10) ** (-(mp.dps // 2))
    return [sigma + 1 / mu for mu in mus if abs(mu) > tol]

def StepRWCompute(dn, prec, rtSTOP, LL, dL, sL, ds, ML, dM):
    if not validParametersQ(dn, prec, rtSTOP, LL, dL, sL, ds, ML, dM):
        raise ValueError("Invalid parameters: ...")

    wprec = max(prec, 16)
    #16 veio de MachinePrecision de Mathematica
    with mp.workdps(wprec):                                    # ≈ Block[{$MinPrecision = wprec}, ...]
        rt, ellL, deltaL, spinL, deltaS, massL, deltaM = (
            to_working_precision(v, wprec) for v in (rtSTOP, LL, dL, sL, ds, ML, dM))
        ellR, spinR, massR = ellL + deltaL, spinL + deltaS, massL + deltaM

        xLSTOP = stopPointX(rt, massL, wprec)
        xRSTOP = stopPointX(rt, massR, wprec)

        # r* = r + 2M ln(r/2M − 1)
        #         │  derivar:  dr/dr* = 1 − 2M/r = x,   dx/dr = 2M/r² = (1 − x)²/(2M)
        #         ▼
        # dx/dr* = x(1 − x)²/(2M) são factorL e R
        #         │  integrar:  1/[x(1−x)²] = 1/x + 1/(1−x) + 1/(1−x)²
        #         ▼
        # r* = 2M[ln(x/(1−x)) + 1/(1−x)]
        #         │  inverter:  u = x/(1−x)  →  u·eᵘ = e^(r*/2M − 1)  →  u = W(…)
        #         ▼
        # x(r*) = W/(1 + W)
        #         │  fechar:  r = 2M(1 + u)  →  r + 2M ln(r/2M − 1) = r*  ✓
        #         ▼
        # r* = r + 2M ln(r/2M − 1)      (o mesmo ponto de partida)


        # r*	coordenada tartaruga	a régua “verdadeira”, igual dos dois lados; a física é escrita nela
        # x	1 − 2M/r	a régua das grades; muda de escala quando M muda
        # stopPointX	x(r*)	“onde, na régua x de cada lado, fica o degrau?”
        # factor	dx/dr*	“qual é a escala da régua x, naquele ponto?”
        # ratio	factorR/factorL	“quanto a escala muda ao atravessar o degrau?”

        factorL = xLSTOP * (1 - xLSTOP)**2 / (2 * massL)
        factorR = xRSTOP * (1 - xRSTOP)**2 / (2 * massR)
        ratio = factorR / factorL
        # factorL · Φ′_L = factorR · Φ′_R

        # Dividindo por factorL:

        # Φ′_L = (factorR/factorL) · Φ′_R = ratio · Φ′_R

        xleft  = chebyshevGrid(dn, 0, xLSTOP, wprec)
        # print(f"xleft = {xleft}")
        xright = chebyshevGrid(dn, xRSTOP, 1, wprec)
        # print(f"xright = {xright}")
        # discretização de malha de Chebyshev para os dois lados do ponto de descontinuidade, com dn pontos em cada lado.
        d1left,  d2left  = derivativeMatrix(1, xleft, wprec),  derivativeMatrix(2, xleft, wprec)
        d1right, d2right = derivativeMatrix(1, xright, wprec), derivativeMatrix(2, xright, wprec)

        coeffs = []                                            # ≈ Table[..., {degree, 0, 2}]
        for degree in range(3):
            localLeft  = localCoefficientMatrix(degree, xleft,  d1left,  d2left,  ellL, spinL, massL)
            # print(f"localLeft : {localLeft}")
            localRight = localCoefficientMatrix(degree, xright, d1right, d2right, ellR, spinR, massR)
            # print(f"localRight : {localRight}")
            # retorna 2 x 3 matrizes para cada degree mas no final fica 3
            coeffs.append(globalCoefficientMatrix(degree, dn, localLeft, localRight,
                                                  d1left, d1right, ratio))

        size = 2 * dn + 1
        ident, zero = mp.eye(size), mp.zeros(size, size)
        # ─────────────────────────────────────────────────────────────────────────────
        # LINEARIZAÇÃO: transformar o problema com ω² num problema linear em ω
        #                                                    exemplo escalar:
        #                                                    A0 = 2, A1 = −3, A2 = 1
        #
        # (A0 + ω A1 + ω² A2) Φ = 0                          (2 − 3ω + ω²) Φ = 0
        #   problema QUADRÁTICO em ω                         raízes esperadas: ω = 1, ω = 2
        #         │
        #         │  criar uma variável auxiliar:  Ψ = ω Φ    (o "pedaço" que esconde o ω²)
        #         ▼
        # A0 Φ + ω A1 Φ + ω² A2 Φ = 0
        #         │  trocar  ω Φ → Ψ   e   ω² Φ = ω (ω Φ) → ω Ψ
        #         ▼
        # A0 Φ + A1 Ψ + ω A2 Ψ = 0                           2Φ − 3Ψ + ω Ψ = 0
        #   agora só aparece ω (sem ω²)
        #         │  separar o que tem ω para a direita
        #         ▼
        # equação 1:   A0 Φ + A1 Ψ = −ω A2 Ψ                 2Φ − 3Ψ = −ω Ψ
        # equação 2:   Ψ = ω Φ    (a definição de Ψ)         Ψ = ω Φ
        #         │  empilhar as incógnitas:  v = [Φ ; Ψ]
        #         │  e escrever as duas equações juntas, com ω só do lado direito
        #         ▼
        #   ┌ A0   A1 ┐ ┌ Φ ┐       ┌ 0   −A2 ┐ ┌ Φ ┐        ┌ 2  −3 ┐       ┌ 0  −1 ┐
        #   │         │ │   │  = ω  │         │ │   │        │       │ v = ω │       │ v
        #   └ 0    I  ┘ └ Ψ ┘       └ I    0  ┘ └ Ψ ┘        └ 0   1 ┘       └ 1   0 ┘
        #        α        v              β        v
        #         │
        #         ▼
        # α v = ω β v                                        problema LINEAR (2×2)
        #   problema LINEAR em ω  (generalizado de autovalores)
        #   tamanho dobrou: α, β são (2·size)×(2·size)
        #         │  rotina de autovalores:  det(α − ω β) = 0
        #         ▼
        # det(α − ω β) = 0                                   det ┌ 2   −3+ω ┐ = 2 − 3ω + ω² = 0
        #                                                        └ −ω   1   ┘
        #         │
        #         ▼
        # autovalores ω                                      ω = 1,  ω = 2   ✓ (as mesmas raízes)
        #         │  fechar o ciclo: pegar a METADE DE CIMA de v (o Φ)
        #         │  e conferir no problema original
        #         ▼
        # (A0 + ω A1 + ω² A2) Φ = 0  ✓                       ω = 1:  2 − 3 + 1 = 0  ✓
        #   (o mesmo ponto de partida)                       ω = 2:  2 − 6 + 4 = 0  ✓
        #
        # ── NO CÓDIGO ────────────────────────────────────────────────────────────────
        #   size  = 2*dn + 1                                  # tamanho de A0, A1, A2
        #   ident = mp.eye(size);  zero = mp.zeros(size, size)
        #   alpha = _block2x2(coeffs[0], coeffs[1], zero, ident)   # [[A0, A1], [0, I]]
        #   beta  = _block2x2(zero, -coeffs[2], ident, zero)       # [[0, −A2], [I, 0]]
        #   values = generalizedEigenvalues(alpha, beta)            # α v = ω β v  →  ω
        #
        # ── POR QUE CADA BLOCO ───────────────────────────────────────────────────────
        #   linha de cima   [A0  A1 | 0  −A2]  →  equação 1 (a física: Regge-Wheeler)
        #   linha de baixo  [0   I  | I   0 ]  →  equação 2 (só diz que Ψ = ω Φ)
        #
        # ── TAMANHOS (dn = 20) ───────────────────────────────────────────────────────
        #   A0, A1, A2, I, 0 :  41 × 41
        #   α, β             :  82 × 82        (o preço de tirar o ω²: o dobro do tamanho)
        # ─────────────────────────────────────────────────────────────────────────────
        alpha = _block2x2(coeffs[0], coeffs[1], zero, ident)   # ≈ ArrayFlatten[{{A0, A1}, {0, I}}]
        beta  = _block2x2(zero, -coeffs[2], ident, zero)       # ≈ ArrayFlatten[{{0, -A2}, {I, 0}}]

        values = generalizedEigenvalues(alpha, beta)           # ≈ Eigenvalues[{alpha, beta}]

        #depois de tudo isso, o return é uma lista de numeros complexos que atendem com a tolerancia preestabelecidos
        return sortAndWrapModes(values)


# ═════════════════════════════════════════════════════════════════════════════
# FILTRO DE CONVERGÊNCIA:  Select  →  …FromMinimalDifference  →  …FromDifference
#
# DADOS DO EXEMPLO (versão pequena)            nn = 3
#
#   modesMin (AA, dn0 = 20)  — a lista PERCORRIDA
#     [ [0.7473433687 − 0.1779246314i],        ← modo físico
#       [3.2]                          ]        ← modo espúrio
#
#   modesMax (BB, dn1 = 21)  — a lista de REFERÊNCIA
#     [ [3.9 − 0.2i],
#       [0.7473433690 − 0.1779246312i],
#       [−0.7473433690 − 0.1779246312i],
#       [0.71 − 0.53i]                 ]
# ═════════════════════════════════════════════════════════════════════════════
#
# ── NÍVEL 1: Select (o filtro) ──────────────────────────────────────────────
#
# DD = [m for m in modesMin if StepRWPrecisionFromMinimalDifference(m, modesMax) >= nn]
#   percorre modesMin, um modo por vez, e pergunta para cada um:
#   "o vizinho mais próximo em modesMax concorda comigo em ≥ nn dígitos?"
#
#         │  1ª volta:  m = [0.7473433687 − 0.1779246314i]
#         ▼
# ── NÍVEL 2: …FromMinimalDifference (a busca) ───────────────────────────────
#
#   2a) lista vazia?   singleMode e refModes têm elementos  →  segue
#   2b) desembrulhar:  omega = m[0] = 0.7473433687 − 0.1779246314i
#   2c) desembrulhar a referência:  (z[0] for z in refModes)
#        → 3.9 − 0.2i,  0.7473433690 − 0.1779246312i,  −0.7473433690 − 0.1779246312i,  0.71 − 0.53i
#   2d) distância |z − omega| de cada candidato:
#        3.9 − 0.2i                      →  3.15273
#        0.7473433690 − 0.1779246312i    →  0.000000000361   ← a menor
#        −0.7473433690 − 0.1779246312i   →  1.49469
#        0.71 − 0.53i                    →  0.35405
#   2e) closest = min(...)  =  0.7473433690 − 0.1779246312i
#
#         │  chama a régua com (omega, closest)
#         ▼
# ── NÍVEL 3: …FromDifference (a régua) ──────────────────────────────────────
#
#   3a) d = |omega − closest| = |−3·10⁻¹⁰ − 2·10⁻¹⁰ i| = 3.606·10⁻¹⁰
#   3b) d == 0?   não  →  segue
#   3c) digits = floor(−log10 d) = floor(−log10(3.606·10⁻¹⁰)) = floor(9.443) = 9
#        → 9 casas DECIMAIS iguais
#   3d) average = |(omega + closest)/2| = |0.74734336885 − 0.1779246313i| = 0.76823
#   3e) scale = floor(log10 average) = floor(log10 0.76823) = floor(−0.1145) = −1
#        → correção: o 1º algarismo significativo (7) está na 1ª casa decimal
#   3f) return digits + scale = 9 + (−1) = 8
#        → 8 algarismos SIGNIFICATIVOS iguais:  0.74734336|87  vs  0.74734336|90
#
#         │  volta para o nível 1 com o número 8
#         ▼
# ── DE VOLTA AO NÍVEL 1 ─────────────────────────────────────────────────────
#
#   8 >= nn (3)?   SIM  →  [0.7473433687 − 0.1779246314i] ENTRA em DD
#
#         │  2ª volta:  m = [3.2]
#         ▼
# ── NÍVEL 2 ─────────────────────────────────────────────────────────────────
#
#   omega = 3.2
#   distâncias:
#        3.9 − 0.2i                      →  0.72801   ← a menor
#        0.7473433690 − 0.1779246312i    →  2.45910
#        −0.7473433690 − 0.1779246312i   →  3.95135
#        0.71 − 0.53i                    →  2.54578
#   closest = 3.9 − 0.2i
#         ▼
# ── NÍVEL 3 ─────────────────────────────────────────────────────────────────
#
#   d = |3.2 − (3.9 − 0.2i)| = |−0.7 + 0.2i| = 0.72801
#   digits = floor(−log10 0.72801) = floor(0.1379) = 0
#   average = |(3.2 + 3.9 − 0.2i)/2| = |3.55 − 0.1i| = 3.5514
#   scale = floor(log10 3.5514) = floor(0.5504) = 0
#   return 0 + 0 = 0               → nenhum algarismo em comum
#         ▼
# ── DE VOLTA AO NÍVEL 1 ─────────────────────────────────────────────────────
#
#   0 >= nn (3)?   NÃO  →  [3.2] é DESCARTADO
#
# ═════════════════════════════════════════════════════════════════════════════
# RESULTADO
#   DD = [ [0.7473433687 − 0.1779246314i] ]
#
# POR QUE FUNCIONA
#   modo físico : propriedade do buraco negro → quase não muda entre dn = 20 e 21
#                 → vizinho a 10⁻¹⁰ → muitos dígitos em comum → PASSA
#   modo espúrio: artefato da grade → "pula" quando a grade muda
#                 → vizinho mais próximo longe → ~0 dígitos → REPROVADO
#
# CASOS ESPECIAIS
#   lista vazia (nível 2)  →  devolve −∞  →  nunca ≥ nn  →  reprovado
#   d == 0 (nível 3)       →  devolve a precisão inteira (mp.dps): idênticos em tudo
#   average == 0 (nível 3) →  scale = 0 (evita log10(0) = −∞)
#
# NO SEU TESTE REAL (dn = 20/21, nn = 3)
#   modesMin ≈ 80 modos  →  80 voltas do nível 1  →  DD com 8 modos
# ═════════════════════════════════════════════════════════════════════════════


def StepRWPrecisionFromDifference(omega1, omega2, digits_if_equal=None):
    """Número de algarismos significativos em comum entre omega1 e omega2."""
    if digits_if_equal is None:
        digits_if_equal = mp.dps                     # papel do Precision[...]

    d = abs(omega1 - omega2)                         # Abs[omega1 - omega2]
    if d == 0:                                       # If[TrueQ[d == 0], Return[p]]
        return digits_if_equal

    digits = math.floor(-mp.log10(d))                # Floor[-Log[10, d]]
    # "Qual é a ordem de grandeza da diferença entre as frequências?"
    average = abs((omega1 + omega2) / 2)             # Abs[(omega1 + omega2)/2]
    # O average é utilizado para determinar a ordem de grandeza das duas frequências que estão sendo comparadas. Em outras palavras, ele fornece uma referência para saber onde estão os algarismos significativos dos números.
    if average == 0:                                 # /. -Infinity -> 0
        scale = 0
    else:
        scale = math.floor(mp.log10(average))        # Floor[Log[10, average]]

    return digits + scale


def StepRWPrecisionFromMinimalDifference(singleMode, refModes):
    if not singleMode or not refModes:                   # If[... === {} || ... === {}, ...]
        return -math.inf                                 #   Return[-Infinity]
    omega = singleMode[0]                                # singleMode[[1]]
    closest = min((m[0] for m in refModes),              # refModes[[All, 1]]
                  key=lambda z: abs(z - omega))          # MinimalBy[..., Abs[# - omega] &] + First encontra o valor mais proximo de omega na lista refModes
    return StepRWPrecisionFromDifference(omega, closest)


def stepRWCommonModesCore(dn0, dn1, prec, rtSTOP, LL, dL, sL, ds, ML, dM, nn,
                          returnDetails=False):
    # Bloco 1: validação
    def _int_ge(v, k):
        return isinstance(v, int) and not isinstance(v, bool) and v >= k

    if (not (_int_ge(dn0, 2) and _int_ge(dn1, 2) and _int_ge(prec, 2) and _int_ge(nn, 0))
            or not validParametersQ(dn0, prec, rtSTOP, LL, dL, sL, ds, ML, dM)):
        raise ValueError(
            'Specify all of "dn1", "dn2", "prec", "rtSTOP", "LL", "dL", "sL", "ds", '
            '"ML", "dM", "nn". Grid counts must be integers >= 2, prec an integer >= 2, '
            'nn a nonnegative integer, and the masses must be positive.')

    # Bloco 2: os dois cálculos (se der erro, o próprio StepRWCompute lança exceção)
    AA = StepRWCompute(dn0, prec, rtSTOP, LL, dL, sL, ds, ML, dM)
    BB = StepRWCompute(dn1, prec, rtSTOP, LL, dL, sL, ds, ML, dM)

    # Bloco 3: espectro vazio
    if not AA or not BB:
        print("At least one run produced no numerical eigenvalues; "
              "there are no modes to compare.")
        return {"AA": AA, "BB": BB, "DD": []} if returnDetails else []

    # Bloco 4: lista maior e menor
    modesMax, modesMin = (AA, BB) if len(AA) >= len(BB) else (BB, AA)

    # Bloco 5: filtro
    DD = [m for m in modesMin
          if StepRWPrecisionFromMinimalDifference(m, modesMax) >= nn]

    # no final disso, DD contém apenas os modos que têm pelo menos nn dígitos significativos em comum com algum modo da lista maior (modesMax)

    # Bloco 6: retorno
    return {"AA": AA, "BB": BB, "DD": DD} if returnDetails else DD

def StepRWCommonModes(dn1, dn2, prec, rtSTOP, LL, dL, sL, ds, ML, dM, nn, *,
                      ReturnDetails=False):

                    #   se está dividido em trecho, quer dizer que, se eu passar apenas valores (50, 51, etc etc) ele cai direto no trecho 2, agora se eu passar valores com nome, ele cai direto para trecho 1, e tanto 1 quanto 2 vai executar apenas uma vez, nao acontece que executa 1 primeiro e depois executa 2 para uma unica simulação
    return stepRWCommonModesCore(dn1, dn2, prec, rtSTOP, LL, dL, sL, ds, ML, dM, nn,
                                 returnDetails=bool(ReturnDetails))

if __name__ == "__main__":
    import time
    t = time.time()
    res = StepRWCommonModes(dn1=20, dn2=21, prec=20, rtSTOP=5, LL=2, dL=0, sL=-2, ds=0,
                            ML=Fraction(1,2), dM=Fraction(1,20), nn=3, ReturnDetails=True)
    print(f"len(AA)={len(res['AA'])}  len(BB)={len(res['BB'])}  "
          f"len(DD)={len(res['DD'])}  ({time.time() - t:.1f} s)")
    for (w,) in res["DD"]:
        print(mp.nstr(w, 20))
    