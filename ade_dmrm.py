#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 14:00:00 2026

@author: arthur, GENERATED WITH CLAUDE OPUS 5.5

ADE-DMRM : Adaptive Differential Evolution with Diversity Maintenance and
Restart Mechanism, as an ``Algorithm`` Pymoo class (>= 0.6).

Reference: Lin X., Meng Z., "An adaptative differential evolution with enhanced
diversity and restart mechanism", Expert Systems With Applications 249 (2024) 123634.
Original code: https://github.com/yiran-luu/ADE-DMRM (fichier T_C9.m).

Usage: termination MUST be through `n_eval`.

    from pymoo.optimize import minimize
    from pymoo.problems import get_problem
    from ade_dmrm import ADEDMRM

    problem = get_problem("rastrigin", n_var=10)
    res = minimize(problem, ADEDMRM(), ("n_eval", 10000 * 10), seed=1, verbose=True)
    print(res.X, res.F)

"""
import warnings

import numpy as np

from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.termination.default import DefaultSingleObjectiveTermination
from pymoo.util.display.single import SingleObjectiveOutput


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def _round_half_up(x):
    """round() from Matlab for x >= 0."""
    return int(np.floor(x + 0.5))


def _find_max_evals(termination):
    """Recursively looks for a max number of fitness evaluations reached."""
    if termination is None:
        return None
    n = getattr(termination, "n_max_evals", None)
    if n is not None and np.isfinite(n):
        return int(n)
    subs = list(getattr(termination, "criteria", None) or [])
    inner = getattr(termination, "termination", None)
    if inner is not None:
        subs.append(inner)
    for sub in subs:
        n = _find_max_evals(sub)
        if n is not None:
            return n
    return None


def _values(pop):
    """Returns (F, CV) as 1D vectors (mono-objective)."""
    n = len(pop)
    F = np.asarray(pop.get("F"), dtype=float).reshape(n, -1)[:, 0]
    try:
        CV = np.asarray(pop.get("CV"), dtype=float).reshape(n, -1)[:, 0]
    except (TypeError, ValueError):
        CV = np.zeros(n)
    return F, CV


# --------------------------------------------------------------------------- #
# Algorithm
# --------------------------------------------------------------------------- #
class ADEDMRM(Algorithm):
    """ADE-DMRM for single-objective continuous optimization (with bound constraints).

    Parameters (default values = those used in the Matlab code / Table 1 of the paper)
    ----------
    pop_size : int, optional
        Initial population size. Default: round(25 * ln(D) * sqrt(D)).
    ps_min : int
        Minimum population size (LPSR). Default: 5.
    sampling : None, ndarray, Population or Pymoo Sampling
        Initial population. None: uniform sampling within [xl, xu]. ndarray (n, D) or
        Population: these positions are used (re-evaluated and counted towards the evaluation
        budget); their number replaces pop_size and becomes the initial LPSR population size.
        Pymoo Sampling (e.g., LHS()): called with pop_size individuals.
    memory_size : int
        Memory size H for F and Cr. Default: 6.
    arc_rate : float
        Maximum archive size = round(arc_rate * ps). Default: 1.6.
    p_init, p_final : float
        "pbest" rate: p = p_init + (p_final - p_init) * nfe / Max_nfe. Default: 0.15 -> 0.45.
    mu_F_init, mu_Cr_init : float
        Initial memory values. Defaults: 0.5 and 0.9.
    sigma_Cr : float
        Standard deviation of the Cr normal distribution. Default: 0.1.
    f_switch : float
        Fraction of Max_nfe at which F switches from the "wavelet" distribution to the
        Cauchy distribution. Default: 0.22.
    rdi_threshold : float
        Relative Diversity Index (RDI) threshold below which a restart is allowed.
        [code vs. paper] The Matlab code uses 0.02, whereas the paper recommends 0.1.
    stagnation_limit : int, optional
        Number of consecutive generations without success before a restart. Default: 50 + D.
    restart_dim_ratio : float
        Fraction of the most dispersed dimensions to be reinitialized. Default: 0.3.
    restart_scale : float
        Coefficient 0.1 from Algorithm 2 (restart). Default: 0.1.
    max_nfe : int, optional
        Evaluation budget. If None, it is retrieved from the Pymoo termination criterion
        ("n_eval", N); otherwise, 10000 * D is used (with a warning).
    boundary : {"midpoint", "matlab"}
        Boundary repair strategy. "midpoint": (bound + parent) / 2 (standard JADE approach,
        safe for arbitrary bounds). "matlab": exact formula from the original code,
        (bound + parent) * rand / 2, which is only correct if 0 lies within [xl, xu]
        (the value is clipped to [xl, xu] in any case as a safety measure).
    fix_zero_success_decay : bool
        [code vs. paper] In the Matlab code, if a generation has no successful trials,
        decay_rate = tand(0) / 0 = NaN: all archive entries become NaN and never expire
        (they can only be removed through random truncation).
        False (default) reproduces this behavior; True uses the mathematical limit
        of tand(x) / x as x -> 0 (= pi / 180).
    """

    # Matlab code constants
    _CR_UPDATE_PROB = 0.9      # t1: probability to resample Cr ~ N(MUCr, sigma)
    _CR_LOW_PHASE = 0.4        # before 0.4*Max_nfe : Cr >= 0.6
    _CR_LOW_VALUE = 0.6
    _F_MAX_PHASE1 = 0.6        # F truncated to 0.6 in phase 1
    _T0 = 1.0                  # threshold of decay of the archive

    def __init__(self,
                 pop_size=None,
                 sampling=None,
                 ps_min=5,
                 memory_size=6,
                 arc_rate=1.6,
                 p_init=0.15,
                 p_final=0.45,
                 mu_F_init=0.5,
                 mu_Cr_init=0.9,
                 sigma_Cr=0.1,
                 f_switch=0.22,
                 rdi_threshold=0.02,
                 stagnation_limit=None,
                 restart_dim_ratio=0.3,
                 restart_scale=0.1,
                 max_nfe=None,
                 boundary="midpoint",
                 fix_zero_success_decay=False,
                 output=SingleObjectiveOutput(),
                 **kwargs):
        super().__init__(output=output, **kwargs)
        if boundary not in ("midpoint", "matlab"):
            raise ValueError("boundary must be 'midpoint' or 'matlab'")

        self.pop_size = pop_size
        self.sampling = sampling
        self.ps_min = ps_min
        self.memory_size = memory_size
        self.arc_rate = arc_rate
        self.p_init = p_init
        self.p_final = p_final
        self.mu_F_init = mu_F_init
        self.mu_Cr_init = mu_Cr_init
        self.sigma_Cr = sigma_Cr
        self.f_switch = f_switch
        self.rdi_threshold = rdi_threshold
        self.stagnation_limit = stagnation_limit
        self.restart_dim_ratio = restart_dim_ratio
        self.restart_scale = restart_scale
        self.max_nfe = max_nfe
        self.boundary = boundary
        self.fix_zero_success_decay = fix_zero_success_decay

        self.termination = DefaultSingleObjectiveTermination()
        self.n_restarts = 0

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #
    def _setup(self, problem, **kwargs):
        if problem.n_obj != 1:
            raise ValueError("ADE-DMRM is mono-objective (n_obj must be 1).")
        if problem.xl is None or problem.xu is None:
            raise ValueError("ADE-DMRM needs boundaries (xl, xu) on the variables.")

        self._D = int(problem.n_var)
        self._xl = np.asarray(problem.xl, dtype=float)
        self._xu = np.asarray(problem.xu, dtype=float)

        ps_ini = self.pop_size
        if ps_ini is None:
            ps_ini = _round_half_up(25 * np.log(self._D) * np.sqrt(self._D))
        self._ps_min = min(self.ps_min, int(ps_ini))
        self._ps_ini = max(int(ps_ini), self._ps_min)
        self._ps = self._ps_ini
        self._n_stag = self.stagnation_limit if self.stagnation_limit is not None else 50 + self._D
        self.n_restarts = 0

    def _resolve_max_nfe(self):
        n = self.max_nfe if self.max_nfe is not None else _find_max_evals(self.termination)
        if n is None:
            n = 10000 * self._D
            warnings.warn(
                "ADE-DMRM : cannot find fitness evaluation budget (use termination=('n_eval', N) "
                f"or max_nfe=N). Using default value: 10000*D = {n}.")
        self._max_nfe = int(n)

    def _initial_X(self):
        """Initial individuals: uniform sampling, or user-defined `sampling`."""
        s = self.sampling
        if s is None:
            return self._xl + (self._xu - self._xl) * np.random.random((self._ps, self._D))
        if isinstance(s, Population):
            X = s.get("X")
        elif isinstance(s, np.ndarray):
            X = s
        elif callable(s):                       # Sampling operator from Pymoo (LHS(), FloatRandomSampling()...)
            out = s(self.problem, self._ps)
            X = out.get("X") if isinstance(out, Population) else out
        else:
            raise TypeError("sampling must be None, ndarray, Population or a Pymoo Sampling.")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self._D:
            raise ValueError(f"sampling : {X.shape[1]} variables given, {self._D} expected.")
        return np.clip(X, self._xl, self._xu)

    def _initialize_infill(self):
        self._resolve_max_nfe()
        X = self._initial_X()
        # Size of the starting population is the one given
        self._ps = self._ps_ini = len(X)
        self._ps_min = min(self.ps_min, self._ps_ini)
        return Population.new(X=X)

    def _initialize_advance(self, infills=None, **kwargs):
        self.pop = infills
        ps, D = len(self.pop), self._D

        self._Cr = np.full(ps, self.mu_Cr_init)             # Cr = zeros(ps,1)+0.9
        self._counter = np.zeros(ps, dtype=int)              # stagnation counters
        self._A = np.empty((0, D))                           # archive
        self._decay = np.empty(0)                            # decay labels
        self._mem_F = np.full(self.memory_size, self.mu_F_init)
        self._mem_Cr = np.full(self.memory_size, self.mu_Cr_init)
        self._mem_order = 0
        self._p_rate = self.p_init
        self._DI_ini = self._diversity(self.pop.get("X"))
        self._ctx = None

    # ------------------------------------------------------------------ #
    # Generating test individuals (mutation + crossover)
    # ------------------------------------------------------------------ #
    def _infill(self):
        self._trim_population()
        D, ps = self._D, len(self.pop)
        X = self.pop.get("X")
        F, CV = _values(self.pop)
        nfe = self.evaluator.n_eval
        M = self._max_nfe
        idx = np.arange(ps)

        # --- pbest: one individual among the pNP best ---------------------
        order = np.lexsort((F, CV))
        pNP = max(_round_half_up(self._p_rate * ps), 2)
        k = np.maximum(np.ceil(pNP * np.random.random(ps)).astype(int), 1)
        pbest = X[order[np.minimum(k, ps) - 1]]

        # --- r1 (population) and r2 (population U archive), all distinct from i / r1
        r1 = np.random.permutation(ps)
        bad = r1 == idx
        while bad.any():
            r1[bad] = np.random.randint(0, ps, bad.sum())
            bad = r1 == idx
        X_ext = np.vstack([X, self._A])
        r2 = np.random.randint(0, len(X_ext), ps)
        bad = (r2 == r1) | (r2 == idx)
        while bad.any():
            r2[bad] = np.random.randint(0, len(X_ext), bad.sum())
            bad = (r2 == r1) | (r2 == idx)

        # --- Cr et F (sampled from memory) --------------------
        mem_idx = np.random.randint(0, self.memory_size, ps)
        muF = self._mem_F[mem_idx]
        muCr = self._mem_Cr[mem_idx]

        Cr = self._Cr.copy()
        upd = np.random.random(ps) < self._CR_UPDATE_PROB
        Cr[upd] = np.random.normal(muCr[upd], self.sigma_Cr)
        Cr[muCr == -1] = 0.0
        if nfe < self._CR_LOW_PHASE * M:
            # [code vs article] code imposes Cr >= 0.6 (no interval [0, 0.6])
            Cr = np.maximum(Cr, self._CR_LOW_VALUE)
        else:
            Cr = np.clip(Cr, 0.0, 1.0)
        self._Cr = Cr

        if nfe < self.f_switch * M:
            # phase 1: wavelet function (Eq. 13) + sine noise
            sf = (2.0 / np.sqrt(2.0)) * np.pi ** (-1.0 / 3.0) * (1.0 - muF ** 2) * np.exp(-muF ** 2 / 2.0) \
                 + 0.15 * np.sin(np.pi * (np.random.random(ps) - 0.8))
            sf = np.minimum(sf, self._F_MAX_PHASE1)
        else:
            # phase 2: Cauchy (Eq. 14), resampling while F <= 0
            sf = muF + 0.1 * np.tan(np.pi * (np.random.random(ps) - 0.5))
            bad = sf <= 0
            while bad.any():
                sf[bad] = muF[bad] + 0.1 * np.tan(np.pi * (np.random.random(bad.sum()) - 0.5))
                bad = sf <= 0
        sf = np.minimum(sf, 1.0)

        # --- Binomial crossover + mutation (Eq. 6) --------------------------
        mask = np.random.random((ps, D)) <= Cr[:, None]
        mask[idx, np.random.randint(0, D, ps)] = True        # j_rand
        offset = sf[:, None] * (pbest - X) + sf[:, None] * (X[r1] - X_ext[r2])
        U = np.where(mask, X + offset, X)
        U = self._repair_bounds(U, X)

        # Context saved for _advance (parameter update)
        self._ctx = dict(sf=sf, Cr=Cr, dis=offset * mask)
        return Population.new(X=U)

    def _repair_bounds(self, U, X_parent):
        lo, hi = self._xl, self._xu
        low, high = U < lo, U > hi
        if self.boundary == "matlab":
            # exact formula in Matlab code : (bound + parent) * rand / 2
            U = np.where(low, (lo + X_parent) * np.random.random(U.shape) / 2.0, U)
            U = np.where(high, (hi + X_parent) * np.random.random(U.shape) / 2.0, U)
            return np.clip(U, lo, hi)
        U = np.where(low, (lo + X_parent) / 2.0, U)
        U = np.where(high, (hi + X_parent) / 2.0, U)
        return U

    # ------------------------------------------------------------------ #
    # Selection, archive, memory, restart, LPSR
    # ------------------------------------------------------------------ #
    def _advance(self, infills=None, **kwargs):
        ctx = self._ctx
        ps = len(self.pop)

        # --- Selection (Eq. 5): trial remplaces parent if it's equal or better
        Fo, CVo = _values(self.pop)
        Ft, CVt = _values(infills)
        better = (CVt < CVo) | ((CVt == CVo) & (Ft <= Fo))        # I == 1
        X_parents = self.pop.get("X")                             # parents before replacement
        self.pop[better] = infills[better]

        # --- Archive: replaced parents ("inferior" individuals, as in the article) ---
        # [code vs article] the Matlab code archives the successful trials instead.
        self._update_archive(X_parents[better])

        # --- Update memories of F / Cr ponderated by Dsi (Eq. 16-18) ----
        self._update_memories(ctx["sf"][better], ctx["Cr"][better], ctx["dis"][better])

        # --- Restart (Algorithm 2) -------------------------------------------
        self._counter = np.where(better, 0, self._counter + 1)
        self._restart_stagnant()

        # --- LPSR + pbest size --------------------------------------------------
        nfe = self.evaluator.n_eval
        plan = self._plan_pop_size(nfe)
        if self._ps > plan:
            self._ps = max(plan, self._ps_min)
        self._p_rate = self.p_init + (self.p_final - self.p_init) * nfe / self._max_nfe

    def _update_archive(self, X_succ):
        n_add = len(X_succ)
        cap = _round_half_up(self.arc_rate * self._ps)
        self._A = np.vstack([self._A, X_succ])
        self._decay = np.concatenate([self._decay, np.zeros(n_add)])
        n_A = len(self._A)

        # R_p = N_succ / N_A ; R_decay = tan(R_p)/R_p  (Eq. 7-8)
        # [code vs article] Matlab code uses tand() (degrees) and not tan() (radians)
        if n_add > 0:
            rp = n_add / n_A
            rate = np.tan(np.deg2rad(rp)) / rp
        elif self.fix_zero_success_decay:
            rate = np.pi / 180.0                              # limit of tand(x)/x in 0
        else:
            rate = np.nan                                     # 0/0 as in Matlab
        self._decay = self._decay + rate

        expired = self._decay > self._T0                      # NaN -> False (as in Matlab)
        if n_A > cap or expired.any():
            keep = ~expired
            A, decay = self._A[keep], self._decay[keep]
            if len(A) > cap:                                  # random deletion of the surplus 
                sel = np.sort(np.random.permutation(len(A))[:cap])
                A, decay = A[sel], decay[sel]
            self._A, self._decay = A, decay

    def _update_memories(self, Fs, Crs, dis):
        n_succ = len(Fs)
        if n_succ == 0:
            return
        D = dis.shape[1]
        # weight = standard deviation of the changes per dimension (Dsi), normalized 
        w = dis.std(axis=1, ddof=1) if D > 1 else np.zeros(n_succ)
        s = w.sum()
        if not (np.isfinite(s) and s > 0):                    # degeneration case: uniform weights
            w = np.full(n_succ, 1.0 / n_succ)
        else:
            w = w / s

        o = self._mem_order
        den = w @ Fs
        if den != 0:
            self._mem_F[o] = (w @ Fs ** 2) / den
        if Crs.max() == 0 or self._mem_Cr[o] == -1:
            self._mem_Cr[o] = -1
        else:
            # [absent from Matlab code] zero denominator (zero weights on only
            # successes with Cr > 0): Matlab would produce NaN; keep the old value.
            den = Crs @ w
            if den != 0:
                self._mem_Cr[o] = ((Crs ** 2) @ w) / den
        self._mem_order = (o + 1) % self.memory_size

    @staticmethod
    def _diversity(X):
        """DI = sqrt( sum of euclidean distances from the norm ) (Eq. 9-11)."""
        return np.sqrt(np.linalg.norm(X - X.mean(axis=0), axis=1).sum())

    def _restart_stagnant(self):
        ps, D = len(self.pop), self._D
        X = self.pop.get("X")
        F, CV = _values(self.pop)
        best = int(np.lexsort((F, CV))[0])

        mean = X.mean(axis=0)
        di_ini = self._DI_ini
        rdi = self._diversity(X) / di_ini if di_ini > 0 else np.inf
        if rdi >= self.rdi_threshold:
            return

        cand = np.where((self._counter >= self._n_stag) & (np.arange(ps) != best))[0]
        if len(cand) == 0:
            return

        # most spread dimensions (top 30% of the std per dimension)
        n_dim = int(np.ceil(self.restart_dim_ratio * D))
        v_label = np.argsort(-X.std(axis=0, ddof=1), kind="stable")[:n_dim]

        gb = X[best]
        Xr = X[cand].copy()
        Xr[:, v_label] = gb[v_label] + self.restart_scale * np.random.random((len(cand), n_dim)) \
                         * (gb[v_label] - mean[v_label])
        Xr = np.clip(Xr, self._xl, self._xu)                  # security (not in Matlab code)

        restarted = Population.new(X=Xr)
        self.evaluator.eval(self.problem, restarted, algorithm=self)   # computed in fitcount
        self.pop[cand] = restarted                            # unconditional replacement
        self._counter[cand] = 0
        self.n_restarts += len(cand)

    def _plan_pop_size(self, nfe):
        """Planned population size (quadratic then linear LPSR)."""
        ps_ini, ps_min, M = self._ps_ini, self._ps_min, self._max_nfe
        p1, p2 = 2.0 / 3.0 * M, ps_ini / 3.0
        if nfe < np.ceil(p1):
            plan = np.ceil((p2 - ps_ini) / (p1 - ps_ini) ** 2 * (nfe - ps_ini) ** 2 + ps_ini)
        else:
            plan = np.floor((p2 - ps_ini) / (p1 - ps_ini) * (nfe - M) + ps_min)
        return int(plan)

    def _trim_population(self):
        """Removes the worst individuals when the planned size has decreased."""
        ps = self._ps
        if len(self.pop) <= ps:
            return
        F, CV = _values(self.pop)
        keep = np.sort(np.lexsort((F, CV))[:ps])              # keeps original order
        self.pop = self.pop[keep]
        self._Cr = self._Cr[keep]
        self._counter = self._counter[keep]
        cap = _round_half_up(self.arc_rate * ps)
        if len(self._A) > cap:                                # archive: keep the `cap` first
            self._A = self._A[:cap]
            self._decay = self._decay[:cap]


if __name__ == "__main__":
    from pymoo.optimize import minimize
    from pymoo.problems import get_problem

    D = 10
    problem = get_problem("rastrigin", n_var=D)
    res = minimize(problem, ADEDMRM(), ("n_eval", 10000 * D), seed=1, verbose=False)
    print("F =", res.F, "\nX =", res.X)
