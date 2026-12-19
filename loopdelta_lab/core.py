"""Toy simulation of LoopDelta (arXiv:2612.21564): internal bit allocation
for cross-loop residual KV codecs.

Model
-----
A looped transformer caches a separate KV tensor X_l (tokens x d) for each
of L loops.  The codec stores one shared per-token anchor A (by default the
mean of the loops) quantized with b0 bits, plus one residual per loop
R_l = X_l - Q(A) quantized with b_l bits.  Because the residual is defined
against the *quantized* anchor (closed loop), lowering the anchor precision
changes every loop's residual: the allocation (b0, b_1..b_L) under a fixed
total budget B = b0 + sum(b_l) is coupled.

The downstream output is logits Z = sum_l X_l H_l / sqrt(sum s_l), where the
head H_l has gain sqrt(s_l); s_l is loop l's output sensitivity.  Quality is
KL(softmax(Z) || softmax(Z_hat)) on held-out tokens.

Allocators compared:
  equal            -- bits spread as evenly as possible over anchor+loops
  unweighted       -- exhaustive argmin of total (relative) reconstruction error
  loopdelta        -- exhaustive argmin of sum_l s_hat_l * rel_err_l, with
                      s_hat estimated by perturbing each loop's cache on
                      calibration tokens (the paper's proxy)
  greedy           -- marginal-gain greedy on the same proxy
  oracle_cal       -- exhaustive argmin of true KL on calibration tokens
  oracle_eval      -- exhaustive argmin of true KL on eval tokens (bound)
  independent      -- no anchor; each X_l quantized directly, same budget

Quantizer scales (per-channel asymmetric min/max) are fit on calibration
tensors and applied to eval with clipping, so calibration/eval shift bites.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# basics
# --------------------------------------------------------------------------

def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def kl_rows(p: np.ndarray, z_hat: np.ndarray) -> np.ndarray:
    """Per-token KL(p || softmax(z_hat))."""
    log_q = z_hat - z_hat.max(axis=1, keepdims=True)
    log_q = log_q - np.log(np.exp(log_q).sum(axis=1, keepdims=True))
    return np.sum(p * (np.log(np.maximum(p, 1e-300)) - log_q), axis=1)


def quantize(x: np.ndarray, bits: int, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Asymmetric uniform quantization with per-channel (broadcast) lo/hi.

    bits == 0 stores nothing and reconstructs zeros.
    """
    if bits <= 0:
        return np.zeros_like(x)
    levels = float(2 ** bits)
    step = np.maximum(hi - lo, 1e-12) / levels
    q = np.floor((np.clip(x, lo, hi - 1e-12) - lo) / step)
    return lo + (q + 0.5) * step


def fit_scales(x: np.ndarray, granularity: str = "channel") -> tuple[np.ndarray, np.ndarray]:
    """Per-channel min/max, or coarser groupings broadcast back to (d,)."""
    d = x.shape[1]
    if granularity == "tensor":
        return (np.full(d, x.min()), np.full(d, x.max()))
    if granularity.startswith("group"):
        g = int(granularity[5:])
        lo = np.empty(d)
        hi = np.empty(d)
        for start in range(0, d, g):
            sl = slice(start, min(start + g, d))
            lo[sl] = x[:, sl].min()
            hi[sl] = x[:, sl].max()
        return lo, hi
    return x.min(axis=0), x.max(axis=0)


def allocations(budget: int, slots: int, bmax: int = 6):
    """All integer tuples of length `slots` summing to budget, each <= bmax."""
    if slots == 1:
        if budget <= bmax:
            yield (budget,)
        return
    for b in range(max(0, budget - bmax * (slots - 1)), min(bmax, budget) + 1):
        for rest in allocations(budget - b, slots - 1, bmax):
            yield (b,) + rest


def equal_allocation(budget: int, slots: int) -> tuple[int, ...]:
    base, rem = divmod(budget, slots)
    return tuple(base + (1 if i < rem else 0) for i in range(slots))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    def rank(v):
        order = np.argsort(v)
        r = np.empty(len(v), dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        return r
    ra, rb = rank(a), rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


# --------------------------------------------------------------------------
# problem generation
# --------------------------------------------------------------------------

@dataclass
class Problem:
    X_cal: list[np.ndarray]          # per-loop KV, calibration tokens
    X_eval: list[np.ndarray]         # per-loop KV, held-out tokens
    heads: list[np.ndarray]          # per-loop head (d, V), gain sqrt(s_l)
    sens: np.ndarray                 # true sensitivities s_l
    anchor_kind: str = "mean"        # mean | first | weighted
    granularity: str = "channel"
    closed_loop: bool = True         # residual vs quantized anchor
    token_sens: np.ndarray | None = None   # (N_eval, L) per-token sens mult
    _tables: dict = field(default_factory=dict, repr=False)

    @property
    def L(self) -> int:
        return len(self.X_cal)

    def anchor(self, X: list[np.ndarray]) -> np.ndarray:
        if self.anchor_kind == "first":
            return X[0].copy()
        if self.anchor_kind == "weighted":
            w = self.sens / self.sens.sum()
            return sum(wi * Xi for wi, Xi in zip(w, X))
        return np.mean(X, axis=0)

    def logits(self, X: list[np.ndarray]) -> np.ndarray:
        scale = np.sqrt(self.sens.sum())
        return sum(Xi @ Hi for Xi, Hi in zip(X, self.heads)) / scale


def make_problem(seed: int = 0, L: int = 4, n_cal: int = 256, n_eval: int = 256,
                 d: int = 32, vocab: int = 32,
                 sens=(4.0, 2.0, 1.0, 0.5),
                 resid_scales=(0.55, 0.45, 0.38, 0.32),
                 anchor_scale: float = 1.0, channel_spread: float = 0.7,
                 phi: float = 0.5, anchor_kind: str = "mean",
                 granularity: str = "channel", closed_loop: bool = True,
                 eval_resid_mult=None, eval_sens_mult=None,
                 eval_channel_shift: float = 0.0, head_aniso: float = 0.0,
                 token_sens_groups: bool = False) -> Problem:
    """Synthetic looped KV cache.

    X_l = A + R_l.  A has lognormal per-channel scales (outlier channels);
    residuals R_l have per-loop scales and AR(1) correlation phi across
    loops.  Eval tokens may be shifted (residual scale / sensitivity /
    channel scale) relative to calibration.
    """
    rng = np.random.default_rng(seed)
    sens = np.asarray(sens, dtype=float)
    resid_scales = np.asarray(resid_scales, dtype=float)
    assert len(sens) == L and len(resid_scales) == L
    chan = np.exp(channel_spread * rng.standard_normal(d))
    chan /= np.sqrt((chan ** 2).mean())

    def gen(n, resid_mult, channel_shift):
        chan_n = chan * np.exp(channel_shift * rng.standard_normal(d))
        A = anchor_scale * rng.standard_normal((n, d)) * chan_n
        R = []
        prev = np.zeros((n, d))
        for l in range(L):
            eps = rng.standard_normal((n, d)) * chan_n
            cur = phi * prev + np.sqrt(max(1.0 - phi ** 2, 0.0)) * eps
            prev = cur
            R.append(resid_scales[l] * resid_mult[l] * cur)
        return [A + R[l] for l in range(L)]

    ones = np.ones(L)
    X_cal = gen(n_cal, ones, 0.0)
    X_eval = gen(n_eval, np.asarray(eval_resid_mult, dtype=float)
                 if eval_resid_mult is not None else ones,
                 eval_channel_shift)
    heads = []
    for l in range(L):
        h = rng.standard_normal((d, vocab)) / np.sqrt(d)
        if head_aniso > 0:
            # per-loop channel anisotropy: sensitivity concentrates on a
            # loop-specific subset of channels, so an isotropic probe and
            # channel-structured quantization error disagree.
            row = np.exp(head_aniso * rng.standard_normal(d))
            row /= np.sqrt((row ** 2).mean())
            h = h * row[:, None]
        heads.append(np.sqrt(sens[l]) * h)
    if eval_sens_mult is not None:
        heads = [h * np.sqrt(m) for h, m in zip(heads, eval_sens_mult)]
    token_sens = None
    if token_sens_groups:
        # half the eval tokens are early-loop sensitive, half late-loop;
        # implemented by scaling each token's per-loop logit contribution
        # is not possible through shared heads, so instead record groups
        # and let the caller build two sub-problems.  Kept for metadata.
        token_sens = np.ones((n_eval, L))
        token_sens[: n_eval // 2] *= np.linspace(3.0, 1 / 3, L)
        token_sens[n_eval // 2:] *= np.linspace(1 / 3, 3.0, L)
    return Problem(X_cal=X_cal, X_eval=X_eval, heads=heads, sens=sens,
                   anchor_kind=anchor_kind, granularity=granularity,
                   closed_loop=closed_loop, token_sens=token_sens)


# --------------------------------------------------------------------------
# precomputed error tables
# --------------------------------------------------------------------------

class Tables:
    """For one token set: rel/abs recon error and logit error per
    (loop, anchor bits, residual bits), plus true logits/probs."""

    def __init__(self, prob: Problem, which: str, bmax: int = 6):
        X = prob.X_cal if which == "cal" else prob.X_eval
        X_cal = prob.X_cal
        self.L = prob.L
        self.bmax = bmax
        self.z = prob.logits(X)
        self.p = softmax(self.z)
        A, A_cal = prob.anchor(X), prob.anchor(X_cal)
        a_lo, a_hi = fit_scales(A_cal, prob.granularity)
        scale = np.sqrt(prob.sens.sum())
        # rel[l][b0][bl], abserr[l][b0][bl], g[l][b0][bl] = logit error
        self.rel = np.zeros((self.L, bmax + 1, bmax + 1))
        self.abserr = np.zeros_like(self.rel)
        self.g = [[None] * (bmax + 1) for _ in range(self.L)]
        for b0 in range(bmax + 1):
            Aq = quantize(A, b0, a_lo, a_hi)
            Aq_cal = quantize(A_cal, b0, a_lo, a_hi)
            for l in range(self.L):
                if prob.closed_loop:
                    R, R_cal = X[l] - Aq, X_cal[l] - Aq_cal
                    base = Aq
                else:  # open loop: residual vs true anchor, anchor err adds
                    R, R_cal = X[l] - A, X_cal[l] - A_cal
                    base = Aq
                lo, hi = fit_scales(R_cal, prob.granularity)
                denom = float((X[l] ** 2).sum())
                self.g[l] = self.g[l] if self.g[l][0] is not None else \
                    [[None] * (bmax + 1) for _ in range(bmax + 1)]
                for bl in range(bmax + 1):
                    err = (base + quantize(R, bl, lo, hi)) - X[l]
                    self.abserr[l, b0, bl] = float((err ** 2).mean())
                    self.rel[l, b0, bl] = float((err ** 2).sum()) / denom
                    self.g[l][b0][bl] = (err @ prob.heads[l]) / scale

    def kl(self, alloc: tuple[int, ...]) -> float:
        b0, bls = alloc[0], alloc[1:]
        dz = sum(self.g[l][b0][bls[l]] for l in range(self.L))
        return float(kl_rows(self.p, self.z + dz).mean())

    def kl_all(self, budget: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
        allocs = list(allocations(budget, self.L + 1, self.bmax))
        A = np.array(allocs)
        n, v = self.z.shape
        gflat = [np.array([[self.g[l][b0][bl].ravel()
                             for bl in range(self.bmax + 1)]
                            for b0 in range(self.bmax + 1)])
                 for l in range(self.L)]
        kls = np.empty(len(allocs))
        log_p = np.log(np.maximum(self.p, 1e-300))
        ent = np.sum(self.p * log_p, axis=1)          # (n,)
        for s in range(0, len(allocs), 256):
            chunk = A[s:s + 256]
            dz = sum(gflat[l][chunk[:, 0], chunk[:, l + 1]]
                     for l in range(self.L))
            z_hat = (self.z.ravel()[None, :] + dz).reshape(-1, n, v)
            z_hat = z_hat - z_hat.max(axis=2, keepdims=True)
            log_q = z_hat - np.log(np.exp(z_hat).sum(axis=2, keepdims=True))
            kls[s:s + 256] = (ent[None, :]
                              - np.einsum("nv,anv->an", self.p, log_q)
                              ).mean(axis=1)
        return allocs, kls

    def proxy(self, alloc: tuple[int, ...], weights: np.ndarray,
              kind: str = "rel") -> float:
        b0, bls = alloc[0], alloc[1:]
        table = self.rel if kind == "rel" else self.abserr
        return float(sum(weights[l] * table[l, b0, bls[l]]
                         for l in range(self.L)))

    def proxy_all(self, allocs, weights: np.ndarray,
                  kind: str = "rel") -> np.ndarray:
        A = np.array(allocs)
        table = self.rel if kind == "rel" else self.abserr
        return sum(weights[l] * table[l][A[:, 0], A[:, l + 1]]
                   for l in range(self.L))


def tables(prob: Problem, which: str, bmax: int = 6) -> Tables:
    key = (which, bmax)
    if key not in prob._tables:
        prob._tables[key] = Tables(prob, which, bmax)
    return prob._tables[key]


# --------------------------------------------------------------------------
# sensitivity estimation by perturbation (the paper's probe)
# --------------------------------------------------------------------------

def estimate_sens(prob: Problem, n_tokens: int = 256, draws: int = 4,
                  sigma: float = 0.1, structured: bool = False,
                  seed: int = 12345) -> np.ndarray:
    """Perturb each loop's calibration cache with Gaussian noise and measure
    KL increase per unit noise variance.  `structured` scales the noise per
    channel like the cache itself (quantization-like); otherwise isotropic.
    Returns s_hat normalised to the same sum as the true sensitivities
    (only ratios matter for allocation)."""
    rng = np.random.default_rng(seed)
    X = [x[:n_tokens] for x in prob.X_cal]
    z = prob.logits(X)
    p = softmax(z)
    scale = np.sqrt(prob.sens.sum())
    chan = np.sqrt((np.mean(X, axis=0) ** 2).mean(axis=0) + 1e-12)
    chan = chan / np.sqrt((chan ** 2).mean())
    est = np.zeros(prob.L)
    for l in range(prob.L):
        vals = []
        for _ in range(draws):
            eps = sigma * rng.standard_normal(X[l].shape)
            if structured:
                eps = eps * chan
            dz = (eps @ prob.heads[l]) / scale
            vals.append(kl_rows(p, z + dz).mean())
        est[l] = np.mean(vals) / sigma ** 2
    if est.sum() <= 0:
        return prob.sens.copy()
    return est * (prob.sens.sum() / est.sum())


# --------------------------------------------------------------------------
# allocators
# --------------------------------------------------------------------------

def choose_by_proxy(prob: Problem, budget: int, weights: np.ndarray,
                    kind: str = "rel", bmax: int = 6) -> tuple[int, ...]:
    cal = tables(prob, "cal", bmax)
    allocs = list(allocations(budget, prob.L + 1, bmax))
    return allocs[int(np.argmin(cal.proxy_all(allocs, weights, kind)))]


def greedy_by_proxy(prob: Problem, budget: int, weights: np.ndarray,
                    kind: str = "rel", bmax: int = 6) -> tuple[int, ...]:
    cal = tables(prob, "cal", bmax)
    alloc = [0] * (prob.L + 1)
    for _ in range(budget):
        best_i, best_v = None, np.inf
        for i in range(prob.L + 1):
            if alloc[i] >= bmax:
                continue
            trial = list(alloc)
            trial[i] += 1
            v = cal.proxy(tuple(trial), weights, kind)
            if v < best_v:
                best_i, best_v = i, v
        alloc[best_i] += 1
    return tuple(alloc)


def oracle(prob: Problem, budget: int, which: str = "eval",
           bmax: int = 6) -> tuple[tuple[int, ...], float]:
    t = tables(prob, which, bmax)
    allocs, kls = t.kl_all(budget)
    i = int(np.argmin(kls))
    return allocs[i], float(kls[i])


def independent_kl(prob: Problem, budget: int, weights: np.ndarray | None = None,
                   bmax: int = 6) -> tuple[tuple[int, ...], float]:
    """No anchor: quantize each X_l directly; allocation chosen by weighted
    relative error on calibration (or equal bits if weights is None),
    evaluated by true KL on eval.  Same total budget."""
    L = prob.L
    if weights is None:
        alloc = equal_allocation(budget, L)
    else:
        rel = np.zeros((L, bmax + 1))
        for l in range(L):
            lo, hi = fit_scales(prob.X_cal[l], prob.granularity)
            denom = float((prob.X_cal[l] ** 2).sum())
            for b in range(bmax + 1):
                err = quantize(prob.X_cal[l], b, lo, hi) - prob.X_cal[l]
                rel[l, b] = float((err ** 2).sum()) / denom
        alloc = min(allocations(budget, L, bmax),
                    key=lambda a: sum(weights[l] * rel[l, a[l]]
                                      for l in range(L)))
    z = prob.logits(prob.X_eval)
    p = softmax(z)
    scale = np.sqrt(prob.sens.sum())
    dz = 0.0
    for l in range(L):
        lo, hi = fit_scales(prob.X_cal[l], prob.granularity)
        err = quantize(prob.X_eval[l], alloc[l], lo, hi) - prob.X_eval[l]
        dz = dz + (err @ prob.heads[l]) / scale
    return alloc, float(kl_rows(p, z + dz).mean())


def evaluate_methods(prob: Problem, budget: int = 10, bmax: int = 6,
                     sens_hat: np.ndarray | None = None) -> dict:
    """Chosen allocation + eval KL for every allocator, plus oracle bounds."""
    ev = tables(prob, "eval", bmax)
    if sens_hat is None:
        sens_hat = estimate_sens(prob)
    ones = np.ones(prob.L)
    picks = {
        "equal": equal_allocation(budget, prob.L + 1),
        "unweighted_rel": choose_by_proxy(prob, budget, ones, "rel", bmax),
        "unweighted_abs": choose_by_proxy(prob, budget, ones, "abs", bmax),
        "loopdelta_true": choose_by_proxy(prob, budget, prob.sens, "rel", bmax),
        "loopdelta": choose_by_proxy(prob, budget, sens_hat, "rel", bmax),
        "loopdelta_abs": choose_by_proxy(prob, budget, sens_hat, "abs", bmax),
        "greedy": greedy_by_proxy(prob, budget, sens_hat, "rel", bmax),
    }
    out = {name: {"alloc": a, "kl": ev.kl(a)} for name, a in picks.items()}
    a_cal, _ = oracle(prob, budget, "cal", bmax)
    a_ev, kl_ev = oracle(prob, budget, "eval", bmax)
    out["oracle_cal"] = {"alloc": a_cal, "kl": ev.kl(a_cal)}
    out["oracle_eval"] = {"alloc": a_ev, "kl": kl_ev}
    a_ind, kl_ind = independent_kl(prob, budget, sens_hat, bmax)
    out["independent"] = {"alloc": a_ind, "kl": kl_ind}
    out["_sens_hat"] = sens_hat
    return out
