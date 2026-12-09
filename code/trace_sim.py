"""TRACE: Trust-Regulated, Audit-Calibrated Escalation.

Simulation framework for routing generative-AI outputs in knowledge work to
(i) automatic acceptance, (ii) standard human review or (iii) forced
deliberation review, while controlling the long-run residual error rate of
delivered outputs under unobservable reviewer misses and endogenous
complacency dynamics.

AI outputs and their uncertainty signals are real (open-weight LLMs answering
MMLU business/management/economics/law/accounting questions); the human
reviewer is simulated with a behavioural model of trust, complacency and
fatigue (see HumanReviewer).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field, replace
from sklearn.linear_model import LogisticRegression

SUBJECTS = ["management", "marketing", "business_ethics", "public_relations",
            "high_school_microeconomics", "high_school_macroeconomics",
            "econometrics", "professional_accounting", "professional_law"]
# uncertainty signals of the AI output plus the (known) task category
FEATS = ["pmax", "margin", "entropy", "lpmax"] + [f"cat_{s}" for s in SUBJECTS]


def add_feats(df):
    df = df.copy()
    df["lpmax"] = np.log(df.pmax / (1 - df.pmax + 1e-6))
    df["wrong"] = 1 - df.correct
    for s in SUBJECTS:
        df[f"cat_{s}"] = (df.subject == s).astype(float)
    return df


# --------------------------------------------------------------------------
# Behavioural reviewer model (simulated; unknown to every routing policy)
# --------------------------------------------------------------------------
@dataclass
class HumanParams:
    d_max: float = 0.92      # detection of a vigilant, rested reviewer (standard review)
    d_min: float = 0.40      # detection of a fully complacent reviewer
    gamma: float = 1.5       # curvature of trust -> vigilance
    dF_max: float = 0.97     # forced-deliberation detection bounds
    dF_min: float = 0.80
    kappa: float = 0.02      # trust gain after an output perceived as correct
    kappa_neg: float = 0.06  # trust loss after a perceived AI error
    tau0: float = 0.5        # initial trust
    probe_hit: float = 0.15  # proportional trust reduction after catching a probe
    probe_miss: float = 0.40 # proportional trust reduction after missing a probe
    fat_decay: float = 0.97  # workload memory
    fat_scale: float = 60.0
    fat_max: float = 0.15    # max proportional loss of detection from fatigue
    fa_R: float = 0.02       # false override of a correct output (standard)
    fa_F: float = 0.03       # false override (forced deliberation)
    trust_dynamic: bool = True
    # Affective state (valence v in [-1, 1]: negative = irritated/angry, positive = happy)
    affect: bool = False
    aff_rate: float = 0.01      # per-item probability of an incidental mood episode
    aff_persist: float = 0.98   # mood decays towards neutral
    aff_trust: float = 0.15     # happy raises, angry lowers effective trust (Dunn & Schweitzer, 2005)
    aff_heur: float = 0.25      # strong moods of either sign induce heuristic processing
    aff_probe: float = 0.0      # irritation caused by a revealed missed probe


class HumanReviewer:
    def __init__(self, hp: HumanParams, rng):
        self.hp, self.rng = hp, rng
        self.tau, self.w, self.v = hp.tau0, 0.0, 0.0

    def fatigue(self):
        return 1 - self.hp.fat_max * min(1.0, self.w / self.hp.fat_scale)

    def det(self, mode):
        hp, phi = self.hp, self.fatigue()
        tau = self.tau
        if hp.affect:
            tau = min(1.0, max(0.0, tau + hp.aff_trust * self.v))
            phi *= 1 - hp.aff_heur * abs(self.v)
        v = (1 - tau)
        if mode == "R":
            return (hp.d_min + (hp.d_max - hp.d_min) * v ** hp.gamma) * phi
        return (hp.dF_min + (hp.dF_max - hp.dF_min) * v ** (hp.gamma / 3)) * phi

    def tick(self, t_spent):
        self.w = self.hp.fat_decay * self.w + t_spent
        hp = self.hp
        if hp.affect:
            self.v *= hp.aff_persist
            if self.rng.random() < hp.aff_rate:
                self.v = (1 if self.rng.random() < 0.5 else -1) * self.rng.uniform(0.5, 1.0)

    def review(self, wrong, mode, probe=False):
        """Return (detected_error, final_output_wrong)."""
        hp = self.hp
        if wrong:
            hit = self.rng.random() < self.det(mode)
            final_wrong = not hit
            perceived_err = hit
        else:
            fa = self.rng.random() < (hp.fa_R if mode == "R" else hp.fa_F)
            final_wrong = fa
            perceived_err = fa
            hit = fa
        if hp.trust_dynamic:
            if probe:  # probes are revealed afterwards -> calibration feedback
                self.tau *= (1 - (hp.probe_hit if hit else hp.probe_miss))
                if hp.affect and not hit:
                    self.v = max(-1.0, self.v - hp.aff_probe)
            elif perceived_err:
                self.tau -= hp.kappa_neg * self.tau
            else:
                self.tau += hp.kappa * (1 - self.tau)
        return hit, final_wrong


# --------------------------------------------------------------------------
# Costs and configuration
# --------------------------------------------------------------------------
@dataclass
class Costs:
    R: float = 1.0   # standard review (time units, ~minutes)
    F: float = 2.2   # forced-deliberation review
    A: float = 3.0   # gold-standard audit by a second expert


@dataclass
class TraceCfg:
    alpha: float = 0.05
    eta: float = 0.5           # dual step size
    lam_max: float = 1e4
    lam_init_max: float = 300.0
    q: float = 0.05            # audit probability
    rho_min: float = 0.01      # probe rate bounds
    rho_max: float = 0.08
    beta_discount: float = 0.93
    prior_d: tuple = (6.0, 4.0)    # Beta prior for standard-review detection
    prior_dF: tuple = (9.0, 1.0)
    use_probes: bool = True
    probe_feedback: bool = True
    use_dr: bool = True
    use_friction: bool = True
    multiplicative: bool = False
    warm_factor: float = 0.7       # warm-start lambda for a target of warm_factor * alpha
    lam_min: float = 0.5
    refit_every: int = 200
    window: int = 150


def fit_model(X, y):
    m = LogisticRegression(C=1.0, max_iter=500)
    m.fit(X, y)
    return m


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------
class Policy:
    name = "base"
    def start(self, calib, costs, alpha, rng): ...
    def probe_now(self): return None   # None or mode
    def act(self, x, p): ...
    def observe(self, **kw): ...


class Fixed(Policy):
    def __init__(self, action, name):
        self.a, self.name = action, name
    def start(self, calib, costs, alpha, rng): pass
    def act(self, x, p): return self.a


class CRCThreshold(Policy):
    """Conformal-risk-control threshold calibrated offline.

    Accept if p_hat <= theta, otherwise standard review. theta is the largest
    value whose finite-sample-corrected calibration risk is <= alpha, where the
    risk of reviewed items assumes a reviewer with detection d0 and false
    override f0 (d0=1, f0=0 gives the oracle-reviewer assumption common in
    selective prediction / conformal selection).
    """
    def __init__(self, d0=1.0, f0=0.0, name="CRC-oracle"):
        self.d0, self.f0, self.name = d0, f0, name
    def start(self, calib, costs, alpha, rng):
        p, y = calib.phat.values, calib.wrong.values
        n = len(p)
        best = -1.0
        for th in np.unique(np.concatenate([[0.0], p])):
            acc = p <= th
            loss = np.where(acc, y, y * (1 - self.d0) + (1 - y) * self.f0)
            if (n / (n + 1)) * loss.mean() + 1 / (n + 1) <= alpha:
                best = max(best, th)
        self.th = best
    def act(self, x, p): return "A" if p <= self.th else "R"


class Trace(Policy):
    """TRACE (the proposed algorithm)."""
    def __init__(self, cfg: TraceCfg, name="TRACE"):
        self.cfg, self.name = cfg, name

    def start(self, calib, costs, alpha, rng):
        c = self.cfg
        self.costs, self.alpha, self.rng = costs, alpha, rng
        self.X = calib[FEATS].values.copy(); self.y = calib.wrong.values.copy()
        self.model = fit_model(self.X, self.y)
        self.aR, self.bR = c.prior_d; self.aF, self.bF = c.prior_dF
        self.faN, self.faK = 50.0, 1.0       # false-override Beta (correct, override)
        self.t = 0
        self.flags, self.expflags = [], []
        self.rho = c.rho_min
        self.newX, self.newy = [], []
        # warm start lambda: smallest lambda whose plug-in calibration risk <= alpha
        p = self.model.predict_proba(self.X)[:, 1]
        self.lam = c.lam_init_max
        for lam in np.linspace(0, c.lam_init_max, 601):
            r = np.array([self._choose(pi, lam)[1] for pi in p]).mean()
            if r <= alpha * c.warm_factor:
                self.lam = lam; break
        self.lam_hist, self.dhat_hist, self.rho_hist = [], [], []

    # estimates ----------------------------------------------------------
    def dR(self): return self.aR / (self.aR + self.bR)
    def dF(self): return self.aF / (self.aF + self.bF)
    def fa(self): return self.faK / (self.faN + self.faK)

    def risks(self, p):
        f = self.fa()
        r = {"A": p, "R": p * (1 - self.dR()) + (1 - p) * f}
        if self.cfg.use_friction:
            r["F"] = p * (1 - self.dF()) + (1 - p) * (f * 1.5)
        return r

    def _choose(self, p, lam):
        r = self.risks(p)
        cost = {"A": 0.0, "R": self.costs.R, "F": self.costs.F}
        a = min(r, key=lambda k: cost[k] + lam * r[k])
        return a, r[a]

    # probing ------------------------------------------------------------
    def probe_now(self):
        c = self.cfg
        if not c.use_probes:
            return None
        # complacency signal from unlabelled data: realised flag rate among
        # reviewed items relative to the flag rate predicted by p_hat * d_hat
        if len(self.flags) >= 30:
            g = np.sum(self.flags[-c.window:]) / max(1e-6, np.sum(self.expflags[-c.window:]))
            drift = min(1.0, max(0.0, (1 - g) / 0.4))
        else:
            drift = 1.0
        var = self.aR * self.bR / ((self.aR + self.bR) ** 2 * (self.aR + self.bR + 1))
        unc = min(1.0, max(0.0, (np.sqrt(var) - 0.08) / 0.10))
        self.rho = c.rho_min + (c.rho_max - c.rho_min) * max(drift, unc)
        if self.rng.random() < self.rho:
            # probe the mode the policy is currently using most
            return "F" if (self.cfg.use_friction and self.lastmodeF > 0.5) else "R"
        return None
    lastmodeF = 0.0

    def probe_result(self, mode, hit):
        d = self.cfg.beta_discount
        if mode == "R":
            self.aR = d * self.aR + hit + (1 - d) * self.cfg.prior_d[0]
            self.bR = d * self.bR + (1 - hit) + (1 - d) * self.cfg.prior_d[1]
        else:
            self.aF = d * self.aF + hit + (1 - d) * self.cfg.prior_dF[0]
            self.bF = d * self.bF + (1 - hit) + (1 - d) * self.cfg.prior_dF[1]

    # acting -------------------------------------------------------------
    def act(self, x, p):
        a, r = self._choose(p, self.lam)
        self.cur = (a, r, p)
        if a in "RF":
            self.lastmodeF = 0.9 * self.lastmodeF + 0.1 * (a == "F")
        return a

    def observe(self, x, flagged, audited, final_wrong, ai_wrong):
        c = self.cfg
        a, r, p = self.cur
        self.t += 1
        if a in "RF":
            self.flags.append(flagged)
            d = self.dR() if a == "R" else self.dF()
            self.expflags.append(p * d + (1 - p) * self.fa())
        if audited:
            self.newX.append(x); self.newy.append(ai_wrong)
            if a in "RF":
                if ai_wrong:
                    self.probe_result(a, int(not final_wrong))
                else:
                    self.faN += (not final_wrong); self.faK += final_wrong
        # doubly-robust (or plug-in) residual-error estimate
        if c.use_dr:
            e_hat = r + (audited / c.q) * (final_wrong - r)
        else:
            e_hat = r
        if c.multiplicative:
            self.lam = float(np.clip(self.lam * np.exp(c.eta * (e_hat - self.alpha)), c.lam_min, c.lam_max))
        else:
            self.lam = float(np.clip(self.lam + c.eta * (e_hat - self.alpha), 0.0, c.lam_max))
        if self.t % c.refit_every == 0 and len(self.newy) > 0:
            X = np.vstack([self.X, np.array(self.newX)])
            y = np.concatenate([self.y, np.array(self.newy)])
            if len(np.unique(y)) == 2:
                self.model = fit_model(X, y)
        self.lam_hist.append(self.lam); self.dhat_hist.append(self.dR())
        self.rho_hist.append(self.rho)


# --------------------------------------------------------------------------
# Stream construction and episode runner
# --------------------------------------------------------------------------
CALIB_SUBJ = ["management", "marketing", "business_ethics", "public_relations"]


def split(df, seed, calib_frac=0.3):
    """Calibration from a subset of 'familiar' subjects only (domain shift)."""
    rng = np.random.default_rng(seed)
    cal_idx = []
    for s in CALIB_SUBJ:
        idx = df.index[df.subject == s].values
        cal_idx += list(rng.choice(idx, int(calib_frac * len(idx)), replace=False))
    calib = df.loc[cal_idx]
    pool = df.drop(index=cal_idx)
    return calib, pool


def make_stream(pool, seed, block=400, mixed=False):
    rng = np.random.default_rng(seed + 1000)
    subjects = list(pool.subject.unique())
    rng.shuffle(subjects)
    parts = []
    for s in subjects:
        sub = pool[pool.subject == s]
        parts.append(sub.sample(block, replace=True, random_state=int(rng.integers(1e9))))
    out = pd.concat(parts, ignore_index=True)
    if mixed:   # requests from all domains arrive interleaved
        out = out.sample(frac=1.0, random_state=seed + 2000).reset_index(drop=True)
    return out


def run_episode(policy, df, seed, hp=HumanParams(), costs=Costs(), alpha=0.05, block=400, mixed=False):
    rng = np.random.default_rng(seed)
    calib, pool = split(df, seed)
    base = fit_model(calib[FEATS].values, calib.wrong.values)
    calib = calib.assign(phat=base.predict_proba(calib[FEATS].values)[:, 1])
    stream = make_stream(pool, seed, block, mixed)
    probes = calib[calib.wrong == 1]   # bank of known-erroneous outputs
    human = HumanReviewer(hp, np.random.default_rng(seed + 7))
    policy.start(calib, costs, alpha, np.random.default_rng(seed + 11))
    T = len(stream)
    E = np.zeros(T); act = np.empty(T, dtype=object); time = 0.0
    n_probe = n_audit = 0
    tau_tr = np.zeros(T); det_tr = np.zeros(T)
    X = stream[FEATS].values
    P = (policy.model.predict_proba(X)[:, 1] if hasattr(policy, "model")
         else base.predict_proba(X)[:, 1])
    for t in range(T):
        mode = policy.probe_now()
        if mode is not None:
            n_probe += 1
            fb = getattr(policy, "cfg", None) is None or policy.cfg.probe_feedback
            hit, _ = human.review(True, mode, probe=fb)
            ct = costs.R if mode == "R" else costs.F
            time += ct; human.tick(ct)
            policy.probe_result(mode, int(hit))
        x = X[t]
        if hasattr(policy, "model"):
            m = policy.model
            p = 1.0 / (1.0 + np.exp(-(x @ m.coef_[0] + m.intercept_[0])))
        else:
            p = P[t]
        a = policy.act(x, p)
        wrong = bool(stream.wrong.iat[t])
        if a == "A":
            flagged, final_wrong = False, wrong
            human.tick(0.0)
        else:
            flagged, final_wrong = human.review(wrong, a)
            ct = costs.R if a == "R" else costs.F
            time += ct; human.tick(ct)
        audited = False
        if isinstance(policy, Trace) and policy.cfg.use_dr:
            audited = policy.rng.random() < policy.cfg.q
            if audited:
                n_audit += 1; time += costs.A
        policy.observe(x=x, flagged=int(flagged), audited=int(audited),
                       final_wrong=int(final_wrong), ai_wrong=int(wrong))
        # an audit corrects the audited item as a side effect, but we count the
        # pre-audit error so that the guarantee is about the routing policy
        E[t] = final_wrong; act[t] = a
        tau_tr[t] = human.tau; det_tr[t] = human.det("R")
    out = dict(policy=policy.name, seed=seed, T=T, err=E.mean(), time=time / T,
               ai_err=stream.wrong.mean(),
               share_A=np.mean(act == "A"), share_R=np.mean(act == "R"),
               share_F=np.mean(act == "F"), probes=n_probe / T, audits=n_audit / T,
               final_trust=tau_tr[-1], mean_det=det_tr.mean(),
               worst_group=max(E[stream.subject.values == s].mean() for s in np.unique(stream.subject.values)),
               **{f"err_{s}": E[stream.subject.values == s].mean() for s in np.unique(stream.subject.values)})
    traces = dict(E=E, tau=tau_tr, det=det_tr, act=act,
                  subj=stream.subject.values)
    if isinstance(policy, Trace):
        traces.update(lam=np.array(policy.lam_hist), dhat=np.array(policy.dhat_hist),
                      rho=np.array(policy.rho_hist))
    return out, traces


def policies(alpha=0.05, cfg=None):
    cfg = cfg or TraceCfg(alpha=alpha)
    return [
        lambda: Fixed("A", "AI-only"),
        lambda: Fixed("R", "Review-all"),
        lambda: Fixed("F", "Deliberate-all"),
        lambda: CRCThreshold(1.0, 0.0, "CRC-oracle"),
        lambda: CRCThreshold(0.60, 0.02, "CRC-static"),
        lambda: Trace(replace(cfg, use_dr=False, use_probes=False), "Adaptive-plugin"),
        lambda: Trace2(Trace2Cfg(**{**cfg.__dict__, "use_probes": False}), "TRACE-noProbe"),
        lambda: Trace2(Trace2Cfg(**{**cfg.__dict__, "probe_feedback": False}), "TRACE-noFeedback"),
        lambda: Trace2(Trace2Cfg(**{**cfg.__dict__, "use_friction": False}), "TRACE-noFriction"),
        lambda: Trace(cfg, "TRACE-heurProbe"),
        lambda: Trace2(Trace2Cfg(**{**cfg.__dict__, "group_prices": True}), "TRACE-G"),
        lambda: Trace2(Trace2Cfg(**cfg.__dict__), "TRACE"),
    ]


# --------------------------------------------------------------------------
# TRACE v2: renewal-optimal probing and multi-resolution (group) prices
# --------------------------------------------------------------------------
CAT_IDX = slice(4, 4 + len(SUBJECTS))


@dataclass
class Trace2Cfg(TraceCfg):
    renewal: bool = True          # renewal-optimal, price-coupled probe rate
    L: float = 60.0               # decay scale of vigilance after a revealed probe (in reviewed items)
    fit_discount: float = 0.995   # forgetting for the vigilance-decay regression
    min_obs: int = 15
    K_max: int = 1000
    group_prices: bool = False    # multi-resolution prices: max(global, group)
    eta_g: float = 2.0


class Trace2(Trace):
    """TRACE with renewal-optimal probing and multi-resolution prices."""

    dfit = None

    def start(self, calib, costs, alpha, rng):
        self.dfit = None
        super().start(calib, costs, alpha, rng)
        self.k = 0                       # standard reviews since the last revealed probe
        self.obs = []                    # (phi(k), hit) observations of standard-review detection
        self.mu = np.full(len(SUBJECTS), np.nan)  # group prices (initialised lazily from the global price)
        self.lam0 = self.lam
        self.sR = 0.5                    # recent share of items sent to standard review
        self.pR = 0.3                    # recent mean p_hat of items sent to standard review
        self.Kstar = None
        self.dfit = None

    # vigilance-decay model d(k) = a - b * (1 - exp(-k/L)) -----------------
    def phi(self, k):
        return 1.0 - np.exp(-k / self.cfg.L)

    def fit_decay(self):
        c = self.cfg
        if len(self.obs) < c.min_obs:
            self.dfit = None; return
        o = np.array(self.obs[-600:])
        w = c.fit_discount ** np.arange(len(o))[::-1]
        X = np.column_stack([np.ones(len(o)), -o[:, 0]])
        W = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(X * W, o[:, 1] * W[:, 0], rcond=None)
        a = float(np.clip(coef[0], 0.2, 1.0))
        b = float(np.clip(coef[1], 0.0, a - 0.05))
        self.dfit = (a, b)

    def dR(self):
        if self.cfg.renewal and self.dfit is not None:
            a, b = self.dfit
            return a - b * self.phi(self.k)
        return super().dR()

    def optimal_interval(self, lam):
        """Renewal-reward optimum: K* = argmin_K [c_probe + lam * pR * sum_k b*phi(k)] / K."""
        a, b = self.dfit
        K = np.arange(1, self.cfg.K_max + 1)
        cum = np.cumsum(b * self.phi(K))
        avg = (self.costs.R + lam * self.pR * cum) / K
        return int(K[np.argmin(avg)])

    def probe_now(self):
        c = self.cfg
        if not c.use_probes:
            return None
        if not c.renewal:
            return super().probe_now()
        if self.dfit is None:
            self.rho = 0.5 * (c.rho_min + c.rho_max)      # exploration until the decay is identified
        else:
            self.Kstar = self.optimal_interval(self.cur_lam())
            self.rho = float(np.clip(self.sR / self.Kstar, c.rho_min, c.rho_max))
        return "R" if self.rng.random() < self.rho else None

    def probe_result(self, mode, hit):
        super().probe_result(mode, hit)
        if mode == "R":
            self.obs.append((self.phi(self.k), hit))
            self.k = 0
            self.fit_decay()

    # prices -------------------------------------------------------------
    def group(self, x):
        return int(np.argmax(x[CAT_IDX]))

    def cur_lam(self):
        if self.cfg.group_prices and hasattr(self, "g"):
            if np.isnan(self.mu[self.g]):
                self.mu[self.g] = self.lam
            return max(self.lam, self.mu[self.g])
        return self.lam

    def act(self, x, p):
        self.g = self.group(x)
        lam = self.cur_lam()
        a, r = self._choose(p, lam)
        self.cur = (a, r, p)
        self.sR = 0.98 * self.sR + 0.02 * (a == "R")
        if a == "R":
            self.pR = 0.98 * self.pR + 0.02 * p
        if a in "RF":
            self.lastmodeF = 0.9 * self.lastmodeF + 0.1 * (a == "F")
        return a

    def observe(self, x, flagged, audited, final_wrong, ai_wrong):
        c = self.cfg
        a, r, p = self.cur
        if a == "R":
            if audited and ai_wrong:
                self.obs.append((self.phi(self.k), int(not final_wrong)))
            self.k += 1
        lam_before = self.lam
        super().observe(x, flagged, audited, final_wrong, ai_wrong)
        if c.group_prices:
            e_hat = r + (audited / c.q) * (final_wrong - r) if c.use_dr else r
            # global price (self.lam) is updated by the parent class; group price here
            self.mu[self.g] = max(0.0, self.mu[self.g] + c.eta_g * (e_hat - self.alpha))
            self.lam_hist[-1] = max(self.lam, self.mu[self.g])
        if self.t % 50 == 0:
            self.fit_decay()
