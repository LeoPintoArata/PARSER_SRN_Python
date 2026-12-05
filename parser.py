"""
PARSER model — Perruchet & Vinter (1998)
Tkinter GUI: load an Excel/CSV file, configure parameters,
run the simulation, visualise results, and test recognition
of target vs foil triplets (2AFC task).

A "Parameter search" tab runs a grid of configurations (forgetting,
interference, threshold, choice noise, with / without primitives) and ranks
them by their fit to human 2AFC accuracies, trial by trial or per condition.
An optional second criterion checks which transitions are stronger in the
perceptual store at the end of training (e.g. first-phase pairs vs
within-triplet transitions), so that a model has to reproduce both results.
Same options and file formats as the SRN app (srn_app.py).

Usage:
    python parser.py

Dependencies:
    pip install pandas openpyxl matplotlib numpy
    (tkinter is included in the standard Python distribution)
"""

import itertools
import multiprocessing as mp
import os
import random
import re
import threading
import time
import tkinter as tk
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import numpy as np
import pandas as pd


# ============================================================
# 1. ENCODING  (integer positions → single characters)
# ============================================================

def encode_positions(positions: list) -> tuple:
    """
    Map a list of values (integers or strings) to single characters so the
    PARSER model can treat each unique stimulus as an atomic symbol.

    The mapping is built from ALL unique values at once, so the same character
    always refers to the same position regardless of which block it appears in.

    Returns:
        sequence : str   — the full encoded sequence
        mapping  : dict  — {original_value: character}
    """
    unique_vals = sorted(set(positions), key=lambda x: (isinstance(x, str), x))
    if len(unique_vals) > 62:
        raise ValueError(
            f"Too many unique values ({len(unique_vals)}) — maximum is 62."
        )
    chars = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
    )
    mapping  = {v: chars[i] for i, v in enumerate(unique_vals)}
    sequence = "".join(mapping[p] for p in positions)
    return sequence, mapping


# ============================================================
# 2. PARSER MODEL CORE
# ============================================================

class PerceptualStore:
    """
    The Perceptual Store (PS) holds all units currently known to the model,
    together with their associative weights.

    Primitives (single symbols) are initialised with weight = 1 and their
    weight is floored at 1 during cleaning so they can never be removed.
    """

    def __init__(self, primitives: str, thresh=1.0, forg=0.05, interf=0.005):
        self.units   = list(primitives)
        self.weights = [1.0] * len(primitives)
        self.thresh  = thresh
        self.forg    = forg
        self.interf  = interf
        self.n_prim  = len(primitives)

    def find_unit(self, s: str) -> int:
        """Return the index of unit s, or -1 if absent."""
        try:
            return self.units.index(s)
        except ValueError:
            return -1

    def clean(self):
        """
        Remove units whose weight has fallen to 0 or below.
        Primitive weights are first floored to 1 (they cannot be lost).
        Faithful to cleaning.m.
        """
        for i in range(min(self.n_prim, len(self.weights))):
            if self.weights[i] < 1:
                self.weights[i] = 1.0
        keep         = [(u, w) for u, w in zip(self.units, self.weights) if w > 0]
        self.units   = [x[0] for x in keep]
        self.weights = [x[1] for x in keep]

    def step_G(self, percept: str):
        """
        Apply forgetting and interference after each perception event.
        Faithful to stepG.m — triple loop so each character position in a unit
        is penalised separately (a unit sharing N positions with the percept
        loses N × interf, not just 1 × interf).
        """
        percept_size = len(percept)

        for j in range(percept_size):
            target = percept[j]
            for i in range(len(self.units)):
                for k in range(len(self.units[i])):
                    if target == self.units[i][k]:
                        self.weights[i] -= self.interf

        self.weights = [w - self.forg for w in self.weights]

        for i in range(len(self.units)):
            if len(self.units[i]) == percept_size and self.units[i] == percept:
                self.weights[i] += self.forg


def _best_match(ps: PerceptualStore, sequence: str, pos: int):
    """
    Find the above-threshold unit that best matches `sequence` at `pos`.
    Priority: largest size first, then most recently added (faithful to MATLAB).
    """
    max_size = max(
        (len(u) for i, u in enumerate(ps.units) if ps.weights[i] >= ps.thresh),
        default=0
    )
    for size in range(max_size, 0, -1):
        for i in range(len(ps.units) - 1, -1, -1):
            if ps.weights[i] < ps.thresh:
                continue
            if len(ps.units[i]) != size:
                continue
            if pos + size > len(sequence):
                continue
            if sequence[pos:pos + size] == ps.units[i]:
                return ps.units[i], i, size
    return None, -1, 0


def _step_F(ps, sequence, pos):
    """Step F: window = 1 unit. Reinforce best match by +0.5 then run stepG."""
    u, idx, sz = _best_match(ps, sequence, pos)
    if u is None:
        return None, None
    ps.weights[idx] += 0.5
    ps.step_G(u)
    return u, sz


def _step_B(ps, sequence, pos, n_units):
    """
    Step B: window = 2 or 3 units. Build percept from consecutive best matches.
    New percept → StepC+D (create + reinforce segments).
    Existing percept → StepE (reinforce). Then stepG.
    """
    segments, segment_idxs, cur_pos = [], [], pos
    for _ in range(n_units):
        u, idx, sz = _best_match(ps, sequence, cur_pos)
        if u is None:
            return None, None
        segments.append(u)
        segment_idxs.append(idx)
        cur_pos += sz

    percept      = "".join(segments)
    percept_size = cur_pos - pos
    exist_idx    = ps.find_unit(percept)

    if exist_idx == -1:
        ps.units.append(percept)
        ps.weights.append(1.0)
        for idx in segment_idxs:
            ps.weights[idx] += 0.5
    else:
        ps.weights[exist_idx] += 0.5

    ps.step_G(percept)
    return percept, percept_size


def run_parser_on_blocks(blocks: list, primitives: str,
                         thresh=1.0, forg=0.05, interf=0.005,
                         rng=None, on_block_end=None):
    """
    Run PARSER on an ordered list of encoded sequences (one per block).
    The PS is shared across blocks (cumulative learning) but the attention
    window never spans a block boundary.

    rng          : source of the random window sizes — a random.Random(seed)
                   for a reproducible run; default = the global `random`
                   module (seeded or not by the caller).
    on_block_end : optional callable(block_index, ps), called after each
                   block (used to read the store at the end of a block).
    """
    rng = rng or random
    ps  = PerceptualStore(primitives, thresh, forg, interf)
    log = []

    for b, block_seq in enumerate(blocks):
        pos = 0
        while pos < len(block_seq):
            n_units = rng.randint(1, 3)
            if n_units == 1:
                percept, p_size = _step_F(ps, block_seq, pos)
            else:
                percept, p_size = _step_B(ps, block_seq, pos, n_units)

            if percept is None or p_size == 0:
                pos += 1
                continue

            pos += p_size
            ps.clean()
            log.append(len(ps.units))

        if on_block_end is not None:
            on_block_end(b, ps)

    return ps, log


def run_simulations(blocks: list, primitives: str,
                    thresh, forg, interf, n_sim,
                    progress_cb=None):
    """
    Run n_sim independent simulations and average final unit weights.
    Returns (avg_sorted, mean_log, n_prim).
    """
    agg, all_logs = {}, []

    for i in range(n_sim):
        ps, log = run_parser_on_blocks(blocks, primitives, thresh, forg, interf)
        all_logs.append(log)
        for j in range(ps.n_prim, len(ps.units)):
            u, w = ps.units[j], ps.weights[j]
            agg.setdefault(u, []).append(w)
        if progress_cb:
            progress_cb(i + 1, n_sim)

    avg        = {u: sum(ws) / n_sim for u, ws in agg.items()}
    avg_sorted = sorted(avg.items(), key=lambda x: -x[1])

    max_len  = max(len(l) for l in all_logs)
    padded   = [l + [l[-1]] * (max_len - len(l)) for l in all_logs]
    mean_log = np.mean(padded, axis=0)

    return avg_sorted, mean_log, ps.n_prim


# ============================================================
# 3. RECOGNITION MODULE
# ============================================================

def familiarity_score(ps: PerceptualStore, encoded_triplet: str,
                      include_primitives: bool = True) -> float:
    """
    Compute a familiarity score for a triplet from the final PS state.

    The score is the sum of weights of all PS units that are substrings of
    the triplet (including the triplet itself if it exists as a unit).
    Only units at or above the perception threshold contribute.

    Parameters
    ----------
    include_primitives : bool
        If True  (default) — all units contribute, including single-symbol
        primitives.  Primitives are seen equally often for all items, so
        they inflate absolute scores without adding discriminative power.
        If False — only non-primitive units (chunks of length ≥ 2) contribute.
        This isolates the learning signal and typically produces smaller but
        more discriminative scores.

    Example (include_primitives=True):
        triplet='ABC', PS has 'A'(w=1), 'B'(w=1), 'C'(w=1),
        'AB'(w=3.2), 'BC'(w=1.8), 'ABC'(w=1.1) → score = 9.1

    Example (include_primitives=False):
        same PS → score = 3.2 + 1.8 + 1.1 = 6.1
    """
    score = 0.0
    for i, (unit, weight) in enumerate(zip(ps.units, ps.weights)):
        if weight < ps.thresh:
            continue
        if not include_primitives and i < ps.n_prim:
            continue
        if unit in encoded_triplet:
            score += weight
    return score


def run_recognition(ps_list: list, trials: list, mapping: dict) -> list:
    """
    Simulate a 2AFC recognition task over multiple PS instances (one per
    simulation run) and return per-trial results.

    Parameters
    ----------
    ps_list : list of PerceptualStore
        One PS per simulation run (so we can average model choices).
    trials : list of dict
        Each dict has keys:
            'target'    : list of int/str — the learned triplet (3 positions)
            'foil'      : list of int/str — the foil triplet (3 positions)
            'foil_type' : str             — 'part-word' or 'non-word'
    mapping : dict
        {original_value: character} from encode_positions().

    Returns
    -------
    list of dict — one per trial, with added keys:
        'target_score'    : mean familiarity score for the target
        'foil_score'      : mean familiarity score for the foil
        'model_correct'   : proportion of runs where model chose target
        'target_encoded'  : encoded string
        'foil_encoded'    : encoded string
    """
    results = []
    for trial in trials:
        # Encode triplets using the same mapping as the training sequence
        try:
            t_enc = "".join(mapping[p] for p in trial["target"])
            f_enc = "".join(mapping[p] for p in trial["foil"])
        except KeyError as e:
            raise ValueError(
                f"Position {e} not found in training data mapping. "
                f"Make sure test positions match training positions."
            )

        # Compute both scoring modes for every simulation run
        t_all, f_all, correct_all   = [], [], []   # with primitives
        t_np,  f_np,  correct_np    = [], [], []   # without primitives

        for ps in ps_list:
            ts_all = familiarity_score(ps, t_enc, include_primitives=True)
            fs_all = familiarity_score(ps, f_enc, include_primitives=True)
            ts_np  = familiarity_score(ps, t_enc, include_primitives=False)
            fs_np  = familiarity_score(ps, f_enc, include_primitives=False)

            t_all.append(ts_all); f_all.append(fs_all)
            t_np.append(ts_np);   f_np.append(fs_np)
            correct_all.append(1 if ts_all > fs_all else 0)
            correct_np.append(1  if ts_np  > fs_np  else 0)

        results.append({
            **trial,
            "target_encoded"    : t_enc,
            "foil_encoded"      : f_enc,
            # with primitives
            "target_score"      : np.mean(t_all),
            "foil_score"        : np.mean(f_all),
            "model_correct"     : np.mean(correct_all),
            # without primitives
            "target_score_np"   : np.mean(t_np),
            "foil_score_np"     : np.mean(f_np),
            "model_correct_np"  : np.mean(correct_np),
        })
    return results


def run_simulations_keep_ps(blocks, primitives, thresh, forg, interf,
                             n_sim, progress_cb=None):
    """
    Like run_simulations() but also returns all individual PS instances so
    they can be reused for recognition scoring.
    """
    agg, all_logs, ps_list = {}, [], []

    for i in range(n_sim):
        ps, log = run_parser_on_blocks(blocks, primitives, thresh, forg, interf)
        ps_list.append(ps)
        all_logs.append(log)
        for j in range(ps.n_prim, len(ps.units)):
            u, w = ps.units[j], ps.weights[j]
            agg.setdefault(u, []).append(w)
        if progress_cb:
            progress_cb(i + 1, n_sim)

    avg        = {u: sum(ws) / n_sim for u, ws in agg.items()}
    avg_sorted = sorted(avg.items(), key=lambda x: -x[1])
    max_len    = max(len(l) for l in all_logs)
    padded     = [l + [l[-1]] * (max_len - len(l)) for l in all_logs]
    mean_log   = np.mean(padded, axis=0)

    return avg_sorted, mean_log, ps.n_prim, ps_list


# ============================================================
# 3b. PARAMETER SEARCH ENGINE  (no GUI — can be used from a script)
# ============================================================
# Idea: run many PARSER configurations (grid over forgetting / interference /
# threshold) and, for each one, measure how well its 2AFC predictions match
# the HUMAN accuracies. The expensive part (the simulations) is done once
# per configuration; what we keep is, for every simulation and every test
# trial, the difference
#       d = familiarity(target) - familiarity(foil)
# computed both with and without the primitives. Everything else — the
# choice rule (tau), the metrics, the ranking — is computed afterwards from
# these differences, so changing tau or the ranking never requires new
# simulations.
#
# Choice rule: humans are noisy, the model is not. A hard rule ("pick the
# larger score") makes PARSER ~100% correct as soon as the target is a unit
# of the perceptual store, which can never match 65-75% human accuracy. So
# the model's probability of choosing the target is
#       P(target) = 1 / (1 + exp(-d / tau))          (tau > 0)
# and tau = 0 means the hard rule. tau is a FREE parameter of the
# comparison (not of PARSER itself): report it if you use it. d is on the
# scale of the unit weights (often tens), so useful tau values are much
# larger than for a network whose outputs lie between 0 and 1.
#
# Alternative choice rule without any free parameter: Luce's rule (used by
# Frank et al., 2010 with this kind of model),
#       P(target) = s_target / (s_target + s_foil)
# computed on the two familiarity scores themselves (not on their
# difference). It only depends on the RATIO of the scores, so it needs no
# tau. In the search it is the special value LUCE of the tau list.
#
# Second (optional) criterion: at the end of training, the transitions of a
# group A should be stronger than those of a group B (humans: faster
# responses on A). PARSER has no "prediction" of the next item, so the
# strength of a transition is read from the perceptual store, in two ways
# that can give OPPOSITE answers — see transition_strengths().

def read_table(path):
    """Read .xlsx/.xls or .csv. For CSV the separator is detected (',' ';' tab)
    and decimal commas ("0,725", as exported by French/Belgian Excel) are
    converted to numbers."""
    if not path.lower().endswith(".csv"):
        return pd.read_excel(path)
    try:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            conv = pd.to_numeric(df[c].astype(str).str.strip().str.replace(",", ".", regex=False),
                                 errors="coerce")
            if conv.notna().sum() == df[c].notna().sum():
                df[c] = conv
    return df


def parse_values(text, cast=float):
    """
    Parse a list/range of values typed by the user:
        '5, 10, 20'        -> [5, 10, 20]
        '0.1:0.5:0.1'      -> [0.1, 0.2, 0.3, 0.4, 0.5]   (inclusive)
        '0, 0.1:0.3:0.1'   -> [0, 0.1, 0.2, 0.3]           (mixes allowed)
    """
    vals = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            bits = [b.strip() for b in part.split(":")]
            if len(bits) != 3:
                raise ValueError(f"'{part}': a range must be start:stop:step")
            lo, hi, step = (float(b) for b in bits)
            if step <= 0:
                raise ValueError(f"'{part}': step must be > 0")
            n = int(np.floor((hi - lo) / step + 1e-9)) + 1
            vals.extend(lo + i * step for i in range(max(n, 0)))
        else:
            vals.append(float(part))
    if not vals:
        raise ValueError("no value given")
    vals = sorted(set(round(v, 10) for v in vals))
    if cast is int:
        vals = sorted(set(int(round(v)) for v in vals))
    return vals


LUCE = -1.0      # value of "tau" that stands for Luce's rule (no parameter)


def tau_label(tau):
    """Text for a tau value of the search: 'Luce' or a number."""
    return "Luce" if tau < 0 else f"{tau:g}"


def luce_probability(s_target, s_foil):
    """
    Mean over simulations of s_t / (s_t + s_f); both scores 0 -> 0.5.
    s_target, s_foil : (n_sims, n_trials) familiarity scores.
    """
    tot = s_target + s_foil
    p = np.divide(s_target, tot, out=np.full(tot.shape, 0.5), where=tot > 0)
    return p.mean(axis=0)


def build_grid(forg_vals, interf_vals, thresh_vals):
    """Cartesian product of the PARSER parameters -> list of config dicts."""
    return [dict(forg=a, interf=b, thresh=c)
            for a, b, c in itertools.product(forg_vals, interf_vals, thresh_vals)]


def transition_strengths(units, weights, thresh, pairs, n_groups=2):
    """
    Strength of the watched transitions in one state of the perceptual store.
    pairs : {(first_token, second_token): group_index}

    Returns an (n_groups x 2) array — for each group, the mean over its
    transitions of two different readings:
      [g, 0]  "all units"  : summed weight of every unit that CONTAINS the
              transition (the pair itself, the triplet it belongs to, any
              longer chunk). A transition inside a strong triplet is strong.
      [g, 1]  "pair unit"  : weight of the two-item unit alone. A transition
              that has been absorbed into a triplet unit then looks weak,
              because the pair no longer exists as a unit of its own.
    As in familiarity_score(), only units at or above the perception
    threshold count.
    """
    sums = np.zeros((n_groups, 2))
    n = np.zeros(n_groups)
    for (a, b), g in pairs.items():
        bigram = a + b
        total = pair = 0.0
        for u, w in zip(units, weights):
            if w >= thresh and bigram in u:
                total += w
                if u == bigram:
                    pair = w
        sums[g, 0] += total
        sums[g, 1] += pair
        n[g] += 1
    return sums / n[:, None]


def _train_and_score(job):
    """
    Worker (top-level so it can be sent to other processes).
    Run `n_sims` simulations with the given configuration and return
    (cfg, diffs, trans):
      diffs : {True: array, False: array} — (n_sims x n_trials)
              target-minus-foil familiarity, with / without primitives;
      trans : (n_sims x 2 x 2) strength of the transitions of groups A and B
              (two readings each, see transition_strengths) at the end of the
              measured blocks, or None when the job carries no transition
              criterion (7th element of the job, see build_transition_spec).
    The random draws depend only on (seed, simulation index), so every
    configuration sees the same sequence of attention-window sizes —
    differences between configurations are then not drowned in noise.
    """
    cfg, blocks, primitives, trial_pairs, n_sims, seed = job[:6]
    watch = job[6] if len(job) > 6 else None
    shape = (n_sims, len(trial_pairs))
    diffs = {True: np.zeros(shape), False: np.zeros(shape)}
    # raw scores, kept for Luce's rule: ("t", prim) target, ("f", prim) foil
    for prim in (True, False):
        diffs[("t", prim)], diffs[("f", prim)] = np.zeros(shape), np.zeros(shape)
    trans = np.zeros((n_sims, 2, 2)) if watch else None
    for s in range(n_sims):
        snaps = []

        def on_block_end(b, ps):
            if b in watch["blocks"]:
                snaps.append(transition_strengths(
                    ps.units, ps.weights, ps.thresh, watch["pairs"]))

        ps, _ = run_parser_on_blocks(
            blocks, primitives, cfg["thresh"], cfg["forg"], cfg["interf"],
            rng=random.Random(seed + s),
            on_block_end=on_block_end if watch else None)
        if watch:
            trans[s] = np.mean(snaps, axis=0)
        for k, (t_enc, f_enc) in enumerate(trial_pairs):
            for prim in (True, False):
                st = familiarity_score(ps, t_enc, prim)
                sf = familiarity_score(ps, f_enc, prim)
                diffs[prim][s, k] = st - sf
                diffs[("t", prim)][s, k], diffs[("f", prim)][s, k] = st, sf
    return cfg, diffs, trans


def run_search(jobs, workers=1, cancel=None, progress_cb=None):
    """
    Run all jobs, in parallel when workers > 1 (separate processes, started
    with 'spawn' so it behaves the same on Windows / macOS / Linux and never
    forks a process that holds a Tk window). If the process pool cannot be
    used, falls back to running sequentially.

    cancel      : threading.Event — when set, stops within a fraction of a
                  second, ends the worker processes (unfinished jobs are
                  dropped) and returns what is done.
    progress_cb : callable(done, total)
    Returns a list of (cfg, diffs, trans) for the jobs that finished.
    """
    results, total = {}, len(jobs)

    def report():
        if progress_cb:
            progress_cb(len(results), total)

    if workers > 1 and total > 1:
        ex, futs = None, {}
        try:
            ex = ProcessPoolExecutor(max_workers=min(workers, total),
                                     mp_context=mp.get_context("spawn"))
            futs = {ex.submit(_train_and_score, job): i
                    for i, job in enumerate(jobs)}
            pending = set(futs)
            while pending:
                # short timeout so that a cancel is noticed straight away
                done, pending = wait(pending, timeout=0.2,
                                     return_when=FIRST_COMPLETED)
                for fut in done:
                    results[futs[fut]] = fut.result()
                    report()
                if cancel is not None and cancel.is_set():
                    break
        except Exception:
            # Pool unavailable or broken: the sequential loop below finishes
            # the remaining jobs (and re-raises if a job itself is faulty).
            pass
        finally:
            if ex is not None:
                # Stopped early (cancel or error): end the workers now.
                # Otherwise they would finish their current job in the
                # background and keep the program alive after its window
                # is closed.
                unfinished = any(not f.done() for f in futs)
                procs = (list((getattr(ex, "_processes", None) or {}).values())
                         if unfinished else [])
                ex.shutdown(wait=False, cancel_futures=True)
                for proc in procs:
                    try:
                        proc.terminate()
                    except Exception:
                        pass

    for i, job in enumerate(jobs):
        if i in results:
            continue
        if cancel is not None and cancel.is_set():
            break
        results[i] = _train_and_score(job)
        report()

    return [results[i] for i in sorted(results)]


def fmt_duration(sec):
    """Human-readable duration: '45 s', '12 min', '2.3 h'."""
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.0f} min"
    return f"{sec / 3600:.1f} h"


def choice_probability(diffs, tau):
    """
    diffs : (n_sims, n_trials) target-minus-foil scores.
    Returns the mean (over simulations) probability of choosing the target.
    tau <= 0 -> hard choice (ties count 0.5); tau > 0 -> logistic choice.
    """
    if tau <= 0:
        p = (diffs > 0).astype(float) + 0.5 * (diffs == 0)
    else:
        p = 1.0 / (1.0 + np.exp(-np.clip(diffs / tau, -50, 50)))
    return p.mean(axis=0)


def fit_metrics(pred, human):
    """RMSE, Pearson r (NaN if undefined) and mean bias of pred vs human."""
    pred, human = np.asarray(pred, float), np.asarray(human, float)
    rmse = float(np.sqrt(np.mean((pred - human) ** 2)))
    if len(human) >= 3 and pred.std() > 1e-12 and human.std() > 1e-12:
        r = float(np.corrcoef(pred, human)[0, 1])
    else:
        r = float("nan")
    return rmse, r, float(pred.mean() - human.mean())


def build_search_problem(human_df, trials_from_tab, mapping, parse_fn):
    """
    Turn the human data into something the engine can score against.

    human_df must contain `human_acc` (proportion correct, 0-1 or 0-100) and
    EITHER
      - `target` and `foil` columns  -> comparison trial by trial; or
      - `foil_type` only             -> comparison per condition, the model
                                        being scored on the target/foil pairs
                                        of the Recognition tab (trials_from_tab).

    Returns dict(mode, trial_pairs, unit_id, human, unit_labels).
    """
    cols = set(human_df.columns)
    if "human_acc" not in cols:
        raise ValueError("The human data file needs a 'human_acc' column "
                         f"(proportion correct). Found: {list(human_df.columns)}")

    acc = pd.to_numeric(human_df["human_acc"], errors="coerce")
    if acc.dropna().empty:
        raise ValueError("'human_acc' contains no numeric value.")
    if acc.max() > 1.0:          # given in percent
        acc = acc / 100.0
    df = human_df.assign(_acc=acc).dropna(subset=["_acc"])

    def encode(seq_text, what, row_no):
        seq = parse_fn(str(seq_text))
        if len(seq) < 2:
            raise ValueError(f"Row {row_no}: {what} '{seq_text}' needs at least 2 positions.")
        try:
            return "".join(mapping[p] for p in seq)
        except KeyError as e:
            raise ValueError(f"Row {row_no}: position {e} ({what}) does not "
                             "appear in the training data.")

    if {"target", "foil"} <= cols:
        pairs, labels = [], []
        for n, (_, row) in enumerate(df.iterrows(), start=1):
            pairs.append((encode(row["target"], "target", n),
                          encode(row["foil"], "foil", n)))
            labels.append(f"{row['target']} vs {row['foil']}")
        return dict(mode="trial", trial_pairs=pairs,
                    unit_id=np.arange(len(pairs)),
                    human=df["_acc"].to_numpy(float), unit_labels=labels)

    if "foil_type" in cols:
        if not trials_from_tab:
            raise ValueError(
                "The human file only gives accuracy per foil_type, so the "
                "model needs the target/foil pairs: load or type them in the "
                "'Recognition (2AFC)' tab first.")
        by_type = df.groupby(df["foil_type"].astype(str).str.strip())["_acc"].mean()
        conditions = sorted(by_type.index)
        pairs, unit_id = [], []
        for t in trials_from_tab:
            ft = str(t["foil_type"]).strip()
            if ft not in by_type.index:
                continue
            pairs.append(("".join(mapping[p] for p in t["target"]),
                          "".join(mapping[p] for p in t["foil"])))
            unit_id.append(conditions.index(ft))
        missing = [c for c in conditions if c not in set(
            conditions[i] for i in unit_id)]
        if missing:
            raise ValueError(
                f"No Recognition-tab trial has foil_type {missing}. "
                "foil_type names must match between the two.")
        return dict(mode="condition", trial_pairs=pairs,
                    unit_id=np.array(unit_id),
                    human=np.array([by_type[c] for c in conditions]),
                    unit_labels=conditions)

    raise ValueError("The human data file needs either 'target' + 'foil' "
                     "columns (trial by trial) or a 'foil_type' column "
                     "(per condition).")


def parse_transition_list(text, mapping, parse_fn, what="transitions"):
    """
    '11-5, 12-3' -> [('k', 'e'), ('l', 'c')] (encoded like the training data).
    Items are separated by commas; inside an item the positions are separated
    by '-' or spaces. An item with three or more positions ('8-10-1') stands
    for each of its consecutive transitions (8->10 and 10->1).
    """
    out = []
    for item in [x.strip() for x in re.split(r"[,;\n]+", text) if x.strip()]:
        seq = parse_fn(re.sub(r"[\s>→]+", "-", item))
        if len(seq) < 2:
            raise ValueError(f"{what}: '{item}' needs at least 2 positions "
                             "(e.g. 11-5).")
        try:
            enc = [mapping[p] for p in seq]
        except KeyError as e:
            raise ValueError(f"{what}: position {e} in '{item}' does not "
                             "appear in the training data.")
        for a, b in zip(enc[:-1], enc[1:]):
            if (a, b) not in out:
                out.append((a, b))
    return out


def parse_block_window(text, block_ids):
    """
    Blocks on which the transition criterion is measured -> block indices.
    'last' (default) = the last block, 'all' = the whole training, otherwise
    the block numbers as they appear in the block column: '9', '8, 9', '5:9'.
    block_ids : the block identifiers in training order (empty when the
    training file is used as a single block).
    """
    n = max(1, len(block_ids))
    t = text.strip().lower()
    if t in ("", "last"):
        return [n - 1]
    if t == "all":
        return list(range(n))
    if not block_ids:
        raise ValueError("Blocks to measure: the training data has no block "
                         "column, so only 'last' or 'all' can be used.")

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    idx = set()
    for part in [x.strip() for x in t.split(",") if x.strip()]:
        if ":" in part:
            lo, hi = (num(x) for x in part.split(":", 1))
            if lo is None or hi is None or lo > hi:
                raise ValueError(f"Blocks to measure: cannot read '{part}' "
                                 "(use first:last, e.g. 5:9).")
            found = [i for i, b in enumerate(block_ids)
                     if num(b) is not None and lo <= num(b) <= hi]
        else:
            found = [i for i, b in enumerate(block_ids)
                     if str(b).strip().lower() == part
                     or (num(b) is not None and num(b) == num(part))]
        if not found:
            raise ValueError(f"Blocks to measure: no block '{part}' in the "
                             f"training data (blocks: {list(block_ids)}).")
        idx.update(found)
    return sorted(idx)


def build_transition_spec(text_a, text_b, window_text, mapping, parse_fn,
                          blocks, block_ids=()):
    """
    Second criterion of the search: at the end of training, the transitions
    of group A should be STRONGER in the perceptual store than those of
    group B (humans: faster response times on A than on B).

    The store is read at the end of each measured block ('last' = the end of
    training) and the readings are averaged.

    Returns None when both lists are empty (criterion switched off), else
    dict(pairs, blocks, n_groups, window_label, label_a, label_b), which is
    what _train_and_score expects as `watch`.
    """
    text_a, text_b = text_a.strip(), text_b.strip()
    if not text_a and not text_b:
        return None
    if not text_a or not text_b:
        raise ValueError("Transition criterion: fill in both groups of "
                         "transitions, or leave both empty to switch it off.")
    group_a = parse_transition_list(text_a, mapping, parse_fn, "Group A")
    group_b = parse_transition_list(text_b, mapping, parse_fn, "Group B")
    back = {v: k for k, v in mapping.items()}
    name = lambda ab: f"{back[ab[0]]}-{back[ab[1]]}"
    both = [name(x) for x in group_a if x in group_b]
    if both:
        raise ValueError(f"Transition criterion: {', '.join(both)} is in both "
                         "groups.")
    for label, group in (("A", group_a), ("B", group_b)):
        if not any(a + b in block for a, b in group for block in blocks):
            raise ValueError(
                f"Transition criterion: none of the group {label} transitions "
                f"({', '.join(name(x) for x in group)}) ever occurs in the "
                "training data.")

    block_ids = list(block_ids)
    idx = parse_block_window(window_text, block_ids)
    if len(blocks) == 1 or not block_ids:
        idx, window_label = [0], "the end of training"
    elif idx == [len(blocks) - 1]:
        window_label = f"the end of training (block {block_ids[-1]})"
    elif len(idx) == 1:
        window_label = f"the end of block {block_ids[idx[0]]}"
    else:
        window_label = ("the end of blocks "
                        + ", ".join(str(block_ids[i]) for i in idx)
                        + " (average)")
    return dict(pairs={**{x: 0 for x in group_a}, **{x: 1 for x in group_b}},
                blocks=idx, n_groups=2, window_label=window_label,
                label_a=", ".join(name(x) for x in group_a),
                label_b=", ".join(name(x) for x in group_b))


def transition_summary(trans):
    """
    trans : (n_sims x 2) end-of-training strength of groups A and B.
    Returns dict(trans_a, trans_b, trans_diff, trans_share, trans_state):
      trans_diff  = mean over simulations of (A - B);
      trans_share = proportion of simulations with A > B;
      trans_state = +1 if A > B reliably across simulations, -1 if A < B
                    reliably, 0 if the simulations disagree (|t| < 2). With a
                    single simulation the sign alone decides.
    """
    trans = np.asarray(trans, float)
    trans = trans[~np.isnan(trans).any(axis=1)]
    if len(trans) == 0:
        return dict(trans_a=np.nan, trans_b=np.nan, trans_diff=np.nan,
                    trans_share=np.nan, trans_state=0)
    d = trans[:, 0] - trans[:, 1]
    diff = float(d.mean())
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    reliable = sd == 0 or abs(diff) / (sd / np.sqrt(len(d))) > 2
    state = int(np.sign(diff)) if (reliable and diff != 0) else 0
    return dict(trans_a=float(trans[:, 0].mean()), trans_b=float(trans[:, 1].mean()),
                trans_diff=diff, trans_share=float((d > 0).mean()),
                trans_state=state)


def assemble_rows(results, taus, problem, prims=(True, False), measure=0):
    """
    One row per (configuration, scoring mode, tau). A tau equal to LUCE
    gives the rows of Luce's rule (tau_label shows it as 'Luce').: parameters + fit to the
    human data, plus the transition criterion when the search measured it.

    prims   : which familiarity scores to include (True = with primitives).
    measure : reading of the transition strength USED FOR THE CRITERION,
              0 = all units containing the transition, 1 = the pair unit
              only -> keys trans_a, trans_b, trans_diff, trans_share,
              trans_state. Both readings are always reported as well, under
              all_* and pair_* (same five endings). They depend on the
              configuration only, so they are the same for every tau.
    """
    unit_id, human = problem["unit_id"], problem["human"]
    n_units = len(human)
    counts = np.bincount(unit_id, minlength=n_units)
    rows = []
    for cfg, diffs, trans in results:
        extra = {}
        if trans is not None:
            for i, name in enumerate(("all", "pair")):
                summ = transition_summary(trans[:, :, i])
                extra.update({f"{name}_{k[6:]}": v for k, v in summ.items()})
            extra.update(transition_summary(trans[:, :, measure]))
        for prim in prims:
            for tau in taus:
                if tau < 0:
                    p = luce_probability(diffs[("t", prim)], diffs[("f", prim)])
                else:
                    p = choice_probability(diffs[prim], tau)
                pred = np.bincount(unit_id, weights=p, minlength=n_units) / counts
                rmse, r, bias = fit_metrics(pred, human)
                rows.append({**cfg, "prim": prim, "tau": tau, "rmse": rmse,
                             "r": r, "bias": bias, "pred": pred.tolist(),
                             **extra})
    return rows


def rank_rows(rows, criterion="rmse", transitions_first=False):
    """
    Best first. 'rmse' ascending; 'r' descending (undefined r last).
    transitions_first : models that reproduce the transition criterion
    (A > B) come before all the others, each part ranked as above.
    """
    def lead(x):
        return 0 if (not transitions_first or x.get("trans_state") == 1) else 1

    if criterion == "r":
        return sorted(rows, key=lambda x: (lead(x), np.isnan(x["r"]), -x["r"]
                                           if not np.isnan(x["r"]) else 0,
                                           x["rmse"]))
    return sorted(rows, key=lambda x: (lead(x), x["rmse"]))


# ============================================================
# 4. GRAPHICAL USER INTERFACE
# ============================================================

PURPLE   = "#534AB7"
PURPLE_L = "#EEEDFE"
GRAY_BG  = "#F5F5F3"
GRAY_BD  = "#DDDDD8"
WHITE    = "#FFFFFF"
TEXT     = "#1A1A1A"
MUTED    = "#6B6B68"
GREEN    = "#27500A"
RED      = "#7A1A1A"


class App(tk.Tk):

    # the two readings of a transition's strength (see transition_strengths)
    TRANS_MEASURES = ["all units that contain the transition",
                      "the pair unit only"]

    def __init__(self):
        super().__init__()
        self.title("PARSER — Perruchet & Vinter (1998)")
        self.configure(bg=GRAY_BG)
        self.resizable(True, True)
        self.minsize(950, 660)

        # Application state
        self.df         = None
        self.blocks     = []
        self.block_ids  = []    # block identifiers, in training order
        self.primitives = ""
        self.mapping    = {}
        self.results    = None
        self.ps_list    = []    # individual PS per simulation run

        # Parameter-search state
        self._human_df       = None   # human accuracies loaded by the user
        self.search_results  = []     # raw output of the search, per configuration
        self.search_taus     = []
        self.search_prims    = []
        self.search_rows     = []     # one row per (configuration, score, tau)
        self.search_problem  = None   # trial pairs / human vector used
        self.search_watch    = None   # transition criterion of the last search
        self._search_running = False
        self._search_cancel  = threading.Event()

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self):
        """Closing the window also stops a running parameter search (and its
        worker processes), so nothing keeps computing in the background."""
        self._search_cancel.set()
        self.destroy()

    # ----------------------------------------------------------
    # UI construction
    # ----------------------------------------------------------

    def _build_ui(self):
        top = tk.Frame(self, bg=WHITE, pady=12, padx=20)
        top.pack(fill="x")
        tk.Label(top, text="PARSER model", font=("Helvetica", 18, "bold"),
                 bg=WHITE, fg=TEXT).pack(side="left")
        tk.Label(top, text="  Perruchet & Vinter (1998)",
                 font=("Helvetica", 12), bg=WHITE, fg=MUTED).pack(side="left")
        tk.Frame(self, height=1, bg=GRAY_BD).pack(fill="x")

        body = tk.Frame(self, bg=GRAY_BG)
        body.pack(fill="both", expand=True, padx=20, pady=16)

        left_outer = tk.Frame(body, bg=GRAY_BG, width=340)
        left_outer.pack(side="left", fill="y", padx=(0, 16))
        left_outer.pack_propagate(False)

        self.left_frame = self._scrollable(left_outer, bg=GRAY_BG, canvas_width=320)

        right = tk.Frame(body, bg=GRAY_BG)
        right.pack(side="left", fill="both", expand=True)

        self._build_left(self.left_frame)
        self._build_right(right)

    def _scrollable(self, parent, bg=None, canvas_width=None):
        """
        Wrap `parent`'s content in a vertically scrollable area (canvas +
        scrollbar), with mouse-wheel scrolling active only while the
        pointer is over this particular canvas (so several scrollable
        panels — e.g. the left sidebar and the Parameter search tab — don't
        fight over the wheel event). Returns the inner frame to pack
        children into.
        """
        bg = bg or GRAY_BG
        kwargs = {"width": canvas_width} if canvas_width else {}
        canvas = tk.Canvas(parent, bg=bg, highlightthickness=0, **kwargs)
        sb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=bg)
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(win_id, width=canvas.winfo_width())

        inner.bind("<Configure>", _on_configure)
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfig(win_id, width=canvas.winfo_width()))

        def _wheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        return inner

    def _section(self, parent, title):
        tk.Label(parent, text=title.upper(),
                 font=("Helvetica", 10, "bold"),
                 bg=GRAY_BG, fg=MUTED).pack(anchor="w", pady=(12, 4))

    def _card(self, parent):
        f = tk.Frame(parent, bg=WHITE, relief="flat", bd=0,
                     highlightbackground=GRAY_BD, highlightthickness=1)
        f.pack(fill="x", pady=(0, 8))
        inner = tk.Frame(f, bg=WHITE, padx=14, pady=12)
        inner.pack(fill="x")
        return inner

    def _build_left(self, parent):

        # ── 1. File ───────────────────────────────────────────
        self._section(parent, "1. File")
        c = self._card(parent)
        self.file_label = tk.Label(c, text="No file loaded",
                                   font=("Helvetica", 11), bg=WHITE, fg=MUTED,
                                   wraplength=270, justify="left")
        self.file_label.pack(anchor="w", pady=(0, 8))
        tk.Button(c, text="📂  Open Excel / CSV file",
                  font=("Helvetica", 11), bg=GRAY_BG, fg=TEXT,
                  relief="flat", bd=0, cursor="hand2",
                  highlightbackground=GRAY_BD, highlightthickness=1,
                  padx=10, pady=6,
                  command=self._open_file).pack(fill="x")

        # ── 2. Columns ────────────────────────────────────────
        self._section(parent, "2. Columns")
        c2 = self._card(parent)
        tk.Label(c2, text="Sequence column:", font=("Helvetica", 11),
                 bg=WHITE, fg=MUTED).pack(anchor="w")
        self.col_var = tk.StringVar(value="stim_pos")
        tk.Entry(c2, textvariable=self.col_var, font=("Helvetica", 12),
                 relief="flat", bg=GRAY_BG, fg=TEXT, bd=0,
                 highlightbackground=GRAY_BD, highlightthickness=1
                 ).pack(fill="x", pady=(4, 10))

        block_row = tk.Frame(c2, bg=WHITE)
        block_row.pack(fill="x", pady=(0, 6))
        self.use_blocks_var = tk.BooleanVar(value=False)
        tk.Checkbutton(block_row, text="Block column:",
                       variable=self.use_blocks_var,
                       font=("Helvetica", 11), bg=WHITE, fg=TEXT,
                       activebackground=WHITE,
                       command=self._toggle_block_entry).pack(side="left")
        self.block_var = tk.StringVar(value="block")
        self.block_entry = tk.Entry(
            block_row, textvariable=self.block_var,
            font=("Helvetica", 12), relief="flat",
            bg=GRAY_BG, fg=TEXT, bd=0, width=10,
            highlightbackground=GRAY_BD, highlightthickness=1,
            state="disabled")
        self.block_entry.pack(side="right")

        tk.Button(c2, text="Validate", font=("Helvetica", 11),
                  bg=GRAY_BG, fg=TEXT, relief="flat", bd=0, cursor="hand2",
                  highlightbackground=GRAY_BD, highlightthickness=1,
                  padx=10, pady=6,
                  command=self._validate_columns).pack(fill="x")
        self.seq_info = tk.Label(c2, text="", font=("Helvetica", 10),
                                 bg=WHITE, fg=MUTED, wraplength=270,
                                 justify="left")
        self.seq_info.pack(anchor="w", pady=(6, 0))

        # ── 3. Parameters ─────────────────────────────────────
        self._section(parent, "3. Parameters")
        c3 = self._card(parent)
        self.params = {}
        specs = [
            ("Forgetting (forg)",    "forg",   0.05,  0.0, 0.30, 0.005, 3),
            ("Interference (interf)","interf", 0.005, 0.0, 0.05, 0.001, 3),
            ("Threshold (thresh)",   "thresh", 1.0,   0.1, 3.0,  0.1,   1),
            ("Simulations (n_sim)",  "n_sim",  1,     1,   50,   1,     0),
        ]
        for label, key, default, lo, hi, step, dec in specs:
            row = tk.Frame(c3, bg=WHITE)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=label, font=("Helvetica", 11),
                     bg=WHITE, fg=TEXT, anchor="w").pack(anchor="w")
            ctrl_row = tk.Frame(row, bg=WHITE)
            ctrl_row.pack(fill="x")
            var = tk.DoubleVar(value=default)
            self.params[key] = var
            tk.Spinbox(ctrl_row, from_=lo, to=hi, increment=step,
                       textvariable=var, format=f"%.{dec}f",
                       font=("Courier", 11), width=8, relief="flat",
                       bg=GRAY_BG, fg=PURPLE, bd=0,
                       highlightbackground=GRAY_BD, highlightthickness=1,
                       justify="center").pack(side="left", padx=(0, 8))
            tk.Scale(ctrl_row, variable=var, from_=lo, to=hi,
                     resolution=step, orient="horizontal",
                     bg=WHITE, fg=TEXT, troughcolor=PURPLE_L,
                     activebackground=PURPLE, highlightthickness=0,
                     bd=0, showvalue=False, length=150
                     ).pack(side="left", fill="x", expand=True)

        seed_row = tk.Frame(c3, bg=WHITE)
        seed_row.pack(fill="x", pady=(8, 0))
        tk.Label(seed_row, text="Random seed (blank = random)",
                 font=("Helvetica", 11), bg=WHITE, fg=TEXT,
                 anchor="w").pack(anchor="w")
        self.seed_var = tk.StringVar(value="")
        tk.Entry(seed_row, textvariable=self.seed_var,
                 font=("Courier", 11), width=10, relief="flat",
                 bg=GRAY_BG, fg=TEXT, bd=0,
                 highlightbackground=GRAY_BD, highlightthickness=1
                 ).pack(anchor="w", pady=(4, 0))

        # ── Run button ────────────────────────────────────────
        self._section(parent, "")
        self.run_btn = tk.Button(
            parent, text="▶  Run simulation",
            font=("Helvetica", 13, "bold"),
            bg=PURPLE, fg=WHITE, relief="flat", bd=0, cursor="hand2",
            padx=12, pady=10,
            activebackground="#3C3489", activeforeground=WHITE,
            command=self._run)
        self.run_btn.pack(fill="x")

        self.progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(parent, variable=self.progress_var,
                        maximum=100).pack(fill="x", pady=(6, 0))
        self.status_lbl = tk.Label(parent, text="", font=("Helvetica", 10),
                                   bg=GRAY_BG, fg=MUTED)
        self.status_lbl.pack(anchor="w", pady=(2, 0))

    def _build_right(self, parent):
        style = ttk.Style()
        style.configure("TNotebook", background=GRAY_BG)
        style.configure("TNotebook.Tab", font=("Helvetica", 11), padding=[12, 5])

        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True)
        self.nb = nb

        self.tab_ps   = tk.Frame(nb, bg=WHITE)
        self.tab_evo  = tk.Frame(nb, bg=WHITE)
        self.tab_tbl  = tk.Frame(nb, bg=WHITE)
        self.tab_recog = tk.Frame(nb, bg=WHITE)
        self.tab_search = tk.Frame(nb, bg=WHITE)

        nb.add(self.tab_ps,    text="Perceptual Store")
        nb.add(self.tab_evo,   text="Evolution")
        nb.add(self.tab_tbl,   text="Table")
        nb.add(self.tab_recog, text="Recognition (2AFC)")
        nb.add(self.tab_search, text="Parameter search")

        for t in (self.tab_ps, self.tab_evo, self.tab_tbl):
            self._placeholder(t)

        self._build_recognition_tab(self.tab_recog)
        self._build_search_tab(self.tab_search)

    def _placeholder(self, tab):
        for w in tab.winfo_children():
            w.destroy()
        tk.Label(tab, text="Run a simulation to see results.",
                 font=("Helvetica", 12), bg=WHITE, fg=MUTED).pack(expand=True)

    # ----------------------------------------------------------
    # Recognition tab layout
    # ----------------------------------------------------------

    def _build_recognition_tab(self, parent):
        """
        The Recognition tab has two ways to enter test pairs:
          A) Load a CSV/Excel file with columns: target, foil, foil_type
          B) Manually type pairs into a table (up to 20 rows)
        After clicking 'Run recognition', results appear below.
        """
        # Split into top (input) and bottom (results)
        top_frame = tk.Frame(parent, bg=WHITE)
        top_frame.pack(fill="x", padx=16, pady=12)

        tk.Label(top_frame, text="2AFC Recognition Test",
                 font=("Helvetica", 13, "bold"), bg=WHITE, fg=TEXT
                 ).pack(anchor="w")
        tk.Label(top_frame,
                 text="Enter target/foil pairs (positions separated by dashes, e.g. 7-11-5).\n"
                      "Foil type: 'part-word' or 'non-word'.",
                 font=("Helvetica", 10), bg=WHITE, fg=MUTED, justify="left"
                 ).pack(anchor="w", pady=(2, 10))

        # ── File loader ───────────────────────────────────────
        file_card = tk.Frame(top_frame, bg=GRAY_BG,
                             highlightbackground=GRAY_BD, highlightthickness=1)
        file_card.pack(fill="x", pady=(0, 10))
        inner_fc = tk.Frame(file_card, bg=GRAY_BG, padx=12, pady=8)
        inner_fc.pack(fill="x")

        self.recog_file_lbl = tk.Label(
            inner_fc, text="No recognition file loaded",
            font=("Helvetica", 10), bg=GRAY_BG, fg=MUTED)
        self.recog_file_lbl.pack(side="left", fill="x", expand=True)
        tk.Button(inner_fc, text="📂  Load pairs from file",
                  font=("Helvetica", 10), bg=WHITE, fg=TEXT,
                  relief="flat", bd=0, cursor="hand2",
                  highlightbackground=GRAY_BD, highlightthickness=1,
                  padx=8, pady=4,
                  command=self._load_recog_file).pack(side="right")

        tk.Label(top_frame,
                 text="Expected columns: target  |  foil  |  foil_type",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED).pack(anchor="w")

        tk.Frame(top_frame, height=1, bg=GRAY_BD).pack(fill="x", pady=8)
        tk.Label(top_frame, text="— or enter pairs manually —",
                 font=("Helvetica", 10), bg=WHITE, fg=MUTED).pack(anchor="w")

        # ── Manual entry table ────────────────────────────────
        tbl_frame = tk.Frame(top_frame, bg=WHITE)
        tbl_frame.pack(fill="x", pady=(6, 0))

        headers = ["Target (e.g. 7-11-5)", "Foil (e.g. 3-1-9)", "Foil type"]
        widths  = [20, 20, 12]
        for col, (h, w) in enumerate(zip(headers, widths)):
            tk.Label(tbl_frame, text=h, font=("Helvetica", 10, "bold"),
                     bg=WHITE, fg=MUTED, width=w, anchor="w"
                     ).grid(row=0, column=col, padx=4, pady=2)

        self.manual_rows = []
        for r in range(10):   # 10 manual rows
            t_var = tk.StringVar()
            f_var = tk.StringVar()
            ft_var = tk.StringVar(value="part-word")
            self.manual_rows.append((t_var, f_var, ft_var))

            tk.Entry(tbl_frame, textvariable=t_var,
                     font=("Courier", 10), width=widths[0], relief="flat",
                     bg=GRAY_BG, fg=TEXT, bd=0,
                     highlightbackground=GRAY_BD, highlightthickness=1
                     ).grid(row=r+1, column=0, padx=4, pady=2)
            tk.Entry(tbl_frame, textvariable=f_var,
                     font=("Courier", 10), width=widths[1], relief="flat",
                     bg=GRAY_BG, fg=TEXT, bd=0,
                     highlightbackground=GRAY_BD, highlightthickness=1
                     ).grid(row=r+1, column=1, padx=4, pady=2)
            ttk.Combobox(tbl_frame, textvariable=ft_var, width=widths[2]-2,
                         values=["part-word", "non-word"], state="readonly",
                         font=("Helvetica", 10)
                         ).grid(row=r+1, column=2, padx=4, pady=2)

        # ── Run recognition button ────────────────────────────
        tk.Button(top_frame, text="🔍  Run recognition",
                  font=("Helvetica", 12, "bold"),
                  bg=PURPLE, fg=WHITE, relief="flat", bd=0, cursor="hand2",
                  padx=10, pady=8,
                  activebackground="#3C3489", activeforeground=WHITE,
                  command=self._run_recognition).pack(fill="x", pady=(12, 0))

        # ── Results area ──────────────────────────────────────
        tk.Frame(parent, height=1, bg=GRAY_BD).pack(fill="x", padx=16)

        self.recog_results_frame = tk.Frame(parent, bg=WHITE)
        self.recog_results_frame.pack(fill="both", expand=True, padx=16, pady=10)
        tk.Label(self.recog_results_frame,
                 text="Recognition results will appear here after running.",
                 font=("Helvetica", 11), bg=WHITE, fg=MUTED).pack(expand=True)

    # ----------------------------------------------------------
    # Callbacks — training
    # ----------------------------------------------------------

    def _toggle_block_entry(self):
        state = "normal" if self.use_blocks_var.get() else "disabled"
        self.block_entry.config(state=state)

    def _open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.df = read_table(path)
            name = path.split("/")[-1]
            self.file_label.config(
                text=f"✓  {name}\n{len(self.df)} rows · "
                     f"{len(self.df.columns)} columns", fg=TEXT)
            if "stim_pos" in self.df.columns:
                self.col_var.set("stim_pos")
            if "block" in self.df.columns:
                self.use_blocks_var.set(True)
                self.block_var.set("block")
                self.block_entry.config(state="normal")
            self._validate_columns(silent=True)
        except Exception as e:
            messagebox.showerror("File error", str(e))

    def _validate_columns(self, silent=False):
        if self.df is None:
            if not silent:
                messagebox.showwarning("No file", "Please load a file first.")
            return

        seq_col    = self.col_var.get().strip()
        use_blocks = self.use_blocks_var.get()
        blk_col    = self.block_var.get().strip()

        if seq_col not in self.df.columns:
            if not silent:
                messagebox.showerror(
                    "Column not found",
                    f"Column '{seq_col}' not found.\n"
                    f"Available: {list(self.df.columns)}")
            return

        if use_blocks and blk_col not in self.df.columns:
            if not silent:
                messagebox.showerror(
                    "Column not found",
                    f"Block column '{blk_col}' not found.\n"
                    f"Available: {list(self.df.columns)}")
            return

        try:
            all_positions   = self.df[seq_col].dropna().tolist()
            _, self.mapping = encode_positions(all_positions)
            self.primitives = "".join(sorted(set(self.mapping.values())))

            if use_blocks:
                block_ids   = sorted(self.df[blk_col].dropna().unique())
                self.block_ids = [b.item() if hasattr(b, "item") else b
                                  for b in block_ids]
                self.blocks = []
                for bid in block_ids:
                    sub = (self.df[self.df[blk_col] == bid][seq_col]
                           .dropna().tolist())
                    self.blocks.append("".join(self.mapping[p] for p in sub))
                block_info = f" · {len(self.blocks)} blocks"
            else:
                self.block_ids = []
                self.blocks = ["".join(self.mapping[p]
                                       for p in all_positions)]
                block_info  = " · 1 block (no boundary)"

            self.seq_info.config(
                text=f"✓  {len(all_positions)} positions · "
                     f"{len(self.primitives)} unique values{block_info}",
                fg=GREEN)
        except Exception as e:
            messagebox.showerror("Encoding error", str(e))

    def _run(self):
        if not self.blocks:
            messagebox.showwarning("Missing data",
                                   "Please load a file and validate columns first.")
            return

        seed_str = self.seed_var.get().strip()
        if seed_str:
            try:
                random.seed(int(seed_str))
            except ValueError:
                messagebox.showerror("Invalid seed", "Seed must be an integer.")
                return
        else:
            random.seed()

        try:
            forg   = float(self.params["forg"].get())
            interf = float(self.params["interf"].get())
            thresh = float(self.params["thresh"].get())
            n_sim  = int(self.params["n_sim"].get())
        except (tk.TclError, ValueError) as e:
            messagebox.showerror("Invalid parameter", str(e))
            return

        self.run_btn.config(state="disabled", text="⏳  Running…")
        self.progress_var.set(0)
        self.status_lbl.config(text="")

        def progress_cb(done, total):
            self.progress_var.set(done / total * 100)
            self.status_lbl.config(text=f"Simulation {done} / {total}")
            self.update_idletasks()

        def worker():
            try:
                avg_sorted, mean_log, n_prim, ps_list = \
                    run_simulations_keep_ps(
                        self.blocks, self.primitives,
                        thresh, forg, interf, n_sim,
                        progress_cb=progress_cb)
                self.ps_list = ps_list
                self.after(0, lambda: self._show_results(
                    (avg_sorted, mean_log, n_prim), n_sim))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Error", str(e)))
            finally:
                self.after(0, lambda: self.run_btn.config(
                    state="normal", text="▶  Run simulation"))

        threading.Thread(target=worker, daemon=True).start()

    # ----------------------------------------------------------
    # Callbacks — recognition
    # ----------------------------------------------------------

    def _load_recog_file(self):
        """Load a CSV/Excel file with columns: target, foil, foil_type."""
        path = filedialog.askopenfilename(
            filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            df = read_table(path)
            required = {"target", "foil", "foil_type"}
            if not required.issubset(df.columns):
                messagebox.showerror(
                    "Missing columns",
                    f"File must contain columns: {required}\n"
                    f"Found: {list(df.columns)}")
                return
            self._recog_df = df
            self.recog_file_lbl.config(
                text=f"✓  {path.split('/')[-1]}  ({len(df)} pairs)", fg=GREEN)
        except Exception as e:
            messagebox.showerror("File error", str(e))

    def _parse_triplet(self, s: str):
        """Parse '7-11-5' → [7, 11, 5] (ints if possible, else strings)."""
        parts = [p.strip() for p in s.split("-") if p.strip()]
        result = []
        for p in parts:
            try:
                result.append(int(p))
            except ValueError:
                result.append(p)
        return result

    def _collect_trials(self):
        """
        Collect test trials from the loaded file first, then from manual rows.
        Returns a list of {'target': [...], 'foil': [...], 'foil_type': str}.
        """
        trials = []

        # From file
        if hasattr(self, "_recog_df"):
            for _, row in self._recog_df.iterrows():
                t = self._parse_triplet(str(row["target"]))
                f = self._parse_triplet(str(row["foil"]))
                ft = str(row["foil_type"]).strip()
                if len(t) == 3 and len(f) == 3:
                    trials.append({"target": t, "foil": f, "foil_type": ft})

        # From manual rows
        for t_var, f_var, ft_var in self.manual_rows:
            t_str  = t_var.get().strip()
            f_str  = f_var.get().strip()
            ft_str = ft_var.get().strip()
            if not t_str or not f_str:
                continue
            t = self._parse_triplet(t_str)
            f = self._parse_triplet(f_str)
            if len(t) == 3 and len(f) == 3:
                trials.append({"target": t, "foil": f, "foil_type": ft_str})

        return trials

    def _run_recognition(self):
        if not self.ps_list:
            messagebox.showwarning(
                "No simulation",
                "Please run a training simulation first (▶ Run simulation).")
            return

        trials = self._collect_trials()
        if not trials:
            messagebox.showwarning(
                "No trials",
                "Enter at least one target/foil pair\n"
                "(use dashes between positions, e.g. 7-11-5).")
            return

        try:
            rec_results = run_recognition(self.ps_list, trials, self.mapping)
        except ValueError as e:
            messagebox.showerror("Encoding error", str(e))
            return

        self._show_recognition_results(rec_results)

    # ----------------------------------------------------------
    # Parameter search tab
    # ----------------------------------------------------------

    def _build_search_tab(self, parent):
        """
        Form on top (human data, parameter ranges, run), results below.
        Uses the training data of the left panel and, for the human
        comparison, the 2AFC trials of the human-data file (or, if that
        file only gives accuracy per foil_type, of the Recognition tab).
        """
        sp = self._scrollable(parent, bg=WHITE)
        top = tk.Frame(sp, bg=WHITE)
        top.pack(fill="x", padx=16, pady=12)

        tk.Label(top, text="Parameter search",
                 font=("Helvetica", 13, "bold"), bg=WHITE, fg=TEXT
                 ).pack(anchor="w")
        tk.Label(top,
                 text="Runs many PARSER configurations on the file loaded in the left "
                      "panel, then ranks them by how closely their 2AFC\n"
                      "predictions match your human accuracies.",
                 font=("Helvetica", 10), bg=WHITE, fg=MUTED, justify="left"
                 ).pack(anchor="w", pady=(2, 10))

        # ── 1. Human data ─────────────────────────────────────
        file_card = tk.Frame(top, bg=GRAY_BG,
                             highlightbackground=GRAY_BD, highlightthickness=1)
        file_card.pack(fill="x", pady=(0, 4))
        inner = tk.Frame(file_card, bg=GRAY_BG, padx=12, pady=8)
        inner.pack(fill="x")
        self.human_file_lbl = tk.Label(
            inner, text="No human data loaded",
            font=("Helvetica", 10), bg=GRAY_BG, fg=MUTED)
        self.human_file_lbl.pack(side="left", fill="x", expand=True)
        tk.Button(inner, text="📂  Load human data",
                  font=("Helvetica", 10), bg=WHITE, fg=TEXT,
                  relief="flat", bd=0, cursor="hand2",
                  highlightbackground=GRAY_BD, highlightthickness=1,
                  padx=8, pady=4,
                  command=self._load_human_file).pack(side="right")
        tk.Label(top,
                 text="Columns:  human_acc (proportion correct, 0-1 or %)  +  either  "
                      "target | foil  (trial by trial)  or  foil_type  (per condition).",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED, justify="left"
                 ).pack(anchor="w")

        tk.Frame(top, height=1, bg=GRAY_BD).pack(fill="x", pady=10)

        # ── 2. Parameter ranges ───────────────────────────────
        tk.Label(top, text="Values to test", font=("Helvetica", 11, "bold"),
                 bg=WHITE, fg=TEXT).pack(anchor="w")
        tk.Label(top,
                 text="List  0.02, 0.05, 0.1   or range  start:stop:step  "
                      "(inclusive, e.g. 0.02:0.1:0.02).",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED).pack(anchor="w", pady=(0, 6))

        form = tk.Frame(top, bg=WHITE)
        form.pack(fill="x")
        self.ps_vars = {}
        specs = [
            ("Forgetting (forg)",     "forg",   "0.02, 0.05, 0.1"),
            ("Interference (interf)", "interf", "0.002, 0.005, 0.01"),
            ("Threshold (thresh)",    "thresh", "1"),
            ("Choice noise (τ)",      "tau",    "0, 5, 10, 20, 40, 80"),
        ]
        for r, (label, key, default) in enumerate(specs):
            tk.Label(form, text=label, font=("Helvetica", 10), bg=WHITE,
                     fg=TEXT, anchor="w", width=20).grid(row=r, column=0,
                                                         sticky="w", pady=3)
            var = tk.StringVar(value=default)
            self.ps_vars[key] = var
            tk.Entry(form, textvariable=var, font=("Courier", 11), width=28,
                     relief="flat", bg=GRAY_BG, fg=TEXT, bd=0,
                     highlightbackground=GRAY_BD, highlightthickness=1
                     ).grid(row=r, column=1, sticky="w", padx=(0, 10), pady=3)
        tk.Label(form, text="Very small forgetting: units are never removed, the store\n"
                            "grows and each simulation becomes much slower.",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED, justify="left"
                 ).grid(row=0, column=2, sticky="w")
        tk.Label(form, text="τ = 0: hard choice (always the higher score).\n"
                            "τ > 0: noisy choice — needed to match human accuracies below 100%.\n"
                            "τ is on the scale of the unit weights (often tens).",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED, justify="left"
                 ).grid(row=3, column=2, sticky="w")

        score_row = tk.Frame(top, bg=WHITE)
        score_row.pack(fill="x", pady=(4, 0))
        tk.Label(score_row, text="Familiarity score", font=("Helvetica", 10),
                 bg=WHITE, fg=TEXT, width=20, anchor="w").pack(side="left")
        self.search_prim_var   = tk.BooleanVar(value=True)
        self.search_noprim_var = tk.BooleanVar(value=True)
        tk.Checkbutton(score_row, text="with primitives", variable=self.search_prim_var,
                       font=("Helvetica", 10), bg=WHITE, fg=TEXT,
                       activebackground=WHITE).pack(side="left")
        tk.Checkbutton(score_row, text="without primitives",
                       variable=self.search_noprim_var,
                       font=("Helvetica", 10), bg=WHITE, fg=TEXT,
                       activebackground=WHITE).pack(side="left", padx=(8, 0))

        rule_row = tk.Frame(top, bg=WHITE)
        rule_row.pack(fill="x", pady=(4, 0))
        tk.Label(rule_row, text="Choice rule", font=("Helvetica", 10),
                 bg=WHITE, fg=TEXT, width=20, anchor="w").pack(side="left")
        self.search_luce_var = tk.BooleanVar(value=True)
        tk.Checkbutton(rule_row, text="also test Luce's rule (no τ: "
                       "P = s_target / (s_target + s_foil))",
                       variable=self.search_luce_var,
                       font=("Helvetica", 10), bg=WHITE, fg=TEXT,
                       activebackground=WHITE).pack(side="left")

        tk.Frame(top, height=1, bg=GRAY_BD).pack(fill="x", pady=10)

        # ── 2b. Second criterion: transitions (optional) ──────
        tk.Label(top, text="Second criterion: transitions at the end of training (optional)",
                 font=("Helvetica", 11, "bold"), bg=WHITE, fg=TEXT).pack(anchor="w")
        tk.Label(top,
                 text="The search also checks that the transitions of group A are stronger "
                      "in the perceptual store than those of group B (humans: faster "
                      "responses on A than on B). Separate transitions with commas, e.g.  "
                      "11-5, 12-3.  A triplet such as 8-10-1 stands for 8-10 and 10-1. "
                      "Leave both groups empty to rank on recognition only.",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED, wraplength=640,
                 justify="left").pack(anchor="w", pady=(0, 6))
        tform = tk.Frame(top, bg=WHITE)
        tform.pack(fill="x")
        self.trans_a_var   = tk.StringVar(value="")
        self.trans_b_var   = tk.StringVar(value="")
        self.trans_win_var = tk.StringVar(value="last")
        for r, (label, var, width, hint) in enumerate([
                ("Stronger (group A)", self.trans_a_var, 44, ""),
                ("Weaker (group B)", self.trans_b_var, 44, ""),
                ("Read at the end of blocks", self.trans_win_var, 12,
                 "last  ·  all  ·  block numbers, e.g.  9   or   8, 9   or   5:9")]):
            tk.Label(tform, text=label, font=("Helvetica", 10), bg=WHITE,
                     fg=TEXT, anchor="w", width=22).grid(row=r, column=0,
                                                         sticky="w", pady=3)
            tk.Entry(tform, textvariable=var, font=("Courier", 11), width=width,
                     relief="flat", bg=GRAY_BG, fg=TEXT, bd=0,
                     highlightbackground=GRAY_BD, highlightthickness=1
                     ).grid(row=r, column=1, sticky="w", padx=(0, 10), pady=3)
            if hint:
                tk.Label(tform, text=hint, font=("Helvetica", 9), bg=WHITE,
                         fg=MUTED).grid(row=r, column=2, sticky="w")
        tk.Label(tform, text="Reading used as criterion", font=("Helvetica", 10),
                 bg=WHITE, fg=TEXT, anchor="w", width=22).grid(row=3, column=0,
                                                               sticky="w", pady=3)
        self.trans_measure_var = tk.StringVar(value=self.TRANS_MEASURES[1])
        meas = ttk.Combobox(tform, textvariable=self.trans_measure_var, width=42,
                            values=self.TRANS_MEASURES, state="readonly",
                            font=("Helvetica", 10))
        meas.grid(row=3, column=1, columnspan=2, sticky="w", pady=3)
        meas.bind("<<ComboboxSelected>>", lambda e: self._render_search_results())
        tk.Label(top,
                 text="The strength of a transition is read in two ways, and both are "
                      "always shown in the results: the weight of the two-item unit alone "
                      "(pair unit), and the summed weight of all the units that contain "
                      "the transition (all units). They can give opposite answers: a "
                      "transition inside a strong triplet unit (8-10 in 8-10-1) is weak "
                      "as a pair unit and strong over all units. The choice above only "
                      "decides which reading is used for the ranking and for 'Both "
                      "criteria'; switching does not require a new search.",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED, wraplength=640,
                 justify="left").pack(anchor="w", pady=(2, 0))

        tk.Frame(top, height=1, bg=GRAY_BD).pack(fill="x", pady=10)

        # ── 3. Run options ────────────────────────────────────
        opt = tk.Frame(top, bg=WHITE)
        opt.pack(fill="x")
        cpu = os.cpu_count() or 2
        self.search_nets_var    = tk.StringVar(value="20")
        self.search_seed_var    = tk.StringVar(value="1")
        self.search_max_var     = tk.StringVar(value="0")
        self.search_workers_var = tk.StringVar(value=str(max(1, cpu - 1)))
        for c, (label, var) in enumerate([
                ("Simulations per config", self.search_nets_var),
                ("Seed", self.search_seed_var),
                ("Max configs (0 = all)", self.search_max_var),
                (f"Workers (of {cpu} cores)", self.search_workers_var)]):
            cell = tk.Frame(opt, bg=WHITE)
            cell.grid(row=0, column=c, sticky="w", padx=(0, 14))
            tk.Label(cell, text=label, font=("Helvetica", 9), bg=WHITE,
                     fg=MUTED).pack(anchor="w")
            tk.Entry(cell, textvariable=var, font=("Courier", 11), width=8,
                     relief="flat", bg=GRAY_BG, fg=TEXT, bd=0,
                     highlightbackground=GRAY_BD, highlightthickness=1
                     ).pack(anchor="w")

        rank_row = tk.Frame(top, bg=WHITE)
        rank_row.pack(fill="x", pady=(10, 0))
        tk.Label(rank_row, text="Rank models by", font=("Helvetica", 10),
                 bg=WHITE, fg=TEXT).pack(side="left")
        self.search_crit_var = tk.StringVar(value="RMSE (lower = better)")
        crit = ttk.Combobox(rank_row, textvariable=self.search_crit_var, width=28,
                            values=["RMSE (lower = better)",
                                    "Correlation r (higher = better)"],
                            state="readonly", font=("Helvetica", 10))
        crit.pack(side="left", padx=(8, 0))
        crit.bind("<<ComboboxSelected>>", lambda e: self._render_search_results())
        tk.Label(rank_row, text="Recognition counts as matched when RMSE ≤",
                 font=("Helvetica", 10), bg=WHITE, fg=TEXT).pack(side="left",
                                                                 padx=(18, 6))
        self.search_tol_var = tk.StringVar(value="0.05")
        tol_entry = tk.Entry(rank_row, textvariable=self.search_tol_var,
                             font=("Courier", 11), width=6, relief="flat",
                             bg=GRAY_BG, fg=TEXT, bd=0,
                             highlightbackground=GRAY_BD, highlightthickness=1)
        tol_entry.pack(side="left")
        self._shown_tol = self.search_tol_var.get()

        def tol_edited(_event=None):
            # redraw only when the value really changed (a redraw rebuilds
            # the table, which would drop the current selection)
            if self.search_tol_var.get() != self._shown_tol:
                self._render_search_results()

        for ev in ("<Return>", "<FocusOut>"):
            tol_entry.bind(ev, tol_edited)
        self.search_transfirst_var = tk.BooleanVar(value=True)
        tk.Checkbutton(top, text="Put the models that reproduce the transition "
                                 "criterion (A > B) first",
                       variable=self.search_transfirst_var,
                       font=("Helvetica", 10), bg=WHITE, fg=TEXT,
                       activebackground=WHITE,
                       command=self._render_search_results
                       ).pack(anchor="w", pady=(4, 0))

        self.search_summary = tk.Label(top, text="", font=("Helvetica", 10),
                                       bg=WHITE, fg=MUTED, wraplength=640,
                                       justify="left")
        self.search_summary.pack(anchor="w", pady=(10, 4))

        btn_row = tk.Frame(top, bg=WHITE)
        btn_row.pack(fill="x", pady=(4, 0))
        self.search_run_btn = tk.Button(
            btn_row, text="▶  Run parameter search",
            font=("Helvetica", 12, "bold"), bg=PURPLE, fg=WHITE, relief="flat",
            bd=0, cursor="hand2", padx=10, pady=8,
            activebackground="#3C3489", activeforeground=WHITE,
            command=self._run_search)
        self.search_run_btn.pack(side="left", fill="x", expand=True)
        self.search_cancel_btn = tk.Button(
            btn_row, text="Cancel", font=("Helvetica", 11), bg=GRAY_BG, fg=TEXT,
            relief="flat", bd=0, cursor="hand2", padx=14, pady=8,
            highlightbackground=GRAY_BD, highlightthickness=1,
            state="disabled", command=self._cancel_search)
        self.search_cancel_btn.pack(side="left", padx=(8, 0))

        self.search_progress = tk.DoubleVar(value=0)
        ttk.Progressbar(top, variable=self.search_progress, maximum=100
                        ).pack(fill="x", pady=(8, 0))
        self.search_status = tk.Label(top, text="", font=("Helvetica", 10),
                                      bg=WHITE, fg=MUTED)
        self.search_status.pack(anchor="w", pady=(2, 0))

        tk.Frame(sp, height=1, bg=GRAY_BD).pack(fill="x", padx=16)
        self.search_results_frame = tk.Frame(sp, bg=WHITE)
        self.search_results_frame.pack(fill="both", expand=True, padx=16, pady=10)
        tk.Label(self.search_results_frame,
                 text="Ranked models will appear here after running.",
                 font=("Helvetica", 11), bg=WHITE, fg=MUTED).pack(expand=True)

        for var in list(self.ps_vars.values()) + [
                self.search_prim_var, self.search_noprim_var,
                self.search_luce_var, self.search_nets_var, self.search_max_var,
                self.search_workers_var]:
            var.trace_add("write", self._update_search_summary)
        self._update_search_summary()

    # ----------------------------------------------------------
    # Parameter search — callbacks
    # ----------------------------------------------------------

    def _read_search_inputs(self):
        """Parse and validate the form. Raises ValueError with a clear message."""
        def values(name, key):
            try:
                return parse_values(self.ps_vars[key].get(), float)
            except ValueError as e:
                raise ValueError(f"{name}: {e}")

        forg   = values("Forgetting", "forg")
        interf = values("Interference", "interf")
        thresh = values("Threshold", "thresh")
        taus   = values("τ", "tau")
        if min(forg) < 0 or min(interf) < 0:
            raise ValueError("Forgetting and interference must be ≥ 0.")
        if min(thresh) <= 0:
            raise ValueError("Threshold must be > 0.")
        if min(taus) < 0:
            raise ValueError("τ must be ≥ 0 (0 = hard choice).")
        if self.search_luce_var.get():
            taus = taus + [LUCE]
        prims = [v for v, var in ((True, self.search_prim_var),
                                  (False, self.search_noprim_var)) if var.get()]
        if not prims:
            raise ValueError("Tick at least one familiarity score.")
        try:
            n_sims  = int(self.search_nets_var.get())
            seed    = int(self.search_seed_var.get())
            max_cfg = int(self.search_max_var.get())
            workers = int(self.search_workers_var.get())
        except ValueError:
            raise ValueError("Simulations, seed, max configs and workers must be integers.")
        if n_sims < 1 or workers < 1 or max_cfg < 0:
            raise ValueError("Simulations and workers must be ≥ 1; max configs ≥ 0.")
        return dict(forg=forg, interf=interf, thresh=thresh, taus=taus,
                    prims=prims, n_sims=n_sims, seed=seed, max_cfg=max_cfg,
                    workers=workers)

    def _update_search_summary(self, *_):
        try:
            p = self._read_search_inputs()
        except ValueError as e:
            self.search_summary.config(text=f"⚠ {e}", fg=RED)
            return
        n_all = len(p["forg"]) * len(p["interf"]) * len(p["thresh"])
        used = min(n_all, p["max_cfg"]) if p["max_cfg"] else n_all
        n_models = used * len(p["prims"]) * len(p["taus"])
        txt = f"{used} configurations"
        if used < n_all:
            txt += f" (random sample of {n_all})"
        txt += (f" × {p['n_sims']} simulations = {used * p['n_sims']} runs"
                f"  ·  × {len(p['prims'])} score(s) × {len(p['taus'])} choice rule(s) = "
                f"{n_models} models to rank")
        if p["n_sims"] < 20:
            txt += ("\nTip: with fewer than ~20 simulations per configuration, the "
                    "ranking of close configurations is mostly random noise — fine for "
                    "a quick screen, then re-run the promising region with more.")
        self.search_summary.config(text=txt, fg=MUTED)

    def _load_human_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            df = read_table(path)
            if "human_acc" not in df.columns:
                messagebox.showerror(
                    "Missing column",
                    "The file needs a 'human_acc' column (proportion correct).\n"
                    f"Found: {list(df.columns)}")
                return
            self._human_df = df
            self.human_file_lbl.config(
                text=f"✓  {os.path.basename(path)}  ({len(df)} rows)", fg=GREEN)
        except Exception as e:
            messagebox.showerror("File error", str(e))

    def _run_search(self):
        if self._search_running:
            return
        if not self.blocks:
            messagebox.showwarning(
                "Missing data",
                "Load and validate the training file first (left panel).")
            return
        if self._human_df is None:
            messagebox.showwarning("No human data",
                                   "Load the human data file first.")
            return
        try:
            p = self._read_search_inputs()
            problem = build_search_problem(
                self._human_df, self._collect_trials(), self.mapping,
                self._parse_triplet)
            watch = build_transition_spec(
                self.trans_a_var.get(), self.trans_b_var.get(),
                self.trans_win_var.get(), self.mapping, self._parse_triplet,
                self.blocks, self.block_ids)
        except ValueError as e:
            messagebox.showerror("Parameter search", str(e))
            return

        grid = build_grid(p["forg"], p["interf"], p["thresh"])
        if p["max_cfg"] and len(grid) > p["max_cfg"]:
            grid = random.Random(p["seed"]).sample(grid, p["max_cfg"])
        jobs = [(cfg, self.blocks, self.primitives, problem["trial_pairs"],
                 p["n_sims"], p["seed"]) + ((watch,) if watch else ())
                for cfg in grid]
        blocks, primitives = self.blocks, self.primitives
        cancel = threading.Event()
        self._search_cancel = cancel
        self._search_running = True

        self.search_run_btn.config(state="disabled", text="⏳  Searching…")
        self.search_cancel_btn.config(state="normal")
        self.search_progress.set(0)
        self.search_status.config(text="Calibrating…")

        def post(fn):
            try:                      # the window may have been closed meanwhile
                self.after(0, fn)
            except Exception:
                pass

        def worker():
            t_start = time.time()
            results, err = [], None
            try:
                # time one simulation to give a realistic estimate
                mid = grid[len(grid) // 2]
                t0 = time.time()
                run_parser_on_blocks(blocks, primitives, mid["thresh"], mid["forg"],
                                     mid["interf"], rng=random.Random(p["seed"]))
                t_one = time.time() - t0
                eff = max(1, min(p["workers"], len(grid)))
                est = t_one * p["n_sims"] * len(grid) / eff
                post(lambda: self.search_status.config(
                    text=f"0 / {len(grid)} configurations · estimated ≈ "
                         f"{fmt_duration(est)} (workers starting…)"))

                def progress_cb(done, total):
                    elapsed = time.time() - t_start
                    post(lambda: self._search_progress(done, total, elapsed))

                results = run_search(jobs, p["workers"], cancel, progress_cb)
            except Exception as e:
                err = str(e)
            elapsed = time.time() - t_start
            post(lambda: self._finish_search(
                results, problem, p["taus"], p["prims"], cancel.is_set(),
                elapsed, err, watch))

        threading.Thread(target=worker, daemon=True).start()

    def _cancel_search(self):
        if self._search_running:
            self._search_cancel.set()
            self.search_status.config(text="Cancelling…")

    def _search_progress(self, done, total, elapsed):
        self.search_progress.set(done / total * 100)
        left = elapsed / done * (total - done) if done else 0
        self.search_status.config(
            text=f"{done} / {total} configurations · {fmt_duration(elapsed)} elapsed"
                 + (f" · ≈ {fmt_duration(left)} left" if done else ""))

    def _finish_search(self, results, problem, taus, prims, cancelled, elapsed,
                       err, watch=None):
        self._search_running = False
        self.search_run_btn.config(state="normal", text="▶  Run parameter search")
        self.search_cancel_btn.config(state="disabled")
        if err:
            self.search_status.config(text="Failed.")
            messagebox.showerror("Parameter search", err)
            return
        if not results:
            self.search_status.config(text="Cancelled — no configuration had finished.")
            return
        self.search_results = results
        self.search_taus, self.search_prims = taus, prims
        self.search_problem = problem
        self.search_watch = watch
        self.search_progress.set(100)
        n_models = len(results) * len(prims) * len(taus)
        self.search_status.config(
            text=f"{'Cancelled — partial results: ' if cancelled else '✓  '}"
                 f"{len(results)} configurations · {n_models} models · "
                 f"{fmt_duration(elapsed)}")
        self._render_search_results()

    # ----------------------------------------------------------
    # Parameter search — results
    # ----------------------------------------------------------

    def _render_search_results(self):
        frame = self.search_results_frame
        for w in frame.winfo_children():
            w.destroy()
        prob, watch = self.search_problem, self.search_watch
        if not self.search_results or prob is None:
            tk.Label(frame, text="Ranked models will appear here after running.",
                     font=("Helvetica", 11), bg=WHITE, fg=MUTED).pack(expand=True)
            return

        measure = (self.TRANS_MEASURES.index(self.trans_measure_var.get())
                   if self.trans_measure_var.get() in self.TRANS_MEASURES else 0)
        rows = assemble_rows(self.search_results, self.search_taus, prob,
                             self.search_prims, measure)
        self.search_rows = rows
        crit = "r" if self.search_crit_var.get().startswith("Corr") else "rmse"
        has_trans = watch is not None and "trans_state" in rows[0]
        trans_first = has_trans and self.search_transfirst_var.get()
        ranked = rank_rows(rows, crit, transitions_first=trans_first)
        try:
            tol = float(self.search_tol_var.get().replace(",", "."))
            if not tol > 0:
                raise ValueError
        except ValueError:
            tol = 0.05
            self.search_tol_var.set("0.05")
        self._shown_tol = self.search_tol_var.get()
        n_units = len(prob["human"])
        unit_word = "trials" if prob["mode"] == "trial" else "conditions"
        score_name = lambda r: "with prim." if r["prim"] else "no prim."

        # ── Summary cards ─────────────────────────────────────
        # two rows, so that they also fit in a narrow window:
        # the search as a whole, then the criteria
        cards1 = tk.Frame(frame, bg=WHITE)
        cards1.pack(fill="x", pady=(0, 6))
        cards2 = tk.Frame(frame, bg=WHITE)
        cards2.pack(fill="x", pady=(0, 8))

        def card(label, value, row=None):
            f = tk.Frame(row or cards1, bg=GRAY_BG,
                         highlightbackground=GRAY_BD, highlightthickness=1)
            f.pack(side="left", padx=(0, 6))
            tk.Label(f, text=label, font=("Helvetica", 8), bg=GRAY_BG,
                     fg=MUTED, padx=8, pady=3).pack()
            tk.Label(f, text=value, font=("Helvetica", 14, "bold"),
                     bg=GRAY_BG, fg=TEXT, padx=8, pady=3).pack()

        r_vals = [x["r"] for x in rows if not np.isnan(x["r"])]
        best_rmse = min(x["rmse"] for x in rows)
        # one entry per configuration: its best RMSE over score and tau
        cfg_key = lambda x: (x["forg"], x["interf"], x["thresh"])
        configs = {}
        for x in rows:
            c = configs.setdefault(cfg_key(x), {"rmse": np.inf, "row": x})
            c["rmse"] = min(c["rmse"], x["rmse"])
        n_cfg = len(configs)
        n_match = sum(c["rmse"] <= tol for c in configs.values())
        card("Models ranked", f"{len(rows)}")
        card("Best RMSE", f"{best_rmse:.3f}")
        card("Best r", f"{max(r_vals):.2f}" if r_vals else "n/a")
        card("Compared on", f"{n_units} {unit_word}")
        card(f"Recognition matched (RMSE ≤ {tol:g})", f"{n_match} / {n_cfg} configs",
             cards2)
        used = "pair unit" if measure == 1 else "all units"
        if has_trans:
            for name, lab in (("pair", "pair unit"), ("all", "all units")):
                n_ab = sum(c["row"][f"{name}_state"] == 1 for c in configs.values())
                card(f"A > B — {lab}", f"{n_ab} / {n_cfg} configs", cards2)
            n_both = sum(c["row"]["trans_state"] == 1 and c["rmse"] <= tol
                         for c in configs.values())
            card(f"Both criteria ({used})", f"{n_both} / {n_cfg} configs", cards2)

        if crit == "r" and not r_vals:
            tk.Label(frame, text="Correlation is undefined here (fewer than 3 "
                                 "units, or no variation) — rank by RMSE.",
                     font=("Helvetica", 9), bg=WHITE, fg=RED).pack(anchor="w")
        tk.Label(frame,
                 text="Models whose RMSE differs by less than the uncertainty of the "
                      "human means (their standard error) cannot be told apart: read "
                      "the table as a region, not as a single winner. A configuration "
                      "counts as matched when one of its score / τ combinations reaches "
                      "the tolerance.",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED, wraplength=640,
                 justify="left").pack(anchor="w", pady=(0, 4))
        if has_trans:
            tk.Label(frame,
                     text=f"Transitions, read at {watch['window_label']}:  "
                          f"A = {watch['label_a']}   vs   B = {watch['label_b']}.\n"
                          "A − B is the difference in strength, averaged over simulations, "
                          "in both readings: pair = weight of the two-item unit alone; "
                          "all = summed weight of all the units that contain the "
                          "transition.  ✓ A > B consistently across simulations  ·  "
                          "≈ no reliable difference  ·  ✗ B > A.\n"
                          f"The ranking and 'Both criteria' use the {used} reading.",
                     font=("Helvetica", 9), bg=WHITE, fg=MUTED, wraplength=640,
                     justify="left").pack(anchor="w", pady=(0, 4))

        # ── Table of the best models ──────────────────────────
        top_n = min(100, len(ranked))
        tk.Label(frame, text=f"Top {top_n} models",
                 font=("Helvetica", 10, "bold"), bg=WHITE, fg=MUTED
                 ).pack(anchor="w", pady=(4, 2))
        tbl = tk.Frame(frame, bg=WHITE)
        tbl.pack(fill="x")
        cols = ("Rank", "forg", "interf", "thresh", "Score", "τ", "RMSE", "r", "Bias")
        widths = [50, 60, 60, 60, 90, 60, 70, 70, 70]
        if has_trans:
            cols += ("A−B (pair)", "A>B (pair)", "A−B (all)", "A>B (all)")
            widths += [80, 70, 80, 70]
        mark = {1: "✓", 0: "≈", -1: "✗"}
        tv = ttk.Treeview(tbl, columns=cols, show="headings", height=10,
                          selectmode="browse")
        for cid, w in zip(cols, widths):
            tv.heading(cid, text=cid)
            tv.column(cid, width=w, anchor="center")
        for i, r in enumerate(ranked[:top_n]):
            vals = (
                i + 1, f"{r['forg']:g}", f"{r['interf']:g}", f"{r['thresh']:g}",
                score_name(r), tau_label(r["tau"]), f"{r['rmse']:.3f}",
                "n/a" if np.isnan(r["r"]) else f"{r['r']:.2f}",
                f"{r['bias']:+.3f}")
            if has_trans:
                for name in ("pair", "all"):
                    vals += ("n/a" if np.isnan(r[f"{name}_diff"])
                             else f"{r[f'{name}_diff']:+.2f}",
                             mark[r[f"{name}_state"]])
            tv.insert("", "end", iid=str(i), values=vals)
        sb = ttk.Scrollbar(tbl, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tv.pack(side="left", fill="x", expand=True)
        if top_n:
            tv.selection_set("0")

        def use_selected():
            sel = tv.selection()
            if not sel:
                messagebox.showinfo("Parameter search", "Select a row first.")
                return
            r = ranked[int(sel[0])]
            self.params["forg"].set(r["forg"])
            self.params["interf"].set(r["interf"])
            self.params["thresh"].set(r["thresh"])
            self.status_lbl.config(
                text="Parameters copied from the search.\nPress ▶ Run simulation.")
            self.nb.select(0)

        def export_all():
            path = filedialog.asksaveasfilename(
                defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if not path:
                return
            out = []
            for rk, r in enumerate(ranked, start=1):
                d = {"rank": rk, "forg": r["forg"], "interf": r["interf"],
                     "thresh": r["thresh"],
                     "primitives_in_score": int(r["prim"]),
                     "choice_rule": "Luce" if r["tau"] < 0 else "logistic",
                     "tau": "" if r["tau"] < 0 else r["tau"],
                     "rmse": round(r["rmse"], 5),
                     "r": None if np.isnan(r["r"]) else round(r["r"], 5),
                     "bias": round(r["bias"], 5),
                     "recognition_matched": int(r["rmse"] <= tol)}
                if has_trans:
                    word = {1: "yes", 0: "unclear", -1: "no"}
                    for name in ("pair", "all"):
                        d.update({
                            f"strength_A_{name}": round(r[f"{name}_a"], 4),
                            f"strength_B_{name}": round(r[f"{name}_b"], 4),
                            f"A_minus_B_{name}": round(r[f"{name}_diff"], 4),
                            f"share_simulations_A_gt_B_{name}":
                                round(r[f"{name}_share"], 3),
                            f"A_gt_B_{name}": word[r[f"{name}_state"]]})
                    d.update({
                        "criterion_reading": used,
                        "both_criteria": int(r["trans_state"] == 1
                                             and r["rmse"] <= tol)})
                if n_units <= 30:
                    for lab, v in zip(prob["unit_labels"], r["pred"]):
                        d[f"pred[{lab}]"] = round(v, 4)
                out.append(d)
            pd.DataFrame(out).to_csv(path, index=False)
            messagebox.showinfo("Export", f"{len(out)} models saved:\n{path}")

        brow = tk.Frame(frame, bg=WHITE)
        brow.pack(fill="x", pady=(8, 4))
        for text, cmd in (("⇦  Use selected parameters in the main panel", use_selected),
                          ("💾  Export all models (CSV)", export_all)):
            tk.Button(brow, text=text, font=("Helvetica", 10), bg=GRAY_BG, fg=TEXT,
                      relief="flat", bd=0, cursor="hand2",
                      highlightbackground=GRAY_BD, highlightthickness=1,
                      padx=8, pady=5, command=cmd).pack(side="left", padx=(0, 8))

        # ── Figures of the selected model (click a row to change) ──
        fig_frame = tk.Frame(frame, bg=WHITE)
        fig_frame.pack(fill="x")

        def draw_selected(idx):
            """Draw the figures of the model at row `idx` of the table: its
            accuracy against the humans, its transitions, and where its
            configuration lies among the others. The new figures are built
            before the old ones are removed, so the page does not jump."""
            old = list(fig_frame.winfo_children())
            tk.Label(fig_frame, bg=WHITE, fg=ACCENT if "ACCENT" in globals() else TEXT,
                     font=("Helvetica", 11, "bold"),
                     text=(f"▼ Charts for row {idx + 1} of the table "
                           "(click another row to change)")).pack(pady=(8, 0))
            best = ranked[idx]
            self.search_shown = best        # the model whose figures are on screen
            pred_pct = np.array(best["pred"]) * 100
            hum_pct = np.asarray(prob["human"]) * 100
            head = "Best model" if idx == 0 else f"Model ranked #{idx + 1}"
            if idx == 0 and trans_first:
                head = ("Best model with A > B" if best["trans_state"] == 1
                        else "Best model (no model reproduces A > B)")
            rule = ("Luce's rule" if best["tau"] < 0 else f"τ={best['tau']:g}")
            title = (f"{head}: forg={best['forg']:g}, interf={best['interf']:g}, "
                     f"thresh={best['thresh']:g}\n"
                     f"{rule}, score "
                     f"{'with' if best['prim'] else 'without'} primitives\n"
                     f"RMSE = {best['rmse']:.3f}"
                     + ("" if np.isnan(best["r"]) else f",  r = {best['r']:.2f}"))
            bars = n_units <= 12
            base_w, base_h = (6, 3.0) if bars else (4.2, 3.6)
            if has_trans:
                fig, (ax, ax_t) = plt.subplots(
                    1, 2, figsize=(base_w + 3.0, base_h),
                    gridspec_kw={"width_ratios": [base_w, 2.6]})
                ax_t.bar([0, 1, 2.5, 3.5],
                         [best["pair_a"], best["pair_b"], best["all_a"], best["all_b"]],
                         0.8, color=PURPLE)
                ax_t.set_xticks([0, 1, 2.5, 3.5])
                ax_t.set_xticklabels(["A", "B", "A", "B"], fontsize=8)
                for xc, lab in ((0.5, "pair unit"), (3.0, "all units")):
                    ax_t.text(xc, -0.2, lab, transform=ax_t.get_xaxis_transform(),
                              ha="center", va="top", fontsize=8)
                ax_t.set_ylabel("Strength (unit weights)", fontsize=9)
                ax_t.set_title("Transitions, A − B\n"
                               f"pair unit: {best['pair_diff']:+.2f} "
                               f"{mark[best['pair_state']]}\n"
                               f"all units: {best['all_diff']:+.2f} "
                               f"{mark[best['all_state']]}", fontsize=9)
                ax_t.spines[["top", "right"]].set_visible(False)
                ax_t.tick_params(labelsize=8)
            else:
                fig, ax = plt.subplots(figsize=(base_w, base_h))
            if bars:
                x = np.arange(n_units)
                ax.bar(x - 0.19, hum_pct, 0.38, label="Humans", color="#B0AEA5")
                ax.bar(x + 0.19, pred_pct, 0.38, label="Best model" if idx == 0 else "This model", color=PURPLE)
                ax.set_xticks(x)
                ax.set_xticklabels(prob["unit_labels"], fontsize=7,
                                   rotation=0 if prob["mode"] == "condition" else 30,
                                   ha="center" if prob["mode"] == "condition" else "right")
                ax.axhline(50, color=MUTED, linewidth=1, linestyle="--")
                ax.set_ylim(0, 105)
                ax.set_ylabel("Accuracy (%)", fontsize=9)
                ax.legend(fontsize=8, frameon=False)
            else:
                ax.scatter(hum_pct, pred_pct, s=18, color=PURPLE, alpha=0.8)
                ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1, linestyle="--")
                ax.set_xlim(0, 100)
                ax.set_ylim(0, 100)
                ax.set_xlabel("Human accuracy (%)", fontsize=9)
                ax.set_ylabel("Model accuracy (%)", fontsize=9)
            ax.set_title(title, fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            fig.patch.set_facecolor(WHITE)
            fig.tight_layout()
            c = FigureCanvasTkAgg(fig, master=fig_frame)
            c.draw()
            c.get_tk_widget().pack(pady=(6, 6))
            plt.close(fig)

            # ── Figure 1b: the two criteria against each other ────
            if has_trans:
                pts = [(c["row"]["trans_diff"], c["rmse"], c["row"]["trans_state"])
                       for c in configs.values() if not np.isnan(c["row"]["trans_diff"])]
                if pts:
                    xs, ys, st = (np.array(v) for v in zip(*pts))
                    ok = (st == 1) & (ys <= tol)
                    figb, axb = plt.subplots(figsize=(6, 3.2))
                    axb.axvline(0, color=MUTED, linewidth=1, linestyle="--")
                    axb.axhline(tol, color=MUTED, linewidth=1, linestyle="--")
                    axb.scatter(xs[~ok], ys[~ok], s=20, color="#B0AEA5",
                                label="other configurations")
                    axb.scatter(xs[ok], ys[ok], s=26, color=PURPLE,
                                label="both criteria")
                    selc = configs.get(cfg_key(best))
                    if selc is not None and not np.isnan(selc["row"]["trans_diff"]):
                        axb.scatter([selc["row"]["trans_diff"]], [selc["rmse"]], s=90,
                                    facecolors="none", edgecolors="#C0392B",
                                    linewidths=1.6, zorder=5,
                                    label="configuration of the selected model")
                    axb.set_xlabel(f"A − B, {used} reading  (right of the line: A > B)",
                                   fontsize=9)
                    axb.set_ylabel("Recognition RMSE (best score / τ)", fontsize=9)
                    axb.set_ylim(bottom=0)
                    axb.set_title("Each point = one configuration. Both results are "
                                  "reproduced in the lower-right corner.", fontsize=9)
                    axb.legend(fontsize=8, frameon=False)
                    axb.spines[["top", "right"]].set_visible(False)
                    axb.tick_params(labelsize=8)
                    figb.patch.set_facecolor(WHITE)
                    figb.tight_layout()
                    cb = FigureCanvasTkAgg(figb, master=fig_frame)
                    cb.draw()
                    cb.get_tk_widget().pack(pady=(0, 6))
                    plt.close(figb)
            # ── Figure 3: does the choice rule matter? ─────────────
            luce_rows = [r for r in rows if r["tau"] < 0]
            logi_rows = [r for r in rows if r["tau"] >= 0]
            if luce_rows and logi_rows:
                key3 = lambda r: (r["forg"], r["interf"], r["thresh"], r["prim"])
                fig3, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
                same = sorted((r for r in logi_rows if key3(r) == key3(best)),
                              key=lambda r: r["tau"])
                a1.plot([r["tau"] for r in same], [r["rmse"] for r in same],
                        marker="o", color=PURPLE, linewidth=1.3, markersize=4,
                        label="logistic, by τ")
                lu = next((r for r in luce_rows if key3(r) == key3(best)), None)
                if lu is not None:
                    a1.axhline(lu["rmse"], color="#C0392B", linewidth=1.3,
                               linestyle="--", label="Luce's rule")
                a1.axhline(tol, color=MUTED, linewidth=1, linestyle=":")
                a1.set_xlabel("τ", fontsize=9)
                a1.set_ylabel("Recognition RMSE", fontsize=9)
                a1.set_ylim(bottom=0)
                a1.set_title("Selected model's parameters:\nRMSE as a function of τ",
                             fontsize=9)
                a1.legend(fontsize=8, frameon=False)
                # every (configuration, score): best logistic RMSE vs Luce RMSE
                bl, lc = {}, {}
                for r in logi_rows:
                    bl[key3(r)] = min(bl.get(key3(r), np.inf), r["rmse"])
                for r in luce_rows:
                    lc[key3(r)] = r["rmse"]
                ks = [k for k in bl if k in lc]
                xl = np.array([bl[k] for k in ks]); yl = np.array([lc[k] for k in ks])
                a2.scatter(xl, yl, s=20, color=PURPLE, alpha=0.8)
                top = max(xl.max(), yl.max()) * 1.05
                a2.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle="--")
                if len(ks) >= 3 and xl.std() > 0 and yl.std() > 0:
                    rk = lambda v: np.argsort(np.argsort(v))
                    rho = np.corrcoef(rk(xl), rk(yl))[0, 1]
                    a2.set_title("Does the rule change the ranking?\n"
                                 f"Spearman ρ between the two rankings = {rho:.2f}",
                                 fontsize=9)
                else:
                    a2.set_title("Does the rule change the ranking?", fontsize=9)
                a2.set_xlabel("best RMSE with the logistic rule", fontsize=9)
                a2.set_ylabel("RMSE with Luce's rule", fontsize=9)
                for a in (a1, a2):
                    a.spines[["top", "right"]].set_visible(False)
                    a.tick_params(labelsize=8)
                fig3.patch.set_facecolor(WHITE)
                fig3.tight_layout()
                c3 = FigureCanvasTkAgg(fig3, master=fig_frame)
                c3.draw()
                c3.get_tk_widget().pack(pady=(0, 6))
                plt.close(fig3)
            for w in old:
                w.destroy()

        draw_selected(0)

        def on_select(_event=None):
            sel = tv.selection()
            if sel:
                draw_selected(int(sel[0]))

        tv.bind("<<TreeviewSelect>>", on_select)

        # ── Figure 2: how each parameter matters ──────────────
        params = [("forg", "Forgetting"), ("interf", "Interference"),
                  ("thresh", "Threshold"), ("prim", "Score"), ("tau", "τ")]
        prof_rows = [r for r in rows if r["tau"] >= 0] or rows    # profiles without Luce
        active = [(k, lab) for k, lab in params if len({r[k] for r in prof_rows}) > 1]
        if active:
            fig2, axes = plt.subplots(1, len(active),
                                      figsize=(min(8.5, 2.2 * len(active) + 0.8), 2.8),
                                      squeeze=False)
            for ax, (k, lab) in zip(axes[0], active):
                vals = sorted({r[k] for r in prof_rows})
                ys = []
                for v in vals:
                    sub = [r for r in prof_rows if r[k] == v]
                    if crit == "r":
                        rr = [r["r"] for r in sub if not np.isnan(r["r"])]
                        ys.append(max(rr) if rr else np.nan)
                    else:
                        ys.append(min(r["rmse"] for r in sub))
                xs = list(range(len(vals))) if k == "prim" else vals
                ax.plot(xs, ys, marker="o", color=PURPLE, linewidth=1.3, markersize=4)
                if k == "prim":
                    ax.set_xticks(xs)
                    ax.set_xticklabels(["with prim." if v else "no prim." for v in vals],
                                       fontsize=7)
                ax.set_xlabel(lab, fontsize=9)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(labelsize=8)
            axes[0][0].set_ylabel("Best RMSE" if crit == "rmse" else "Best r",
                                  fontsize=9)
            fig2.suptitle("Best fit reached at each value (best over the other parameters)",
                          fontsize=9)
            fig2.patch.set_facecolor(WHITE)
            fig2.tight_layout()
            c2 = FigureCanvasTkAgg(fig2, master=frame)
            c2.draw()
            c2.get_tk_widget().pack(pady=(0, 6))
            plt.close(fig2)

    # ----------------------------------------------------------
    # Results display
    # ----------------------------------------------------------

    def _show_results(self, results, n_sim: int):
        self.results              = results
        avg_sorted, mean_log, _  = results
        inv = {v: k for k, v in self.mapping.items()}

        def decode(s):
            return "-".join(str(inv.get(c, c)) for c in s)

        # ── Perceptual Store tab ──────────────────────────────
        for w in self.tab_ps.winfo_children():
            w.destroy()

        if not avg_sorted:
            tk.Label(self.tab_ps, text="No non-primitive units created.",
                     font=("Helvetica", 12), bg=WHITE, fg=MUTED
                     ).pack(expand=True)
        else:
            labels  = [decode(u) for u, _ in avg_sorted[:30]]
            weights = [w for _, w in avg_sorted[:30]]
            fig, ax = plt.subplots(figsize=(6, max(3, len(labels) * 0.32)))
            fig.patch.set_facecolor(WHITE)
            ax.set_facecolor(WHITE)
            y    = np.arange(len(labels))
            bars = ax.barh(y, weights, color=PURPLE, height=0.6)
            ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
            ax.set_xlabel("Mean weight", fontsize=10)
            ax.set_xlim(0, max(weights) * 1.15)
            ax.invert_yaxis()
            ax.spines[["top", "right"]].set_visible(False)
            for bar, val in zip(bars, weights):
                ax.text(val + max(weights) * 0.01, bar.get_y() + 0.3,
                        f"{val:.2f}", va="center", fontsize=8, color=MUTED)
            fig.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=self.tab_ps)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
            plt.close(fig)

        # ── Evolution tab ─────────────────────────────────────
        for w in self.tab_evo.winfo_children():
            w.destroy()
        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        fig2.patch.set_facecolor(WHITE)
        ax2.set_facecolor(WHITE)
        ax2.plot(mean_log, color=PURPLE, linewidth=1.5)
        ax2.set_xlabel("Perception event", fontsize=10)
        ax2.set_ylabel("Total units in PS", fontsize=10)
        ax2.spines[["top", "right"]].set_visible(False)
        fig2.tight_layout()
        canvas2 = FigureCanvasTkAgg(fig2, master=self.tab_evo)
        canvas2.draw()
        canvas2.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        plt.close(fig2)

        # ── Table tab ─────────────────────────────────────────
        for w in self.tab_tbl.winfo_children():
            w.destroy()
        cols = ("Encoded unit", "Original unit", "Mean weight", "Length")
        tv   = ttk.Treeview(self.tab_tbl, columns=cols,
                             show="headings", height=20)
        for col in cols:
            tv.heading(col, text=col)
            tv.column(col, width=160, anchor="center")
        for unit_str, w in avg_sorted:
            tv.insert("", "end", values=(
                unit_str, decode(unit_str), f"{w:.4f}", len(unit_str)))
        sb = ttk.Scrollbar(self.tab_tbl, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tv.pack(fill="both", expand=True, padx=10, pady=10)

        def export_tbl():
            path = filedialog.asksaveasfilename(
                defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if path:
                rows = [(u, decode(u), f"{w:.4f}", len(u))
                        for u, w in avg_sorted]
                pd.DataFrame(rows, columns=list(cols)).to_csv(path, index=False)
                messagebox.showinfo("Export", f"File saved:\n{path}")

        tk.Button(self.tab_tbl, text="💾  Export as CSV",
                  font=("Helvetica", 11), bg=GRAY_BG, fg=TEXT,
                  relief="flat", bd=0, cursor="hand2",
                  highlightbackground=GRAY_BD, highlightthickness=1,
                  padx=10, pady=6, command=export_tbl
                  ).pack(side="bottom", pady=8)

        self.nb.select(0)
        self.progress_var.set(100)
        self.status_lbl.config(
            text=f"✓  {n_sim} simulation(s) · "
                 f"{len(self.blocks)} block(s) · "
                 f"{len(avg_sorted)} non-primitive units")

    def _show_recognition_results(self, rec_results: list):
        """
        Display recognition results in two side-by-side panels:
          Left  — scoring WITH primitives
          Right — scoring WITHOUT primitives (chunks only)
        Each panel has: accuracy metric cards, a bar chart, and a per-trial table.
        """
        frame = self.recog_results_frame
        for w in frame.winfo_children():
            w.destroy()

        inv = {v: k for k, v in self.mapping.items()}
        def decode(s):
            return "-".join(str(inv.get(c, c)) for c in s)

        foil_types = sorted(set(r["foil_type"] for r in rec_results))

        # ── Mode toggle header ────────────────────────────────
        hdr = tk.Frame(frame, bg=WHITE)
        hdr.pack(fill="x", pady=(0, 6))
        tk.Label(hdr, text="Familiarity scoring comparison",
                 font=("Helvetica", 12, "bold"), bg=WHITE, fg=TEXT
                 ).pack(side="left")
        tk.Label(hdr,
                 text="  Left: all units (incl. primitives)   ·   "
                      "Right: learned chunks only (no primitives)",
                 font=("Helvetica", 9), bg=WHITE, fg=MUTED
                 ).pack(side="left")

        tk.Frame(frame, height=1, bg=GRAY_BD).pack(fill="x", pady=(0, 8))

        # ── Two-column layout ─────────────────────────────────
        cols_frame = tk.Frame(frame, bg=WHITE)
        cols_frame.pack(fill="both", expand=True)

        left_col  = tk.Frame(cols_frame, bg=WHITE,
                             highlightbackground=GRAY_BD, highlightthickness=1)
        right_col = tk.Frame(cols_frame, bg=WHITE,
                             highlightbackground=GRAY_BD, highlightthickness=1)
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 6))
        right_col.pack(side="left", fill="both", expand=True)

        def build_panel(parent, score_key, correct_key, title, subtitle):
            """Build one scoring panel inside parent."""

            # Title
            tk.Label(parent, text=title,
                     font=("Helvetica", 11, "bold"), bg=WHITE, fg=TEXT,
                     pady=8).pack(anchor="w", padx=10)
            tk.Label(parent, text=subtitle,
                     font=("Helvetica", 9), bg=WHITE, fg=MUTED,
                     wraplength=300, justify="left").pack(anchor="w", padx=10)
            tk.Frame(parent, height=1, bg=GRAY_BD).pack(fill="x", pady=(6, 4))

            # Metric cards
            overall = np.mean([r[correct_key] for r in rec_results])
            summary = {ft: np.mean([r[correct_key] for r in rec_results
                                    if r["foil_type"] == ft])
                       for ft in foil_types}

            card_row = tk.Frame(parent, bg=WHITE)
            card_row.pack(fill="x", padx=10, pady=(0, 8))

            def metric_card(par, label, value):
                f = tk.Frame(par, bg=GRAY_BG,
                             highlightbackground=GRAY_BD, highlightthickness=1)
                f.pack(side="left", padx=(0, 6))
                tk.Label(f, text=label, font=("Helvetica", 8),
                         bg=GRAY_BG, fg=MUTED, padx=8, pady=3).pack()
                color = GREEN if value >= 0.5 else RED
                tk.Label(f, text=f"{value*100:.1f}%",
                         font=("Helvetica", 14, "bold"),
                         bg=GRAY_BG, fg=color, padx=8, pady=3).pack()

            metric_card(card_row, "Overall", overall)
            for ft, acc in summary.items():
                metric_card(card_row, f"vs {ft}", acc)

            # Bar chart
            chart_data = {"Overall": overall, **summary}
            fig, ax = plt.subplots(figsize=(4, 2.0))
            fig.patch.set_facecolor(WHITE)
            ax.set_facecolor(WHITE)
            x_labels = list(chart_data.keys())
            values   = [v * 100 for v in chart_data.values()]
            bar_colors = [PURPLE] + ["#8B83D4"] * len(summary)
            bars = ax.bar(x_labels, values, color=bar_colors, width=0.5)
            ax.axhline(50, color=MUTED, linewidth=1, linestyle="--")
            ax.set_ylim(0, 105)
            ax.set_ylabel("Accuracy (%)", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 1,
                        f"{bar.get_height():.1f}%",
                        ha="center", va="bottom", fontsize=8)
            fig.tight_layout()
            c = FigureCanvasTkAgg(fig, master=parent)
            c.draw()
            c.get_tk_widget().pack(fill="x", padx=10, pady=(0, 8))
            plt.close(fig)

            # Per-trial table
            tk.Frame(parent, height=1, bg=GRAY_BD).pack(fill="x",
                                                         padx=10, pady=(0, 4))
            tk.Label(parent, text="Per-trial detail",
                     font=("Helvetica", 9, "bold"), bg=WHITE, fg=MUTED,
                     ).pack(anchor="w", padx=10)

            t_col   = "Target score" if "np" not in score_key else "Target score\n(no prim.)"
            f_col   = "Foil score"   if "np" not in score_key else "Foil score\n(no prim.)"
            col_ids = ("Target", "Foil", "Type", t_col, f_col, "Correct")
            tv = ttk.Treeview(parent, columns=col_ids, show="headings", height=6)
            for cid, w in zip(col_ids, [90, 90, 80, 80, 80, 80]):
                tv.heading(cid, text=cid)
                tv.column(cid, width=w, anchor="center")

            t_score_key = score_key
            f_score_key = score_key.replace("target_score", "foil_score")

            for r in rec_results:
                ok = "✓" if r[correct_key] >= 0.5 else "✗"
                tv.insert("", "end", values=(
                    decode(r["target_encoded"]),
                    decode(r["foil_encoded"]),
                    r["foil_type"],
                    f"{r[t_score_key]:.3f}",
                    f"{r[f_score_key]:.3f}",
                    f"{ok} {r[correct_key]*100:.0f}%"
                ))

            sb = ttk.Scrollbar(parent, orient="vertical", command=tv.yview)
            tv.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y", padx=(0, 4))
            tv.pack(fill="both", expand=True, padx=(10, 0), pady=(0, 8))

        # Build both panels
        build_panel(
            left_col,
            score_key   = "target_score",
            correct_key = "model_correct",
            title       = "With primitives",
            subtitle    = "All units contribute — scores are higher but\n"
                          "primitives are equally frequent for all items."
        )
        build_panel(
            right_col,
            score_key   = "target_score_np",
            correct_key = "model_correct_np",
            title       = "Without primitives (chunks only)",
            subtitle    = "Only learned bigrams/trigrams contribute —\n"
                          "scores reflect the learning signal more directly."
        )

        # ── Export (both modes in one file) ───────────────────
        def export_rec():
            path = filedialog.asksaveasfilename(
                defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if path:
                rows = []
                for r in rec_results:
                    rows.append({
                        "target"              : decode(r["target_encoded"]),
                        "foil"                : decode(r["foil_encoded"]),
                        "foil_type"           : r["foil_type"],
                        "target_score"        : round(r["target_score"],    4),
                        "foil_score"          : round(r["foil_score"],      4),
                        "model_correct"       : round(r["model_correct"],   4),
                        "target_score_np"     : round(r["target_score_np"], 4),
                        "foil_score_np"       : round(r["foil_score_np"],   4),
                        "model_correct_np"    : round(r["model_correct_np"],4),
                    })
                pd.DataFrame(rows).to_csv(path, index=False)
                messagebox.showinfo("Export", f"File saved:\n{path}")

        tk.Button(frame, text="💾  Export all results as CSV (both scoring modes)",
                  font=("Helvetica", 10), bg=GRAY_BG, fg=TEXT,
                  relief="flat", bd=0, cursor="hand2",
                  highlightbackground=GRAY_BD, highlightthickness=1,
                  padx=8, pady=5, command=export_rec
                  ).pack(anchor="w", pady=(8, 4), padx=0)

        self.nb.select(3)


# ============================================================
# 5. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    app = App()
    app.mainloop()
