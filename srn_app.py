"""
SRN model — Simple Recurrent Network (Elman, 1990)
Tkinter GUI: load an Excel/CSV file, configure parameters,
run the simulation, visualise learning, and test recognition
of target vs foil sequences (2AFC task).

Uses the SAME target/foil/foil_type trial format as parser_app.py, so you
can run the exact same recognition materials through both models and
compare their predictions directly.

Usage:
    python srn_app.py

Dependencies:
    pip install pandas openpyxl matplotlib numpy
    (tkinter is included in the standard Python distribution)
"""

import random
import threading
import tkinter as tk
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
# Identical to parser_app.py's encode_positions(), so the same input file
# produces the same character mapping in both apps — this is what lets
# you feed identical stimuli to SRN and PARSER and compare their output.

def encode_positions(positions: list) -> tuple:
    """
    Map a list of values (integers or strings) to single characters so the
    model can treat each unique stimulus as an atomic symbol.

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
# 2. SRN MODEL CORE
# ============================================================
# Faithful port of the director's MATLAB SRN scripts (SRN_0/1/2/3.m):
# localist one-hot input, one hidden layer, context units = hidden layer
# copied from t-1, logistic sigmoid, no bias units, online one-step
# backprop with momentum. See srn_model.py / sequence_generation.py for
# the fully-documented standalone version this GUI is built on.

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def dsigmoid_from_net(x):
    """Derivative of the logistic sigmoid, evaluated at a NET input x."""
    s = sigmoid(x)
    return s * (1.0 - s)


class SRN:
    """
    Simple Recurrent Network / Elman network.

    legacy_output_gradient : bool
        If True (default), reproduces the original MATLAB scripts exactly,
        including their use of the hidden units' local derivative for the
        output layer's error term instead of the output units' own local
        derivative. If False, uses the textbook-correct gradient instead —
        results will then differ from the original MATLAB simulations.
    """

    def __init__(self, n_input, n_output, n_hidden=10, n_context=10,
                 lr=0.2, momentum=0.2, legacy_output_gradient=True, seed=None):
        rng = np.random.default_rng(seed)
        self.NI, self.NH, self.NC, self.NO = n_input, n_hidden, n_context, n_output
        self.nu, self.mom = lr, momentum
        self.legacy = legacy_output_gradient

        self.WIH = rng.random((self.NI, self.NH)) - 0.5
        self.WHO = rng.random((self.NH, self.NO)) - 0.5
        self.WCH = rng.random((self.NC, self.NH)) - 0.5

        self.deltaWIH = np.zeros((self.NI, self.NH))
        self.deltaWHO = np.zeros((self.NH, self.NO))
        self.deltaWCH = np.zeros((self.NC, self.NH))

        self.HU = np.zeros(self.NH)

    def reset_state(self):
        """Reset the recurrent context. Call between independent
        sequences / blocks."""
        self.HU = np.zeros(self.NH)

    def predict(self, input_idx, update_context=True):
        """Forward pass only — NO weight update. Use this for testing /
        recognition once the model is trained."""
        IU = np.zeros(self.NI)
        IU[input_idx] = 1.0
        CU = self.HU.copy()
        HUnet = IU @ self.WIH + CU @ self.WCH
        HU = sigmoid(HUnet)
        OUnet = HU @ self.WHO
        OU = sigmoid(OUnet)
        if update_context:
            self.HU = HU
        return OU

    def step(self, input_idx, target_idx):
        """Forward pass + one backprop weight update (learning)."""
        IU = np.zeros(self.NI)
        IU[input_idx] = 1.0
        EO = np.zeros(self.NO)
        EO[target_idx] = 1.0

        CU = self.HU.copy()
        HUnet = IU @ self.WIH + CU @ self.WCH
        HU = sigmoid(HUnet)
        OUnet = HU @ self.WHO
        OU = sigmoid(OUnet)
        error = float(np.sum(np.abs(EO - OU)))

        dHUnet = dsigmoid_from_net(HUnet)
        if self.legacy:
            dWHO = np.outer(dHUnet, (EO - OU))
        else:
            dOUnet = dsigmoid_from_net(OUnet)
            delta_output = (EO - OU) * dOUnet
            dWHO = np.tile(delta_output, (self.NH, 1))

        s = np.sum(dWHO * self.WHO, axis=1)
        hidden_term = dHUnet * s
        dWIH = np.tile(hidden_term, (self.NI, 1))
        dWCH = np.tile(hidden_term, (self.NC, 1))

        momentumWHO = self.mom * self.deltaWHO
        self.deltaWHO = self.nu * dWHO * HU[:, None]
        self.WHO = self.WHO + self.deltaWHO + momentumWHO

        momentumWIH = self.mom * self.deltaWIH
        self.deltaWIH = self.nu * dWIH * IU[:, None]
        self.WIH = self.WIH + self.deltaWIH + momentumWIH

        momentumWCH = self.mom * self.deltaWCH
        self.deltaWCH = self.nu * dWCH * CU[:, None]
        self.WCH = self.WCH + self.deltaWCH + momentumWCH

        self.HU = HU
        return OU, error


def build_vocab(alphabet):
    return {tok: i for i, tok in enumerate(alphabet)}


def run_srn_on_blocks(blocks, alphabet, n_hidden, lr, momentum, legacy, seed=None):
    """
    Train ONE SRN across an ordered list of encoded blocks. The recurrent
    context is reset at the start of every block (mirrors PARSER's
    attention window never spanning a block boundary).
    Returns (model, error_log).
    """
    token_to_idx = build_vocab(alphabet)
    model = SRN(len(alphabet), len(alphabet), n_hidden, n_hidden,
                lr, momentum, legacy, seed=seed)
    log = []
    for block in blocks:
        model.reset_state()
        for i in range(len(block) - 1):
            cur, nxt = block[i], block[i + 1]
            _, err = model.step(token_to_idx[cur], token_to_idx[nxt])
            log.append(err)
    return model, log


def run_simulations(blocks, alphabet, n_hidden, lr, momentum, legacy,
                     n_sim, progress_cb=None, seed=None):
    """
    Train n_sim independent SRNs (fresh random weights each time) and
    return (models, mean_error_log) — mean_error_log is the per-step error
    averaged across simulations, padded to the longest run.
    """
    rng = np.random.default_rng(seed)
    models, all_logs = [], []
    for i in range(n_sim):
        model, log = run_srn_on_blocks(
            blocks, alphabet, n_hidden, lr, momentum, legacy,
            seed=int(rng.integers(1_000_000)))
        models.append(model)
        all_logs.append(log)
        if progress_cb:
            progress_cb(i + 1, n_sim)
    max_len = max(len(l) for l in all_logs)
    padded = [l + [l[-1]] * (max_len - len(l)) for l in all_logs]
    mean_log = np.mean(padded, axis=0)
    return models, mean_log


def transition_scores(models, alphabet, blocks):
    """
    For every unique adjacent pair (bigram) observed anywhere in the
    training blocks, average (across simulations) the model's
    context-free predictive activation: reset context, present the first
    token, read the output activation for the second token. This is the
    SRN's analogue of PARSER's learned-chunk weight table.

    Returns a list of (bigram_str, mean_activation), sorted descending.
    """
    token_to_idx = build_vocab(alphabet)
    pairs = set()
    for block in blocks:
        for i in range(len(block) - 1):
            pairs.add((block[i], block[i + 1]))
    scores = {}
    for (a, b) in pairs:
        vals = []
        for model in models:
            model.reset_state()
            OU = model.predict(token_to_idx[a], update_context=False)
            vals.append(OU[token_to_idx[b]])
        scores[a + b] = float(np.mean(vals))
    return sorted(scores.items(), key=lambda x: -x[1])


# ============================================================
# 3. RECOGNITION MODULE  (2AFC) — same trial format as parser_app.py
# ============================================================

def sequence_predictive_score(model, encoded_seq, token_to_idx):
    """
    Reset the model's context, then sum the output activation for the
    actually-occurring next token at every position in `encoded_seq`.
    Higher = the model finds this sequence more predictable / familiar.
    """
    model.reset_state()
    score = 0.0
    for i in range(len(encoded_seq) - 1):
        OU = model.predict(token_to_idx[encoded_seq[i]], update_context=True)
        score += OU[token_to_idx[encoded_seq[i + 1]]]
    return score


def run_recognition(models, trials, mapping, alphabet):
    """
    trials : list of {'target': [...], 'foil': [...], 'foil_type': str}
             (positions in the SAME units used for training, e.g. the
             original grid positions / stimulus IDs — not yet encoded)

    Returns a list of dicts — one per trial — with added keys:
        target_encoded, foil_encoded, target_score, foil_score,
        model_correct (proportion of simulations where target_score
        > foil_score).

    Mirrors parser_app.py's run_recognition() output, minus the
    with/without-primitives split, which has no SRN equivalent (there are
    no "primitive units" whose weight inflates every score equally here).
    """
    token_to_idx = build_vocab(alphabet)
    results = []
    for trial in trials:
        try:
            t_enc = "".join(mapping[p] for p in trial["target"])
            f_enc = "".join(mapping[p] for p in trial["foil"])
        except KeyError as e:
            raise ValueError(
                f"Position {e} not found in training data mapping. "
                f"Make sure test positions match training positions."
            )

        t_scores, f_scores, correct = [], [], []
        for model in models:
            ts = sequence_predictive_score(model, t_enc, token_to_idx)
            fs = sequence_predictive_score(model, f_enc, token_to_idx)
            t_scores.append(ts)
            f_scores.append(fs)
            correct.append(1 if ts > fs else 0)

        results.append({
            **trial,
            "target_encoded": t_enc,
            "foil_encoded": f_enc,
            "target_score": float(np.mean(t_scores)),
            "foil_score": float(np.mean(f_scores)),
            "model_correct": float(np.mean(correct)),
        })
    return results


# ============================================================
# 4. GRAPHICAL USER INTERFACE
# ============================================================

BLUE     = "#2A5DA8"
BLUE_L   = "#E7EEF8"
GRAY_BG  = "#F5F5F3"
GRAY_BD  = "#DDDDD8"
WHITE    = "#FFFFFF"
TEXT     = "#1A1A1A"
MUTED    = "#6B6B68"
GREEN    = "#27500A"
RED      = "#7A1A1A"


class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("SRN — Simple Recurrent Network (Elman, 1990)")
        self.configure(bg=GRAY_BG)
        self.resizable(True, True)
        self.minsize(950, 660)

        # Application state
        self.df        = None
        self.blocks    = []
        self.alphabet  = ""
        self.mapping   = {}
        self.models    = []      # one trained SRN per simulation run
        self.mean_log  = None

        self._build_ui()

    # ----------------------------------------------------------
    # UI construction
    # ----------------------------------------------------------

    def _build_ui(self):
        top = tk.Frame(self, bg=WHITE, pady=12, padx=20)
        top.pack(fill="x")
        tk.Label(top, text="SRN model", font=("Helvetica", 18, "bold"),
                 bg=WHITE, fg=TEXT).pack(side="left")
        tk.Label(top, text="  Simple Recurrent Network (Elman, 1990)",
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
        panels — e.g. the left sidebar and the Recognition tab — don't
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
            ("Hidden units (NH)",   "n_hidden",  10,  2,    50,  1,    0),
            ("Learning rate (nu)",  "lr",        0.2, 0.01, 1.0, 0.01, 2),
            ("Momentum (mom)",      "momentum",  0.2, 0.0,  0.9, 0.01, 2),
            ("Simulations (n_sim)", "n_sim",     10,  1,    100, 1,    0),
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
                       bg=GRAY_BG, fg=BLUE, bd=0,
                       highlightbackground=GRAY_BD, highlightthickness=1,
                       justify="center").pack(side="left", padx=(0, 8))
            tk.Scale(ctrl_row, variable=var, from_=lo, to=hi,
                     resolution=step, orient="horizontal",
                     bg=WHITE, fg=TEXT, troughcolor=BLUE_L,
                     activebackground=BLUE, highlightthickness=0,
                     bd=0, showvalue=False, length=150
                     ).pack(side="left", fill="x", expand=True)

        legacy_row = tk.Frame(c3, bg=WHITE)
        legacy_row.pack(fill="x", pady=(6, 0))
        self.legacy_var = tk.BooleanVar(value=True)
        tk.Checkbutton(legacy_row,
                       text="Reproduce original .m gradient quirk",
                       variable=self.legacy_var,
                       font=("Helvetica", 10), bg=WHITE, fg=TEXT,
                       activebackground=WHITE, wraplength=270,
                       justify="left").pack(anchor="w")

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
            bg=BLUE, fg=WHITE, relief="flat", bd=0, cursor="hand2",
            padx=12, pady=10,
            activebackground="#1E4680", activeforeground=WHITE,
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

        self.tab_curve  = tk.Frame(nb, bg=WHITE)
        self.tab_trans  = tk.Frame(nb, bg=WHITE)
        self.tab_tbl    = tk.Frame(nb, bg=WHITE)
        self.tab_recog  = tk.Frame(nb, bg=WHITE)

        nb.add(self.tab_curve, text="Learning curve")
        nb.add(self.tab_trans, text="Transitions")
        nb.add(self.tab_tbl,   text="Table")
        nb.add(self.tab_recog, text="Recognition (2AFC)")

        for t in (self.tab_curve, self.tab_trans, self.tab_tbl):
            self._placeholder(t)

        self._build_recognition_tab(self.tab_recog)

    def _placeholder(self, tab):
        for w in tab.winfo_children():
            w.destroy()
        tk.Label(tab, text="Run a simulation to see results.",
                 font=("Helvetica", 12), bg=WHITE, fg=MUTED).pack(expand=True)

    # ----------------------------------------------------------
    # Recognition tab layout — same UI as parser_app.py
    # ----------------------------------------------------------

    def _build_recognition_tab(self, parent):
        # Everything in this tab (trial-entry form + results incl. chart
        # and table) can exceed the window height, so it lives in a
        # scrollable area rather than being clipped at the bottom.
        scroll_parent = self._scrollable(parent, bg=WHITE)

        top_frame = tk.Frame(scroll_parent, bg=WHITE)
        top_frame.pack(fill="x", padx=16, pady=12)

        tk.Label(top_frame, text="2AFC Recognition Test",
                 font=("Helvetica", 13, "bold"), bg=WHITE, fg=TEXT
                 ).pack(anchor="w")
        tk.Label(top_frame,
                 text="Enter target/foil pairs (positions separated by dashes, e.g. 7-11-5).\n"
                      "Foil type: 'part-word' or 'non-word'. Same file format as parser_app.py.",
                 font=("Helvetica", 10), bg=WHITE, fg=MUTED, justify="left"
                 ).pack(anchor="w", pady=(2, 10))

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

        tbl_frame = tk.Frame(top_frame, bg=WHITE)
        tbl_frame.pack(fill="x", pady=(6, 0))

        headers = ["Target (e.g. 7-11-5)", "Foil (e.g. 3-1-9)", "Foil type"]
        widths  = [20, 20, 12]
        for col, (h, w) in enumerate(zip(headers, widths)):
            tk.Label(tbl_frame, text=h, font=("Helvetica", 10, "bold"),
                     bg=WHITE, fg=MUTED, width=w, anchor="w"
                     ).grid(row=0, column=col, padx=4, pady=2)

        self.manual_rows = []
        for r in range(10):
            t_var = tk.StringVar()
            f_var = tk.StringVar()
            ft_var = tk.StringVar(value="part-word")
            self.manual_rows.append((t_var, f_var, ft_var))

            tk.Entry(tbl_frame, textvariable=t_var,
                     font=("Courier", 10), width=widths[0], relief="flat",
                     bg=GRAY_BG, fg=TEXT, bd=0,
                     highlightbackground=GRAY_BD, highlightthickness=1
                     ).grid(row=r + 1, column=0, padx=4, pady=2)
            tk.Entry(tbl_frame, textvariable=f_var,
                     font=("Courier", 10), width=widths[1], relief="flat",
                     bg=GRAY_BG, fg=TEXT, bd=0,
                     highlightbackground=GRAY_BD, highlightthickness=1
                     ).grid(row=r + 1, column=1, padx=4, pady=2)
            ttk.Combobox(tbl_frame, textvariable=ft_var, width=widths[2] - 2,
                         values=["part-word", "non-word"], state="readonly",
                         font=("Helvetica", 10)
                         ).grid(row=r + 1, column=2, padx=4, pady=2)

        tk.Button(top_frame, text="🔍  Run recognition",
                  font=("Helvetica", 12, "bold"),
                  bg=BLUE, fg=WHITE, relief="flat", bd=0, cursor="hand2",
                  padx=10, pady=8,
                  activebackground="#1E4680", activeforeground=WHITE,
                  command=self._run_recognition).pack(fill="x", pady=(12, 0))

        tk.Frame(scroll_parent, height=1, bg=GRAY_BD).pack(fill="x", padx=16)

        self.recog_results_frame = tk.Frame(scroll_parent, bg=WHITE)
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
            self.df = (pd.read_csv(path) if path.endswith(".csv")
                       else pd.read_excel(path))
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
            self.alphabet   = "".join(sorted(set(self.mapping.values())))

            if use_blocks:
                block_ids   = sorted(self.df[blk_col].dropna().unique())
                self.blocks = []
                for bid in block_ids:
                    sub = (self.df[self.df[blk_col] == bid][seq_col]
                           .dropna().tolist())
                    self.blocks.append("".join(self.mapping[p] for p in sub))
                block_info = f" · {len(self.blocks)} blocks"
            else:
                self.blocks = ["".join(self.mapping[p]
                                       for p in all_positions)]
                block_info  = " · 1 block (no boundary)"

            self.seq_info.config(
                text=f"✓  {len(all_positions)} positions · "
                     f"{len(self.alphabet)} unique values (input/output units)"
                     f"{block_info}",
                fg=GREEN)
        except Exception as e:
            messagebox.showerror("Encoding error", str(e))

    def _run(self):
        if not self.blocks:
            messagebox.showwarning("Missing data",
                                   "Please load a file and validate columns first.")
            return

        seed_str = self.seed_var.get().strip()
        seed = None
        if seed_str:
            try:
                seed = int(seed_str)
            except ValueError:
                messagebox.showerror("Invalid seed", "Seed must be an integer.")
                return

        try:
            n_hidden = int(self.params["n_hidden"].get())
            lr       = float(self.params["lr"].get())
            momentum = float(self.params["momentum"].get())
            n_sim    = int(self.params["n_sim"].get())
            legacy   = bool(self.legacy_var.get())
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
                models, mean_log = run_simulations(
                    self.blocks, self.alphabet, n_hidden, lr, momentum,
                    legacy, n_sim, progress_cb=progress_cb, seed=seed)
                trans = transition_scores(models, self.alphabet, self.blocks)
                self.models   = models
                self.mean_log = mean_log
                self.after(0, lambda: self._show_results(mean_log, trans, n_sim))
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
        path = filedialog.askopenfilename(
            filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            df = (pd.read_csv(path) if path.endswith(".csv")
                  else pd.read_excel(path))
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

    def _parse_sequence(self, s: str):
        """Parse '7-11-5' → [7, 11, 5] (ints if possible, else strings).
        Accepts any length ≥ 2 (SRN scores sequences of any length)."""
        parts = [p.strip() for p in s.split("-") if p.strip()]
        result = []
        for p in parts:
            try:
                result.append(int(p))
            except ValueError:
                result.append(p)
        return result

    def _collect_trials(self):
        trials = []
        if hasattr(self, "_recog_df"):
            for _, row in self._recog_df.iterrows():
                t = self._parse_sequence(str(row["target"]))
                f = self._parse_sequence(str(row["foil"]))
                ft = str(row["foil_type"]).strip()
                if len(t) >= 2 and len(f) >= 2:
                    trials.append({"target": t, "foil": f, "foil_type": ft})

        for t_var, f_var, ft_var in self.manual_rows:
            t_str  = t_var.get().strip()
            f_str  = f_var.get().strip()
            ft_str = ft_var.get().strip()
            if not t_str or not f_str:
                continue
            t = self._parse_sequence(t_str)
            f = self._parse_sequence(f_str)
            if len(t) >= 2 and len(f) >= 2:
                trials.append({"target": t, "foil": f, "foil_type": ft_str})

        return trials

    def _run_recognition(self):
        if not self.models:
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
            rec_results = run_recognition(self.models, trials, self.mapping,
                                          self.alphabet)
        except ValueError as e:
            messagebox.showerror("Encoding error", str(e))
            return

        self._show_recognition_results(rec_results)

    # ----------------------------------------------------------
    # Results display — training
    # ----------------------------------------------------------

    def _show_results(self, mean_log, trans, n_sim):
        inv = {v: k for k, v in self.mapping.items()}

        def decode(s):
            return "-".join(str(inv.get(c, c)) for c in s)

        # ── Learning curve tab ─────────────────────────────────
        for w in self.tab_curve.winfo_children():
            w.destroy()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_facecolor(WHITE)
        ax.set_facecolor(WHITE)
        ax.plot(mean_log, color=BLUE, linewidth=1.2)
        ax.set_xlabel("Training step", fontsize=10)
        ax.set_ylabel("Mean error (sum |target - output|)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.tab_curve)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        plt.close(fig)

        # ── Transitions tab (bar chart, top 30) ────────────────
        for w in self.tab_trans.winfo_children():
            w.destroy()
        if not trans:
            tk.Label(self.tab_trans, text="No transitions found.",
                     font=("Helvetica", 12), bg=WHITE, fg=MUTED
                     ).pack(expand=True)
        else:
            top = trans[:30]
            labels = [decode(u) for u, _ in top]
            values = [v for _, v in top]
            fig2, ax2 = plt.subplots(figsize=(6, max(3, len(labels) * 0.32)))
            fig2.patch.set_facecolor(WHITE)
            ax2.set_facecolor(WHITE)
            y = np.arange(len(labels))
            bars = ax2.barh(y, values, color=BLUE, height=0.6)
            ax2.set_yticks(y)
            ax2.set_yticklabels(labels, fontsize=10)
            ax2.set_xlabel("Mean predicted activation", fontsize=10)
            ax2.set_xlim(0, max(values) * 1.15 if values else 1)
            ax2.invert_yaxis()
            ax2.spines[["top", "right"]].set_visible(False)
            for bar, val in zip(bars, values):
                ax2.text(val + max(values) * 0.01, bar.get_y() + 0.3,
                         f"{val:.2f}", va="center", fontsize=8, color=MUTED)
            fig2.tight_layout()
            canvas2 = FigureCanvasTkAgg(fig2, master=self.tab_trans)
            canvas2.draw()
            canvas2.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
            plt.close(fig2)

        # ── Table tab ───────────────────────────────────────────
        for w in self.tab_tbl.winfo_children():
            w.destroy()
        cols = ("Bigram (encoded)", "Bigram (decoded)", "Mean activation")
        tv = ttk.Treeview(self.tab_tbl, columns=cols, show="headings", height=20)
        for col in cols:
            tv.heading(col, text=col)
            tv.column(col, width=200, anchor="center")
        for u, v in trans:
            tv.insert("", "end", values=(u, decode(u), f"{v:.4f}"))
        sb = ttk.Scrollbar(self.tab_tbl, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tv.pack(fill="both", expand=True, padx=10, pady=10)

        def export_tbl():
            path = filedialog.asksaveasfilename(
                defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if path:
                rows = [(u, decode(u), f"{v:.4f}") for u, v in trans]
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
                 f"{len(trans)} unique bigrams")

    # ----------------------------------------------------------
    # Results display — recognition
    # ----------------------------------------------------------

    def _show_recognition_results(self, rec_results: list):
        frame = self.recog_results_frame
        for w in frame.winfo_children():
            w.destroy()

        inv = {v: k for k, v in self.mapping.items()}

        def decode(s):
            return "-".join(str(inv.get(c, c)) for c in s)

        foil_types = sorted(set(r["foil_type"] for r in rec_results))

        overall = np.mean([r["model_correct"] for r in rec_results])
        summary = {ft: np.mean([r["model_correct"] for r in rec_results
                                if r["foil_type"] == ft])
                   for ft in foil_types}

        card_row = tk.Frame(frame, bg=WHITE)
        card_row.pack(fill="x", pady=(0, 10))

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

        chart_data = {"Overall": overall, **summary}
        fig, ax = plt.subplots(figsize=(5, 2.2))
        fig.patch.set_facecolor(WHITE)
        ax.set_facecolor(WHITE)
        x_labels = list(chart_data.keys())
        values = [v * 100 for v in chart_data.values()]
        bar_colors = [BLUE] + ["#7EA6D8"] * len(summary)
        bars = ax.bar(x_labels, values, color=bar_colors, width=0.5)
        ax.axhline(50, color=MUTED, linewidth=1, linestyle="--")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Model-correct (%)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1,
                    f"{bar.get_height():.1f}%",
                    ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        c = FigureCanvasTkAgg(fig, master=frame)
        c.draw()
        c.get_tk_widget().pack(fill="x", pady=(0, 10))
        plt.close(fig)

        tk.Frame(frame, height=1, bg=GRAY_BD).pack(fill="x", pady=(0, 6))
        tk.Label(frame, text="Per-trial detail",
                 font=("Helvetica", 10, "bold"), bg=WHITE, fg=MUTED
                 ).pack(anchor="w")

        col_ids = ("Target", "Foil", "Type", "Target score", "Foil score", "Correct")
        tv = ttk.Treeview(frame, columns=col_ids, show="headings", height=10)
        for cid, w in zip(col_ids, [110, 110, 90, 100, 100, 90]):
            tv.heading(cid, text=cid)
            tv.column(cid, width=w, anchor="center")

        for r in rec_results:
            ok = "✓" if r["model_correct"] >= 0.5 else "✗"
            tv.insert("", "end", values=(
                decode(r["target_encoded"]),
                decode(r["foil_encoded"]),
                r["foil_type"],
                f"{r['target_score']:.3f}",
                f"{r['foil_score']:.3f}",
                f"{ok} {r['model_correct']*100:.0f}%"
            ))
        sb = ttk.Scrollbar(frame, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", padx=(0, 4))
        tv.pack(fill="both", expand=True, pady=(0, 8))

        def export_rec():
            path = filedialog.asksaveasfilename(
                defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if path:
                rows = []
                for r in rec_results:
                    rows.append({
                        "target": decode(r["target_encoded"]),
                        "foil": decode(r["foil_encoded"]),
                        "foil_type": r["foil_type"],
                        "target_score": round(r["target_score"], 4),
                        "foil_score": round(r["foil_score"], 4),
                        "model_correct": round(r["model_correct"], 4),
                    })
                pd.DataFrame(rows).to_csv(path, index=False)
                messagebox.showinfo("Export", f"File saved:\n{path}")

        tk.Button(frame, text="💾  Export results as CSV",
                  font=("Helvetica", 10), bg=GRAY_BG, fg=TEXT,
                  relief="flat", bd=0, cursor="hand2",
                  highlightbackground=GRAY_BD, highlightthickness=1,
                  padx=8, pady=5, command=export_rec
                  ).pack(anchor="w", pady=(4, 4))

        self.nb.select(3)


# ============================================================
# 5. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    app = App()
    app.mainloop()
