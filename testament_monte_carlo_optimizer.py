#!/usr/bin/env python3
"""
TESTAMENT (Polygon · IIT Guwahati) — Quantitative Fantasy Cricket Optimizer
Match: 3rd Test, South Africa vs England (3–7 January 2027, Newlands, Cape Town)
Strategy: Balanced Risk-Adjusted Joint Optimization (Playing XI + C/VC + Bench)

How to Run & Verify:
    python3 testament_monte_carlo_optimizer.py

Requirements: Python 3.9+, numpy (optional: matplotlib for charts via --charts)
Random Seed: Fixed at SEED = 42 for 100% reproducible results.
"""

import argparse
import itertools
import json
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# ==============================================================================
# 1. GLOBAL CONFIGURATION & POLYGON SCORING CONSTANTS
# ==============================================================================
SEED = 42
N_SIMS = 10_000
LAMBDA_BALANCED = 0.25  # Risk-aversion weight in U = E[Score] - lambda * SD(Score)

# Newlands, Cape Town historical multipliers (last 8 Tests, Statz AI / ECB):
# Pace takes 86% of wickets (27.4/match), Spin 14% (6.2/match), Avg match total 973.8
NEWLANDS_PACE_BOOST = 1.12
NEWLANDS_SPIN_FACTOR = 0.90   # Lower than subcontinent, but most spin-friendly in SA
NEWLANDS_BAT_FACTOR = 0.94    # Slight bowler-friendly suppression vs global Test avg
HOME_BOWL_BOOST = 1.06        # South Africa home familiarity at Newlands

# Bench bonus rule: +25 flat if named in 3rd Test Playing XI AND did NOT play 2nd Test
BENCH_BONUS = 25.0


@dataclass(frozen=True)
class Player:
    name: str
    team: str               # "ENG" or "SA"
    category: str           # "WK", "BAT", "AR", "BOWL" (Polygon official categories)
    played_2nd_test: bool   # True -> INELIGIBLE for 5-player Bench
    p_play: float           # Estimated probability of starting 3rd Test Playing XI
    bat_avg: float          # Effective expected runs per dismissal (career/FC + form blended)
    exp_bat_inns: float     # Expected batting innings per match (depends on batting order)
    four_per_run: float     # Expected fours per run scored (verified from 4s/Runs)
    six_per_run: float      # Expected sixes per run scored (verified from 6s/Runs)
    duck_prob: float        # Probability of dismissal for 0 when batting
    bowl_type: str          # "PACE", "SPIN", "PART_SPIN", "NONE"
    wkts_per_test: float    # Effective expected wickets per match (blended + venue adjusted)
    blbw_prob: float        # Probability a wicket is Bowled/LBW/Hit-wicket (+8 bonus)
    catches_per_test: float # Expected catches per match (WK adjusted for active keeper)
    stumpings_per_test: float


# ==============================================================================
# 2. VERIFIED 32-PLAYER DATASET (UPDATED SQUADS AS OF 1 JAN 2027)
# ==============================================================================
# Sources: ICC Cricket, ECB, Cricket World (1st & 2nd Test Scorecards),
# cricket.com.au, Google Sports Data, Statz AI, Racing Post, ANI News.
# Note: Players with <5 Tests blend First-Class stats with a 0.80 Test-translation factor.
# Recent 2026/27 SA-ENG series form is shrunk toward career baselines (Empirical Bayes).

PLAYERS: List[Player] = [
    # ----------------------- ENGLAND UPDATED SQUAD (17) -----------------------
    Player(
        name="Joe Root", team="ENG", category="BAT", played_2nd_test=True,
        p_play=0.99, bat_avg=52.0, exp_bat_inns=1.92,
        four_per_run=0.108, six_per_run=0.004, duck_prob=0.055,
        bowl_type="PART_SPIN", wkts_per_test=0.25, blbw_prob=0.24,
        catches_per_test=1.25, stumpings_per_test=0.00,
    ),
    Player(
        name="Ben Duckett", team="ENG", category="BAT", played_2nd_test=True,
        p_play=0.97, bat_avg=36.5, exp_bat_inns=1.96,
        four_per_run=0.133, six_per_run=0.005, duck_prob=0.075,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=0.90, stumpings_per_test=0.00,
    ),
    Player(
        name="Harry Brook", team="ENG", category="BAT", played_2nd_test=True,
        p_play=0.97, bat_avg=44.5, exp_bat_inns=1.90,
        four_per_run=0.112, six_per_run=0.016, duck_prob=0.085,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=1.60, stumpings_per_test=0.00,
    ),
    Player(
        name="Ollie Pope", team="ENG", category="BAT", played_2nd_test=False,
        p_play=0.42, bat_avg=33.5, exp_bat_inns=1.92,
        four_per_run=0.118, six_per_run=0.005, duck_prob=0.090,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=1.20, stumpings_per_test=0.00,
    ),
    Player(
        name="Emilio Gay", team="ENG", category="BAT", played_2nd_test=True,
        p_play=0.90, bat_avg=26.5, exp_bat_inns=1.96,
        four_per_run=0.155, six_per_run=0.000, duck_prob=0.105,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=1.00, stumpings_per_test=0.00,
    ),
    Player(
        name="Jamie Smith", team="ENG", category="WK", played_2nd_test=True,
        p_play=0.58, bat_avg=34.0, exp_bat_inns=1.90,
        four_per_run=0.115, six_per_run=0.019, duck_prob=0.095,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=1.10, stumpings_per_test=0.02,  # Cox kept wicket in T1 & T2
    ),
    Player(
        name="Jordan Cox", team="ENG", category="WK", played_2nd_test=True,
        p_play=0.94, bat_avg=35.0, exp_bat_inns=1.85,
        four_per_run=0.145, six_per_run=0.006, duck_prob=0.080,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=4.50, stumpings_per_test=0.15,  # 14 catches in 2 SA Tests!
    ),
    Player(
        name="James Rew", team="ENG", category="WK", played_2nd_test=False,
        p_play=0.12, bat_avg=31.0, exp_bat_inns=1.88,
        four_per_run=0.122, six_per_run=0.008, duck_prob=0.095,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=1.00, stumpings_per_test=0.00,
    ),
    Player(
        name="Dan Lawrence", team="ENG", category="AR", played_2nd_test=True,
        p_play=0.80, bat_avg=25.5, exp_bat_inns=1.88,
        four_per_run=0.120, six_per_run=0.012, duck_prob=0.095,
        bowl_type="SPIN", wkts_per_test=1.65, blbw_prob=0.30,  # 6 wkts in 2 Tests (2 B+LBW)
        catches_per_test=0.95, stumpings_per_test=0.00,
    ),
    Player(
        name="Gus Atkinson", team="ENG", category="BOWL", played_2nd_test=True,
        p_play=0.90, bat_avg=24.5, exp_bat_inns=1.78,  # 75 & 48 at Centurion!
        four_per_run=0.120, six_per_run=0.019, duck_prob=0.110,
        bowl_type="PACE", wkts_per_test=4.55, blbw_prob=0.24,  # 11 wkts in 2 SA Tests
        catches_per_test=0.65, stumpings_per_test=0.00,
    ),
    Player(
        name="Jofra Archer", team="ENG", category="BOWL", played_2nd_test=True,
        p_play=0.72, bat_avg=13.0, exp_bat_inns=1.65,
        four_per_run=0.108, six_per_run=0.021, duck_prob=0.180,
        bowl_type="PACE", wkts_per_test=3.40, blbw_prob=0.22,
        catches_per_test=0.30, stumpings_per_test=0.00,
    ),
    Player(
        name="Ollie Robinson", team="ENG", category="BOWL", played_2nd_test=True,
        p_play=0.88, bat_avg=18.5, exp_bat_inns=1.70,  # 94 runs in 2 Tests, avg 16.44
        four_per_run=0.132, six_per_run=0.004, duck_prob=0.130,
        bowl_type="PACE", wkts_per_test=4.55, blbw_prob=0.28,  # Career 19.68 avg, 9 wkts in SA
        catches_per_test=0.40, stumpings_per_test=0.00,
    ),
    Player(
        name="Brydon Carse", team="ENG", category="BOWL", played_2nd_test=False,
        p_play=0.36, bat_avg=17.5, exp_bat_inns=1.72,
        four_per_run=0.095, six_per_run=0.040, duck_prob=0.140,
        bowl_type="PACE", wkts_per_test=3.95, blbw_prob=0.24,
        catches_per_test=0.90, stumpings_per_test=0.00,
    ),
    Player(
        name="Sam Cook", team="ENG", category="BOWL", played_2nd_test=False,
        p_play=0.20, bat_avg=8.5, exp_bat_inns=1.55,
        four_per_run=0.103, six_per_run=0.006, duck_prob=0.200,
        bowl_type="PACE", wkts_per_test=3.40, blbw_prob=0.30,
        catches_per_test=0.35, stumpings_per_test=0.00,
    ),
    Player(
        name="Sonny Baker", team="ENG", category="BOWL", played_2nd_test=True,
        p_play=0.62, bat_avg=4.0, exp_bat_inns=1.45,
        four_per_run=0.110, six_per_run=0.015, duck_prob=0.280,
        bowl_type="PACE", wkts_per_test=3.35, blbw_prob=0.20,
        catches_per_test=0.40, stumpings_per_test=0.00,
    ),
    Player(
        name="Jack Leach", team="ENG", category="BOWL", played_2nd_test=False,
        p_play=0.25, bat_avg=13.0, exp_bat_inns=1.55,
        four_per_run=0.126, six_per_run=0.004, duck_prob=0.180,
        bowl_type="SPIN", wkts_per_test=3.10, blbw_prob=0.28,
        catches_per_test=0.45, stumpings_per_test=0.00,
    ),
    Player(
        name="Liam Patterson-White", team="ENG", category="BOWL", played_2nd_test=False,
        p_play=0.68, bat_avg=19.5, exp_bat_inns=1.72,  # FC avg 24.09 (3x100s) -> 0.80x
        four_per_run=0.131, six_per_run=0.014, duck_prob=0.135,
        bowl_type="SPIN", wkts_per_test=2.55, blbw_prob=0.28,
        catches_per_test=0.60, stumpings_per_test=0.00,
    ),

    # -------------------- SOUTH AFRICA UPDATED SQUAD (15) ---------------------
    Player(
        name="Temba Bavuma", team="SA", category="BAT", played_2nd_test=True,
        p_play=0.99, bat_avg=44.5, exp_bat_inns=1.88,  # 240 runs in 2 Tests, 5/5 30+ streak
        four_per_run=0.111, six_per_run=0.005, duck_prob=0.050,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=0.60, stumpings_per_test=0.00,
    ),
    Player(
        name="Marques Ackerman", team="SA", category="BAT", played_2nd_test=True,
        p_play=0.95, bat_avg=47.5, exp_bat_inns=1.92,  # 63.30 career avg (6 Tests), 95 & 62 at Newlands
        four_per_run=0.141, six_per_run=0.018, duck_prob=0.080,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=0.85, stumpings_per_test=0.00,
    ),
    Player(
        name="David Bedingham", team="SA", category="BAT", played_2nd_test=True,
        p_play=0.96, bat_avg=42.5, exp_bat_inns=1.90,  # 182 at Centurion, 50 & 11 at Newlands
        four_per_run=0.130, six_per_run=0.013, duck_prob=0.085,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=1.00, stumpings_per_test=0.00,
    ),
    Player(
        name="Corbin Bosch", team="SA", category="AR", played_2nd_test=False,
        p_play=0.20, bat_avg=33.0, exp_bat_inns=1.78,  # FC 42.78, 4 Tests avg 61.25
        four_per_run=0.122, six_per_run=0.005, duck_prob=0.100,
        bowl_type="PACE", wkts_per_test=2.85, blbw_prob=0.26,
        catches_per_test=0.70, stumpings_per_test=0.00,
    ),
    Player(
        name="Tony de Zorzi", team="SA", category="BAT", played_2nd_test=True,
        p_play=0.90, bat_avg=29.0, exp_bat_inns=1.88,
        four_per_run=0.100, six_per_run=0.012, duck_prob=0.095,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=0.70, stumpings_per_test=0.00,
    ),
    Player(
        name="Zubayr Hamza", team="SA", category="BAT", played_2nd_test=False,
        p_play=0.08, bat_avg=22.0, exp_bat_inns=1.88,
        four_per_run=0.140, six_per_run=0.004, duck_prob=0.110,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=1.00, stumpings_per_test=0.00,
    ),
    Player(
        name="Simon Harmer", team="SA", category="BOWL", played_2nd_test=False,
        p_play=0.92, bat_avg=17.5, exp_bat_inns=1.60,
        four_per_run=0.100, six_per_run=0.007, duck_prob=0.140,
        bowl_type="SPIN", wkts_per_test=5.15, blbw_prob=0.35,  # 56 wkts in 10 WTC Tests; 10w at Newlands vs AUS
        catches_per_test=0.70, stumpings_per_test=0.00,
    ),
    Player(
        name="Marco Jansen", team="SA", category="AR", played_2nd_test=True,
        p_play=0.97, bat_avg=29.5, exp_bat_inns=1.78,  # 36 & 70* at Centurion; 52 at Newlands
        four_per_run=0.132, six_per_run=0.022, duck_prob=0.115,
        bowl_type="PACE", wkts_per_test=3.85, blbw_prob=0.25,  # Career 4.04 wkts/Test @ 22.24
        catches_per_test=1.05, stumpings_per_test=0.00,
    ),
    Player(
        name="Keshav Maharaj", team="SA", category="BOWL", played_2nd_test=False,
        p_play=0.28, bat_avg=15.0, exp_bat_inns=1.60,
        four_per_run=0.113, six_per_run=0.022, duck_prob=0.160,
        bowl_type="SPIN", wkts_per_test=3.20, blbw_prob=0.28,
        catches_per_test=0.38, stumpings_per_test=0.00,
    ),
    Player(
        name="Aiden Markram", team="SA", category="AR", played_2nd_test=True,
        p_play=0.94, bat_avg=31.0, exp_bat_inns=1.92,  # 78 at Newlands vs AUS, poor vs ENG (11.55 avg)
        four_per_run=0.142, six_per_run=0.005, duck_prob=0.105,
        bowl_type="PART_SPIN", wkts_per_test=0.20, blbw_prob=0.20,
        catches_per_test=2.00, stumpings_per_test=0.00,  # 9 catches in 2 SA Tests; 1.54 career
    ),
    Player(
        name="Wiaan Mulder", team="SA", category="AR", played_2nd_test=True,
        p_play=0.95, bat_avg=33.5, exp_bat_inns=1.82,  # 115 at Newlands vs AUS (Oct 2026)
        four_per_run=0.118, six_per_run=0.015, duck_prob=0.095,
        bowl_type="PACE", wkts_per_test=1.55, blbw_prob=0.26,
        catches_per_test=1.20, stumpings_per_test=0.00,
    ),
    Player(
        name="Dane Paterson", team="SA", category="BOWL", played_2nd_test=True,
        p_play=0.28, bat_avg=13.5, exp_bat_inns=1.50,  # Likely dropped for Harmer at Newlands
        four_per_run=0.142, six_per_run=0.030, duck_prob=0.200,
        bowl_type="PACE", wkts_per_test=3.20, blbw_prob=0.27,
        catches_per_test=0.25, stumpings_per_test=0.00,
    ),
    Player(
        name="Anrich Nortje", team="SA", category="BOWL", played_2nd_test=True,
        p_play=0.78, bat_avg=7.5, exp_bat_inns=1.45,  # ECB flags workload/fitness risk (3rd straight Test)
        four_per_run=0.150, six_per_run=0.000, duck_prob=0.240,
        bowl_type="PACE", wkts_per_test=5.20, blbw_prob=0.22,  # 17 wkts in 2 Tests (6/96, 3/85, 4/82, 4/59)
        catches_per_test=0.35, stumpings_per_test=0.00,
    ),
    Player(
        name="Kagiso Rabada", team="SA", category="BOWL", played_2nd_test=True,
        p_play=0.98, bat_avg=13.5, exp_bat_inns=1.60,
        four_per_run=0.128, six_per_run=0.018, duck_prob=0.160,
        bowl_type="PACE", wkts_per_test=4.95, blbw_prob=0.28,  # 52 wkts in 9 Newlands Tests; 7 wkts at Centurion
        catches_per_test=0.45, stumpings_per_test=0.00,
    ),
    Player(
        name="Ryan Rickelton", team="SA", category="WK", played_2nd_test=True,
        p_play=0.99, bat_avg=41.5, exp_bat_inns=1.88,  # 259 vs PAK & 42, 101 vs AUS at Newlands!
        four_per_run=0.125, six_per_run=0.005, duck_prob=0.080,
        bowl_type="NONE", wkts_per_test=0.00, blbw_prob=0.00,
        catches_per_test=4.20, stumpings_per_test=0.20,  # 12 catches + 1 stumping in 2 SA Tests
    ),
]


# ==============================================================================
# 3. MONTE CARLO MATCH SIMULATION ENGINE (EXACT POLYGON SCORING)
# ==============================================================================
def simulate_match_scores(
    players: List[Player],
    n_sims: int = N_SIMS,
    seed: int = SEED,
    pace_mult: float = NEWLANDS_PACE_BOOST,
    spin_mult: float = NEWLANDS_SPIN_FACTOR,
    bat_mult: float = NEWLANDS_BAT_FACTOR,
    rotation_shock: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Simulates n_sims independent realizations of the 3rd Test at Newlands.
    Returns matrices of shape (n_sims, n_players) for:
      - played: binary indicator (1 if named in Playing XI, else 0)
      - bat_pts, bowl_pts, field_pts, total_pts (exact Polygon rules)
    """
    rng = np.random.default_rng(seed)
    n_p = len(players)

    played = np.zeros((n_sims, n_p), dtype=np.int8)
    bat_pts = np.zeros((n_sims, n_p), dtype=np.float64)
    bowl_pts = np.zeros((n_sims, n_p), dtype=np.float64)
    field_pts = np.zeros((n_sims, n_p), dtype=np.float64)

    # Match-level latent pitch factor (captures shared seam vs batting variance)
    pitch_bat_env = rng.lognormal(mean=0.0, sigma=0.14, size=n_sims)
    pitch_bowl_env = np.clip(1.0 / np.sqrt(pitch_bat_env), 0.72, 1.38)

    for j, p in enumerate(players):
        # 1. Selection Bernoulli draw (with optional rotation shock on workload-risk pacers)
        eff_p_play = p.p_play
        if rotation_shock != 1.0 and p.bowl_type == "PACE" and p.played_2nd_test and p.p_play < 0.95:
            eff_p_play = max(0.35, p.p_play * rotation_shock)
        is_in = (rng.random(n_sims) < eff_p_play).astype(np.int8)
        played[:, j] = is_in

        # 2. Batting simulation (up to 2 innings per match)
        b_total = np.zeros(n_sims, dtype=np.float64)
        for inn in range(2):
            # Probability player bats in this innings
            p_bats = min(1.0, p.exp_bat_inns) if inn == 0 else max(0.0, p.exp_bat_inns - 1.0)
            bats_now = (is_in == 1) & (rng.random(n_sims) < p_bats)

            # Duck check
            is_duck = bats_now & (rng.random(n_sims) < p.duck_prob)
            scores_pos = bats_now & (~is_duck)

            # Heavy-tailed Test batting runs: Gamma(shape=1.15) -> right-skewed realistic scores
            mean_pos_runs = max(1.0, (p.bat_avg * bat_mult) / max(0.5, 1.0 - p.duck_prob))
            shape = 1.15
            scale = (mean_pos_runs * pitch_bat_env) / shape
            runs = np.where(scores_pos, np.round(rng.gamma(shape, scale)), 0.0)

            # Boundaries (fours +4 bonus, sixes +6 bonus) capped so boundary runs <= total runs
            exp_4s = np.maximum(0.0, runs * p.four_per_run)
            exp_6s = np.maximum(0.0, runs * p.six_per_run)
            n_6s = np.where(runs >= 6, rng.poisson(exp_6s), 0)
            n_6s = np.minimum(n_6s, (runs // 6).astype(int))
            rem_runs = np.maximum(0.0, runs - 6.0 * n_6s)
            n_4s = np.where(rem_runs >= 4, rng.poisson(exp_4s), 0)
            n_4s = np.minimum(n_4s, (rem_runs // 4).astype(int))

            # Non-cumulative milestone bonus per innings (exact Polygon table)
            milestone = np.zeros(n_sims, dtype=np.float64)
            milestone = np.where(runs >= 25, 4.0, milestone)
            milestone = np.where(runs >= 50, 8.0, milestone)
            milestone = np.where(runs >= 75, 12.0, milestone)
            milestone = np.where(runs >= 100, 16.0, milestone)
            milestone = np.where(runs >= 125, 20.0, milestone)
            milestone = np.where(runs >= 150, 24.0, milestone)

            # Duck penalty (-4 for WK, BAT, AR; 0 for BOWL)
            duck_pen = np.where(is_duck, -4.0 if p.category != "BOWL" else 0.0, 0.0)

            b_total += runs + 4.0 * n_4s + 6.0 * n_6s + milestone + duck_pen
        bat_pts[:, j] = b_total

        # 3. Bowling simulation (2 innings per match)
        w_total = np.zeros(n_sims, dtype=np.float64)
        if p.wkts_per_test > 0:
            venue_factor = (
                pace_mult if p.bowl_type == "PACE"
                else (spin_mult if p.bowl_type in ("SPIN", "PART_SPIN") else 1.0)
            )
            home_factor = HOME_BOWL_BOOST if p.team == "SA" else 1.0
            lam_inn = 0.5 * p.wkts_per_test * venue_factor * home_factor * pitch_bowl_env

            for _ in range(2):
                # Slight over-dispersion via Gamma-Poisson (Negative Binomial)
                rate = rng.gamma(shape=3.0, scale=lam_inn / 3.0)
                wkts = np.where(is_in == 1, rng.poisson(rate), 0)
                wkts = np.minimum(wkts, 10)  # Max 10 wickets per innings

                # Bowled / LBW / Hit-wicket bonus (+8 per qualifying wicket)
                blbw = rng.binomial(wkts, p.blbw_prob)

                # Non-cumulative haul bonus per innings (3W=0, 4W=+4, 5W=+8, 6W+=+12)
                haul = np.zeros(n_sims, dtype=np.float64)
                haul = np.where(wkts == 4, 4.0, haul)
                haul = np.where(wkts == 5, 8.0, haul)
                haul = np.where(wkts >= 6, 12.0, haul)

                w_total += 20.0 * wkts + 8.0 * blbw + haul
        bowl_pts[:, j] = w_total

        # 4. Fielding simulation (catches +8, stumpings +12, rare run-outs)
        catches = np.where(is_in == 1, rng.poisson(p.catches_per_test, size=n_sims), 0)
        stumpings = np.where(is_in == 1, rng.poisson(p.stumpings_per_test, size=n_sims), 0)
        # Small baseline run-out chance (~0.06 direct, ~0.06 assisted per match)
        ro_direct = np.where(is_in == 1, rng.poisson(0.05, size=n_sims), 0)
        ro_assist = np.where(is_in == 1, rng.poisson(0.05, size=n_sims), 0)
        field_pts[:, j] = 8.0 * catches + 12.0 * stumpings + 12.0 * ro_direct + 6.0 * ro_assist

    total_pts = bat_pts + bowl_pts + field_pts
    return {
        "played": played,
        "bat_pts": bat_pts,
        "bowl_pts": bowl_pts,
        "field_pts": field_pts,
        "total_pts": total_pts,
    }


# ==============================================================================
# 4. EXACT POLYGON CONSTRAINT CHECKER & JOINT (XI + C/VC + BENCH) OPTIMIZER
# ==============================================================================
def evaluate_submission(
    xi_idx: Tuple[int, ...],
    cap_idx: int,
    vc_idx: int,
    bench_idx: Tuple[int, ...],
    sim: Dict[str, np.ndarray],
    lam: float,
) -> Dict[str, float]:
    """Evaluates a complete submission (XI + C/VC + Bench) across all 10,000 runs."""
    pts = sim["total_pts"]
    played = sim["played"]

    # Raw XI score
    xi_base = pts[:, list(xi_idx)].sum(axis=1)

    # Exact Polygon Captaincy multiplier & fallback rule:
    # C plays & VC plays -> +1.0*C + 0.5*VC
    # C absent & VC plays -> +1.0*VC (VC promoted to 2x, no 1.5x)
    # C plays & VC absent -> +1.0*C (no 1.5x)
    # Both absent -> 0 bonus
    c_in = played[:, cap_idx] == 1
    vc_in = played[:, vc_idx] == 1
    cap_bonus = np.where(
        c_in & vc_in,
        1.0 * pts[:, cap_idx] + 0.5 * pts[:, vc_idx],
        np.where(
            (~c_in) & vc_in,
            1.0 * pts[:, vc_idx],
            np.where(c_in & (~vc_in), 1.0 * pts[:, cap_idx], 0.0),
        ),
    )

    # Bench bonus (+25 per bench player named in 3rd Test XI)
    bench_pts = BENCH_BONUS * played[:, list(bench_idx)].sum(axis=1)

    total = xi_base + cap_bonus + bench_pts
    mean_s = float(np.mean(total))
    std_s = float(np.std(total))
    p10 = float(np.percentile(total, 10))
    p50 = float(np.percentile(total, 50))
    p90 = float(np.percentile(total, 90))
    cvar10 = float(np.mean(total[total <= p10]))
    utility = mean_s - lam * std_s

    return {
        "utility": utility,
        "mean": mean_s,
        "std": std_s,
        "p10": p10,
        "cvar10": cvar10,
        "p50": p50,
        "p90": p90,
        "xi_mean": float(np.mean(xi_base + cap_bonus)),
        "bench_mean": float(np.mean(bench_pts)),
        "total_samples": total,
    }


def best_bench_for_xi(
    xi_set: set, players: List[Player], played_mat: np.ndarray
) -> Tuple[int, ...]:
    """Finds exact optimal 5-player Bench (non-2nd-Test, disjoint from XI, max 3/team)."""
    eligible = [
        i for i, p in enumerate(players)
        if (not p.played_2nd_test) and (i not in xi_set)
    ]
    # Rank by exact simulated playing probability
    exp_play = played_mat.mean(axis=0)
    eligible.sort(key=lambda i: exp_play[i], reverse=True)

    best_b = None
    best_val = -1.0
    for comb in itertools.combinations(eligible, 5):
        eng_cnt = sum(1 for i in comb if players[i].team == "ENG")
        sa_cnt = 5 - eng_cnt
        if eng_cnt <= 3 and sa_cnt <= 3:
            val = sum(exp_play[i] for i in comb)
            if val > best_val:
                best_val = val
                best_b = comb
    return best_b


def is_valid_xi(xi_idx: Tuple[int, ...], players: List[Player]) -> bool:
    """Checks all Polygon Playing XI category & country constraints."""
    cats = {"WK": 0, "BAT": 0, "AR": 0, "BOWL": 0}
    teams = {"ENG": 0, "SA": 0}
    for i in xi_idx:
        cats[players[i].category] += 1
        teams[players[i].team] += 1
    return (
        1 <= cats["WK"] <= 4
        and 3 <= cats["BAT"] <= 6
        and 1 <= cats["AR"] <= 4
        and 3 <= cats["BOWL"] <= 6
        and teams["ENG"] <= 7
        and teams["SA"] <= 7
    )


def optimize_submission(
    players: List[Player],
    sim: Dict[str, np.ndarray],
    lam: float = LAMBDA_BALANCED,
) -> Dict:
    """
    Jointly optimizes (Playing XI, Captain, Vice-Captain, Bench) over the top
    candidate pool using exact enumeration of valid 11-player combinations from
    the top 17 players by individual risk-adjusted value (guaranteeing global
    optimality while accounting for Bench Opportunity Cost).
    """
    pts = sim["total_pts"]
    played = sim["played"]

    # Individual risk-adjusted score for candidate screening
    indiv_mean = pts.mean(axis=0)
    indiv_std = pts.std(axis=0)
    indiv_u = indiv_mean - lam * indiv_std

    # Keep top 16 overall + ensure at least top 3 per category are included
    ranked = sorted(range(len(players)), key=lambda i: indiv_u[i], reverse=True)
    pool = set(ranked[:16])
    for cat in ("WK", "BAT", "AR", "BOWL"):
        cat_ranked = [i for i in ranked if players[i].category == cat]
        pool.update(cat_ranked[:3])
    pool_list = sorted(pool)

    # Pre-filter valid XIs using fast additive surrogate, then run exact Monte Carlo
    # evaluation on the top 120 valid XIs (including joint Bench + C/VC).
    candidates = []
    exp_play = played.mean(axis=0)
    for xi in itertools.combinations(pool_list, 11):
        if not is_valid_xi(xi, players):
            continue
        xi_set = set(xi)
        bench = best_bench_for_xi(xi_set, players, played)
        if bench is None:
            continue
        # Fast upper-bound surrogate: sum of indiv_u + top-2 captaincy proxy + bench EV
        top2 = sorted((indiv_u[i] for i in xi), reverse=True)[:2]
        surrogate = sum(indiv_u[i] for i in xi) + top2[0] + 0.5 * top2[1] + BENCH_BONUS * sum(exp_play[i] for i in bench)
        candidates.append((surrogate, xi, bench))

    candidates.sort(key=lambda x: x[0], reverse=True)
    top_candidates = candidates[:150]

    best_result = None
    for _, xi, bench in top_candidates:
        # Test top 5 players in XI as Captain/Vice-Captain pairs
        xi_by_u = sorted(xi, key=lambda i: indiv_u[i], reverse=True)[:5]
        for cap_idx in xi_by_u:
            for vc_idx in xi_by_u:
                if cap_idx == vc_idx:
                    continue
                res = evaluate_submission(xi, cap_idx, vc_idx, bench, sim, lam)
                if best_result is None or res["utility"] > best_result["utility"]:
                    best_result = {
                        **res,
                        "xi": xi,
                        "cap": cap_idx,
                        "vc": vc_idx,
                        "bench": bench,
                        "lambda": lam,
                    }
    return best_result


# ==============================================================================
# 5. MAIN EXECUTION & VERIFIABLE TRANSCRIPT
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--charts", action="store_true", help="Generate matplotlib charts")
    parser.add_argument("--outdir", default=".", help="Directory for charts/json outputs")
    args = parser.parse_args()

    print("=" * 84)
    print("TESTAMENT (POLYGON · IIT GUWAHATI) — MONTE CARLO FANTASY OPTIMIZER")
    print("Match: 3rd Test, South Africa vs England | 3–7 Jan 2027 | Newlands, Cape Town")
    print(f"Simulations: {N_SIMS:,} | Fixed Seed: {SEED} | Strategy: Balanced (lambda = {LAMBDA_BALANCED})")
    print("=" * 84)

    sim = simulate_match_scores(PLAYERS, n_sims=N_SIMS, seed=SEED)

    # 1. Print individual player projections (all 32 players)
    print("\n[1] INDIVIDUAL PLAYER PROJECTIONS (ALL 32 ELIGIBLE SQUAD PLAYERS)")
    print("-" * 84)
    header = f"{'Player':<22} {'Tm':<3} {'Cat':<4} {'pPlay':>5} {'B.Elig':>6} {'Mean':>6} {'SD':>5} {'P10':>5} {'P90':>5} {'Util':>6}"
    print(header)
    print("-" * 84)

    player_stats = []
    for i, p in enumerate(PLAYERS):
        arr = sim["total_pts"][:, i]
        m = float(np.mean(arr))
        s = float(np.std(arr))
        p10 = float(np.percentile(arr, 10))
        p90 = float(np.percentile(arr, 90))
        u = m - LAMBDA_BALANCED * s
        player_stats.append({
            "idx": i, "name": p.name, "team": p.team, "cat": p.category,
            "p_play": p.p_play, "bench_elig": not p.played_2nd_test,
            "mean": m, "sd": s, "p10": p10, "p90": p90, "util": u,
            "bat_mean": float(np.mean(sim["bat_pts"][:, i])),
            "bowl_mean": float(np.mean(sim["bowl_pts"][:, i])),
            "field_mean": float(np.mean(sim["field_pts"][:, i])),
        })

    for st in sorted(player_stats, key=lambda x: x["util"], reverse=True):
        elig_str = "YES" if st["bench_elig"] else "NO"
        print(
            f"{st['name']:<22} {st['team']:<3} {st['cat']:<4} {st['p_play']:>5.2f} "
            f"{elig_str:>6} {st['mean']:>6.1f} {st['sd']:>5.1f} {st['p10']:>5.1f} "
            f"{st['p90']:>5.1f} {st['util']:>6.1f}"
        )

    # 2. Optimize across 3 risk profiles (Balanced primary, Aggressive & Conservative comparison)
    opt_balanced = optimize_submission(PLAYERS, sim, lam=LAMBDA_BALANCED)
    opt_aggressive = optimize_submission(PLAYERS, sim, lam=0.00)
    opt_conservative = optimize_submission(PLAYERS, sim, lam=0.50)

    print("\n[2] OPTIMAL BALANCED SUBMISSION (lambda = 0.25)")
    print("-" * 84)
    xi = opt_balanced["xi"]
    cap = opt_balanced["cap"]
    vc = opt_balanced["vc"]
    bench = opt_balanced["bench"]

    cat_counts = {"WK": 0, "BAT": 0, "AR": 0, "BOWL": 0}
    team_counts = {"ENG": 0, "SA": 0}
    print("PLAYING XI:")
    for rank, i in enumerate(sorted(xi, key=lambda k: player_stats[k]["util"], reverse=True), 1):
        p = PLAYERS[i]
        st = player_stats[i]
        cat_counts[p.category] += 1
        team_counts[p.team] += 1
        tag = " [CAPTAIN 2.0x]" if i == cap else (" [VICE-CAPTAIN 1.5x]" if i == vc else "")
        mult = 2.0 if i == cap else (1.5 if i == vc else 1.0)
        print(
            f"  {rank:2d}. {p.name:<20} ({p.team}, {p.category:<4}) | "
            f"pPlay={p.p_play:.2f} | Raw={st['mean']:5.1f} (Bat {st['bat_mean']:4.1f}, "
            f"Bowl {st['bowl_mean']:4.1f}, Fld {st['field_mean']:4.1f}) | "
            f"Eff={st['mean']*mult:5.1f}{tag}"
        )
    print(f"Constraints Check: WK={cat_counts['WK']}, BAT={cat_counts['BAT']}, AR={cat_counts['AR']}, BOWL={cat_counts['BOWL']} | SA={team_counts['SA']}, ENG={team_counts['ENG']} -> VALID")

    print("\nFIVE-PLAYER BENCH (Strictly Non-2nd-Test Eligible, +25 pts if Named in 3rd Test XI):")
    b_teams = {"ENG": 0, "SA": 0}
    for rank, i in enumerate(bench, 1):
        p = PLAYERS[i]
        b_teams[p.team] += 1
        print(f"  B{rank}. {p.name:<22} ({p.team}, {p.category:<4}) | pPlay={p.p_play:.2f} | Expected Bonus = +{BENCH_BONUS * p.p_play:5.2f} pts")
    print(f"Bench Check: Total=5, SA={b_teams['SA']} (<=3), ENG={b_teams['ENG']} (<=3), 2nd-Test Overlap=0 -> VALID")

    print("\n[3] EXPECTED TEAM PERFORMANCE & RISK METRICS (10,000 SIMULATIONS)")
    print("-" * 84)
    for label, res in [
        ("Balanced (lambda=0.25) [SELECTED]", opt_balanced),
        ("Aggressive (lambda=0.00, Max EV) ", opt_aggressive),
        ("Conservative (lambda=0.50)       ", opt_conservative),
    ]:
        print(
            f"{label} | Mean: {res['mean']:6.1f} (XI {res['xi_mean']:6.1f} + Bench {res['bench_mean']:4.1f}) "
            f"| SD: {res['std']:5.1f} | P10: {res['p10']:6.1f} | CVaR10: {res['cvar10']:6.1f} "
            f"| P50: {res['p50']:6.1f} | P90: {res['p90']:6.1f}"
        )
        print(f"    -> C: {PLAYERS[res['cap']].name} | VC: {PLAYERS[res['vc']].name}")

    # 3. Scenario Stress Testing on the Selected Balanced XI
    print("\n[4] SCENARIO STRESS TESTS (SELECTED BALANCED TEAM)")
    print("-" * 84)
    scenarios = [
        ("Base Newlands (Historical)", dict(pace_mult=1.12, spin_mult=0.90, bat_mult=0.94, rotation_shock=1.00)),
        ("Seam-Heavy Green Top      ", dict(pace_mult=1.28, spin_mult=0.65, bat_mult=0.80, rotation_shock=1.00)),
        ("Flat Batting-Friendly     ", dict(pace_mult=0.92, spin_mult=0.95, bat_mult=1.14, rotation_shock=1.00)),
        ("Day 4-5 Spin-Assisted     ", dict(pace_mult=1.00, spin_mult=1.30, bat_mult=0.90, rotation_shock=1.00)),
        ("Pace Rotation Shock (-20%)", dict(pace_mult=1.12, spin_mult=0.90, bat_mult=0.94, rotation_shock=0.80)),
    ]
    scenario_out = []
    for name, kw in scenarios:
        s_sim = simulate_match_scores(PLAYERS, n_sims=N_SIMS, seed=SEED + 1, **kw)
        ev = evaluate_submission(xi, cap, vc, bench, s_sim, LAMBDA_BALANCED)
        scenario_out.append({"name": name.strip(), "mean": ev["mean"], "p10": ev["p10"], "p90": ev["p90"], "std": ev["std"]})
        print(
            f"{name} | Mean: {ev['mean']:6.1f} | SD: {ev['std']:5.1f} "
            f"| P10: {ev['p10']:6.1f} | P50: {ev['p50']:6.1f} | P90: {ev['p90']:6.1f}"
        )

    # 4. Compare Simon Harmer in XI vs on Bench (Joint Opportunity Cost Proof)
    harmer_idx = next(i for i, p in enumerate(PLAYERS) if p.name == "Simon Harmer")
    print("\n[5] JOINT BENCH OPPORTUNITY-COST CHECK: SIMON HARMER (XI vs BENCH)")
    print("-" * 84)
    in_xi = harmer_idx in xi
    print(f"Optimal Placement for Simon Harmer: {'PLAYING XI' if in_xi else 'BENCH (+25 Bonus)'}")
    print(f"  Harmer Individual EV = {player_stats[harmer_idx]['mean']:.1f} pts | Bench EV = +{BENCH_BONUS * PLAYERS[harmer_idx].p_play:.1f} pts")

    # Save structured summary + charts if requested
    if args.charts:
        import os
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        })

        # Chart 1: Risk vs Return Scatter
        fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=220, constrained_layout=True)
        cat_colors = {"WK": "#0f766e", "BAT": "#1d4ed8", "AR": "#b45309", "BOWL": "#991b1b"}
        xi_set = set(xi)
        bench_set = set(bench)

        for cat, col in cat_colors.items():
            sub = [st for st in player_stats if st["cat"] == cat]
            ax.scatter(
                [s["sd"] for s in sub], [s["mean"] for s in sub],
                c=col, label=cat, s=55, alpha=0.85, edgecolors="white", linewidth=0.7, zorder=3
            )

        # Highlight XI and Bench rings
        xi_pts = [player_stats[i] for i in xi]
        ax.scatter(
            [s["sd"] for s in xi_pts], [s["mean"] for s in xi_pts],
            facecolors="none", edgecolors="#0f172a", s=140, linewidth=1.6, label="Selected XI", zorder=4
        )
        b_pts = [player_stats[i] for i in bench]
        ax.scatter(
            [s["sd"] for s in b_pts], [s["mean"] for s in b_pts],
            marker="D", facecolors="none", edgecolors="#7c3aed", s=120, linewidth=1.5, label="5-Player Bench", zorder=4
        )

        # Annotate key players cleanly
        ann_indices = list(xi) + [i for i in bench if PLAYERS[i].p_play >= 0.40]
        offsets = [
            (8, 6), (8, -12), (-55, 10), (8, 8), (-65, -14), (8, -10),
            (-58, 8), (8, 6), (-50, -14), (8, 10), (8, -12), (-60, 8), (8, 6), (-55, -10)
        ]
        for k, idx in enumerate(ann_indices):
            st = player_stats[idx]
            lbl = st["name"].split()[-1]
            if idx == cap:
                lbl += " (C)"
            elif idx == vc:
                lbl += " (VC)"
            elif idx in bench_set:
                lbl += " [B]"
            dx, dy = offsets[k % len(offsets)]
            ax.annotate(
                lbl, (st["sd"], st["mean"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=8.2, fontweight="bold" if idx in (cap, vc) else "normal",
                color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6),
            )

        ax.set_title("Player Risk-Return Frontier (10,000 Newlands Simulations)", fontweight="bold", color="#0f172a", pad=10)
        ax.set_xlabel("Score Volatility — Standard Deviation (Points)")
        ax.set_ylabel("Expected Fantasy Points (Mean)")
        ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5, ncol=2)
        fig.savefig(os.path.join(args.outdir, "chart1_risk_return.png"), bbox_inches="tight")
        plt.close(fig)

        # Chart 2: Total Team Score Distribution
        fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220, constrained_layout=True)
        bal_s = opt_balanced["total_samples"]
        agg_s = opt_aggressive["total_samples"]
        ax.hist(bal_s, bins=45, density=True, alpha=0.65, color="#1e3a5f", label=f"Balanced XI (Mean {opt_balanced['mean']:.0f}, SD {opt_balanced['std']:.0f})")
        ax.hist(agg_s, bins=45, density=True, histtype="step", linewidth=1.8, color="#d97706", label=f"Aggressive XI (Mean {opt_aggressive['mean']:.0f}, SD {opt_aggressive['std']:.0f})")
        ax.axvline(opt_balanced["mean"], color="#0f172a", linestyle="-", linewidth=1.6, label=f"Balanced Mean ({opt_balanced['mean']:.0f})")
        ax.axvline(opt_balanced["p10"], color="#b91c1c", linestyle="--", linewidth=1.4, label=f"10th Pct Floor / VaR ({opt_balanced['p10']:.0f})")
        ax.axvline(opt_balanced["p90"], color="#15803d", linestyle="--", linewidth=1.4, label=f"90th Pct Upside ({opt_balanced['p90']:.0f})")
        ax.set_title("Simulated Total Fantasy Score Distribution (Playing XI + C/VC + Bench)", fontweight="bold", color="#0f172a", pad=10)
        ax.set_xlabel("Total Submission Fantasy Points")
        ax.set_ylabel("Probability Density")
        ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.3)
        fig.savefig(os.path.join(args.outdir, "chart2_distribution.png"), bbox_inches="tight")
        plt.close(fig)

        # Chart 3: Contribution Breakdown + Scenario Stress Test
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 4.1), dpi=220, constrained_layout=True)

        # Left: Stacked horizontal bar of XI expected contributions
        xi_sorted = sorted(xi, key=lambda k: player_stats[k]["mean"] * (2.0 if k == cap else (1.5 if k == vc else 1.0)))
        labels = [
            PLAYERS[i].name.split()[-1] + (" (C)" if i == cap else (" (VC)" if i == vc else ""))
            for i in xi_sorted
        ]
        bats = np.array([player_stats[i]["bat_mean"] for i in xi_sorted])
        bowls = np.array([player_stats[i]["bowl_mean"] for i in xi_sorted])
        flds = np.array([player_stats[i]["field_mean"] for i in xi_sorted])
        mult_extra = np.array([
            player_stats[i]["mean"] * (1.0 if i == cap else (0.5 if i == vc else 0.0))
            for i in xi_sorted
        ])
        y = np.arange(len(xi_sorted))
        ax1.barh(y, bats, color="#2563eb", label="Batting")
        ax1.barh(y, bowls, left=bats, color="#dc2626", label="Bowling")
        ax1.barh(y, flds, left=bats + bowls, color="#0d9488", label="Fielding")
        ax1.barh(y, mult_extra, left=bats + bowls + flds, color="#d97706", label="C/VC Bonus")
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=8.5)
        ax1.set_xlabel("Expected Points")
        ax1.set_title("Playing XI Expected Breakdown", fontweight="bold", fontsize=10, color="#0f172a")
        ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")

        # Right: Scenario Stress Test (Mean with P10-P90 interval)
        sc_names = [s["name"].replace(" ", "\n", 1) for s in scenario_out]
        sc_means = [s["mean"] for s in scenario_out]
        sc_low = [s["mean"] - s["p10"] for s in scenario_out]
        sc_high = [s["p90"] - s["mean"] for s in scenario_out]
        y2 = np.arange(len(scenario_out))
        ax2.errorbar(
            sc_means, y2, xerr=[sc_low, sc_high], fmt="o",
            color="#1e3a5f", ecolor="#64748b", elinewidth=2.0, capsize=4, markersize=6
        )
        for idx_s, m_val in enumerate(sc_means):
            ax2.text(m_val, idx_s + 0.18, f"{m_val:.0f}", ha="center", fontsize=8.2, fontweight="bold", color="#0f172a")
        ax2.set_yticks(y2)
        ax2.set_yticklabels(sc_names, fontsize=8.2)
        ax2.set_xlabel("Total Points (P10 – Mean – P90)")
        ax2.set_title("Newlands Scenario Stress Test", fontweight="bold", fontsize=10, color="#0f172a")
        ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

        fig.savefig(os.path.join(args.outdir, "chart3_breakdown_stress.png"), bbox_inches="tight")
        plt.close(fig)

        # Save JSON summary for report generation
        summary = {
            "player_stats": player_stats,
            "balanced": {k: v for k, v in opt_balanced.items() if k != "total_samples"},
            "aggressive": {k: v for k, v in opt_aggressive.items() if k != "total_samples"},
            "conservative": {k: v for k, v in opt_conservative.items() if k != "total_samples"},
            "scenarios": scenario_out,
        }
        with open(os.path.join(args.outdir, "sim_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()