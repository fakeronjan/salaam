# =========================================================
# SALAAM NCAA FOOTBALL POWER RATINGS
# Named for Rashaan Salaam (1994 Heisman winner, Colorado).
# Data: cached JSON from CollegeFootballData.com (see fetch_data.py).
# =========================================================

import json
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

from postseason_overrides import CCG_OVERRIDE_IDS, NOT_CCG_IDS, TITLE_OVERRIDE_IDS


# =========================================================
# CONFIGURATION
# =========================================================

DATA_DIR = Path(__file__).parent / 'data'
GAMES_DIR = DATA_DIR / 'games'
TEAMS_DIR = DATA_DIR / 'teams'

MIN_SEASON           = 1982   # NCAA Division I-A formalized
WEEKS_REACT          = 20     # rolling window for REACT ratings (long-view)
HOME_FIELD_ADVANTAGE = 3.5    # raw-point home advantage; subtracted from home margin pre-transform
                              # (modern CFB HCA ~4.2-4.4; long-run ~5.0; 3.5 is the compromise)
MARGIN_CAP           = 42     # symmetric clip ≈ p95 of CFB margin distribution

# Margin transform: cap clips margins symmetrically at MARGIN_CAP. Ratings
# read as approximate point-spread vs avg team. CFB margins are wider than
# NFL (median 14 vs 9), so cap=42 (NCAA p95) clips ~5% of games.
MARGIN_TRANSFORM = "cap"

# WLS: weights affect observation influence, not margin magnitude.
WEIGHTING_MODE = "wls"

# Postseason weeks get shifted into the 100-block to keep them sortable
# after regular-season weeks within the same season.
POSTSEASON_WEEK_OFFSET = 100

# Pooled opponent name for the REACT solve: every FBS-vs-FCS game's FCS side
# collapses to this single node instead of being dropped, so a huge upset
# (or a too-close-for-comfort win) shows up as real signal against the FBS
# team's rating. Solve-only - display columns (winner/loser) always keep the
# real opponent name. See compute_ratings() / _solve_wls().
FCS_ANCHOR_NAME = 'FCS'


# =========================================================
# LOAD GAMES FROM CACHED JSON
# =========================================================

def load_games(min_season=MIN_SEASON):
    """Load every cached games_YYYY.json into a single DataFrame."""
    rows = []
    for f in sorted(GAMES_DIR.glob('games_*.json')):
        year = int(f.stem.split('_')[1])
        if year < min_season:
            continue
        rows.extend(json.loads(f.read_text()))
    df = pd.DataFrame(rows)
    print(f'Loaded {len(df):,} raw games from cache, seasons {min_season}-{int(df["season"].max())}')
    return df


# =========================================================
# GAME DATA PREPARATION
# =========================================================

def prepare_game_data(raw_df):
    """
    Convert home/away to winner/loser frame, attach margins, week IDs, and
    result strings, for every FBS-involved game (FBS-vs-FBS and FBS-vs-FCS).
    FBS-vs-FCS games are kept for schedule/record display but flagged via
    'rated' so they never enter the ratings solve.
    """
    df = raw_df.copy()

    # rated: FBS-vs-FBS only. FBS-vs-FCS games stay in the frame (real wins
    # and losses belong in a team's record and last-game display) but are
    # excluded from the ratings solve - see compute_ratings().
    df['rated'] = (df['homeClassification'] == 'fbs') & (df['awayClassification'] == 'fbs')

    # Completed games with valid scores only
    df = df[df['completed'] == True].copy()
    df = df.dropna(subset=['homePoints', 'awayPoints']).copy()
    df['homePoints'] = pd.to_numeric(df['homePoints']).astype(int)
    df['awayPoints'] = pd.to_numeric(df['awayPoints']).astype(int)

    # Date = the local calendar day the game was played. CFBD's startDate
    # is UTC, so a Saturday 8pm ET kickoff reads as Sunday. US Pacific puts
    # every venue on its own day (Hawai'i night games and Ireland openers
    # included). Seasons through 2000 have no kickoff times, just midnight-UTC
    # placeholders that already hold the local date, so those stay as-is.
    utc = pd.to_datetime(df['startDate'], utc=True, format='ISO8601')
    has_times = df.groupby('season')['startDate'].transform(
        lambda s: (s.str[11:19] != '00:00:00').any())
    df['date'] = utc.dt.tz_convert('America/Los_Angeles').dt.tz_localize(None).where(
        has_times, utc.dt.tz_convert(None))

    # Winner/loser frame (home team wins ties on points; ties handled via is_tie)
    df['home_won'] = df['homePoints'] >= df['awayPoints']
    df['winner']   = np.where(df['home_won'], df['homeTeam'], df['awayTeam'])
    df['loser']    = np.where(df['home_won'], df['awayTeam'], df['homeTeam'])
    df['ptsw']     = np.where(df['home_won'], df['homePoints'], df['awayPoints']).astype(int)
    df['ptsl']     = np.where(df['home_won'], df['awayPoints'], df['homePoints']).astype(int)

    df['marginw'] = df['ptsw'] - df['ptsl']
    df['marginl'] = -df['marginw']
    df['is_tie']  = (df['ptsw'] == df['ptsl']).astype(int)
    df['winw']    = np.where(df['ptsw'] > df['ptsl'], 1, 0.5)
    df['winl']    = 1 - df['winw']

    # Home/visitor schema for the solver - HCA + cap are applied inside
    # _solve_wls rather than here. Per-game HCA gates neutral-site
    # games (kickoffs in Ireland/Dublin, CFP semis/finals, bowls) to 0.
    df['neutralSite'] = df['neutralSite'].fillna(False).astype(bool)
    # Solve-facing names: an FCS side collapses to FCS_ANCHOR_NAME so the
    # REACT solve treats every FCS opponent as one pooled node instead of
    # dropping the game. Display columns (winner/loser) keep the real name.
    df['home_team_name']    = np.where(df['homeClassification'] == 'fbs', df['homeTeam'], FCS_ANCHOR_NAME)
    df['visitor_team_name'] = np.where(df['awayClassification'] == 'fbs', df['awayTeam'], FCS_ANCHOR_NAME)
    df['home_pts']          = df['homePoints']
    df['visitor_pts']       = df['awayPoints']
    df['is_neutral']        = df['neutralSite'].astype(int)
    df['hca']               = np.where(df['neutralSite'], 0.0, HOME_FIELD_ADVANTAGE)

    # Retain a winner-perspective 'home' marker for legacy result-string
    # rendering. -HCA when winner is home, +HCA when winner is away, 0 neutral.
    df['home'] = np.where(
        df['neutralSite'], 0.0,
        np.where(df['winner'] == df['homeTeam'],
                 -HOME_FIELD_ADVANTAGE,
                 HOME_FIELD_ADVANTAGE)
    )

    df['week'] = pd.to_numeric(df['week']).astype(int)

    # CFBD lumps Week 0 games (Hawai'i openers, neutral-site kickoffs in
    # Ireland/Dublin/Australia) into week=1. Detect them: within each season's
    # week=1 set, any game more than 5 days before the median is Week 0.
    reg_w1 = df[(df['seasonType'] == 'regular') & (df['week'] == 1)]
    for season, sub in reg_w1.groupby('season'):
        cutoff = sub['date'].median() - pd.Timedelta(days=5)
        df.loc[sub[sub['date'] < cutoff].index, 'week'] = 0

    # === Postseason taxonomy (overrides CFBD's date-based week numbering) ===
    # College football is structurally awkward - CFBD inconsistently flags
    # Conference Championships (sometimes seasonType=postseason, sometimes
    # =regular at "neutral" sites whose flag is unreliable for older years).
    # We enforce ONE explicit taxonomy for all eras:
    #   100 = Conference Championships (CCGs)
    #   101 = Bowl Games + CFP First Round
    #   102 = CFP Quarterfinals
    #   103 = CFP Semifinals
    #   104 = National Championship
    # Bowls collapse together (per user spec - elongated bowl calendar would
    # otherwise inflate weight on late bowls). CCGs get their own slot so
    # they aren't conflated with bowls (1996 Florida bug: SEC CG + Sugar
    # Bowl both ended up in the same row).

    # Step 1: Conference Championship detection. Catch them across all
    # CFBD classifications (postseason w/o notes, regular w/ neutral site).
    # CCG window: Nov 28 → Dec 20. The Dec 20 cutoff is intentionally generous
    # to catch COVID-shifted dates (2020 Big 12 CCG was Dec 19) and any future
    # year-end-week scheduling. Bowls and CFP First Round happen in this same
    # window, but they're inter-conference, so the same-conf filter below
    # excludes them.
    in_ccg_window = (
        ((df['date'].dt.month == 11) & (df['date'].dt.day >= 28))
        | ((df['date'].dt.month == 12) & (df['date'].dt.day <= 20))
    )
    notes_lower      = df['notes'].fillna('').str.lower()
    has_champ_note   = notes_lower.str.contains('championship', regex=False)
    is_post          = df['seasonType'] == 'postseason'
    is_conf          = df['conferenceGame'].fillna(False).astype(bool)
    is_neutral       = df['neutralSite'].fillna(False).astype(bool)
    ccg_mask = (
        in_ccg_window & (
            has_champ_note
            | (is_post & is_conf)
            | (is_neutral & is_conf & (df['week'] >= 13))
        )
    ) | df['id'].isin(CCG_OVERRIDE_IDS)  # 2001-2007 CCGs CFBD misclassifies (see postseason_overrides)
    ccg_mask &= ~df['id'].isin(NOT_CCG_IDS)
    # A conference plays one title game a season. Thanksgiving-weekend
    # rivalry games at neutral sites (Border War at Arrowhead, Illinois-
    # Northwestern at Wrigley) pass the neutral+conf prong too, so keep the
    # game CFBD labels as the championship if there is one, else the latest.
    # Army-Navy (an American conference game since 2024) is played the week
    # after the title games and stays in week 100 to keep date order;
    # committee_model.conf_champions() skips it.
    army_navy = df['homeTeam'].isin(['Army', 'Navy']) & df['awayTeam'].isin(['Army', 'Navy'])
    conf_key  = df['season'].astype(str) + '|' + df['homeConference'].fillna('')
    labeled   = ccg_mask & (has_champ_note | df['id'].isin(CCG_OVERRIDE_IDS))
    cands     = ccg_mask & ~army_navy
    latest    = df['date'] == df['date'].where(cands).groupby(conf_key).transform('max')
    ccg_mask &= labeled | army_navy | (~conf_key.isin(conf_key[labeled]) & latest)
    df.loc[ccg_mask, 'week'] = POSTSEASON_WEEK_OFFSET  # week 100

    # Step 2: Tier-classify remaining postseason games (101-104).
    post_mask = (df['seasonType'] == 'postseason') & ~ccg_mask
    if post_mask.any():
        def postseason_tier(notes):
            n = '' if not isinstance(notes, str) else notes.lower()
            if 'national championship' in n or 'bcs championship' in n:
                return 4
            if 'semifinal' in n:
                return 3
            if 'quarterfinal' in n:
                return 2
            return 1
        df.loc[post_mask, 'week'] = (
            POSTSEASON_WEEK_OFFSET + df.loc[post_mask, 'notes'].apply(postseason_tier)
        )

    # Force title games whose CFBD notes are empty (2007 BCS NCG) to tier 104.
    df.loc[df['id'].isin(TITLE_OVERRIDE_IDS), 'week'] = POSTSEASON_WEEK_OFFSET + 4

    # Result strings for last-game display
    df['winner_marker'] = np.where(
        df['neutralSite'], ' vs. (N) ',
        np.where(df['winner'] == df['homeTeam'], ' vs. ', ' @ ')
    )
    df['loser_marker'] = np.where(
        df['neutralSite'], ' vs. (N) ',
        np.where(df['winner'] == df['homeTeam'], ' @ ', ' vs. ')
    )

    df['winner_last_game'] = np.where(
        df['is_tie'] == 1,
        'T ' + df['ptsw'].astype(str) + '-' + df['ptsl'].astype(str) + df['winner_marker'] + df['loser'],
        'W ' + df['ptsw'].astype(str) + '-' + df['ptsl'].astype(str) + df['winner_marker'] + df['loser']
    )
    df['loser_last_game'] = np.where(
        df['is_tie'] == 1,
        'T ' + df['ptsl'].astype(str) + '-' + df['ptsw'].astype(str) + df['loser_marker'] + df['winner'],
        'L ' + df['ptsl'].astype(str) + '-' + df['ptsw'].astype(str) + df['loser_marker'] + df['winner']
    )

    # Flag FCS opponents inline in the last-game display so an unrated result
    # reads as self-explanatory rather than looking like any other game.
    # Checked against the OPPONENT's classification specifically (not just
    # "unrated") - some older CFBD rows have a blank classification for one
    # side (e.g. North Texas's 1983 games) even though the opponent is
    # clearly FBS (Texas, Oklahoma State); those must not be mislabeled FCS.
    winner_opp_is_fcs = np.where(
        df['winner'] == df['homeTeam'], df['awayClassification'] == 'fcs', df['homeClassification'] == 'fcs'
    )
    loser_opp_is_fcs = np.where(
        df['winner'] == df['homeTeam'], df['homeClassification'] == 'fcs', df['awayClassification'] == 'fcs'
    )
    df.loc[winner_opp_is_fcs, 'winner_last_game'] += ' (FCS)'
    df.loc[loser_opp_is_fcs, 'loser_last_game']  += ' (FCS)'

    # IDs
    df = df.sort_values(['season', 'week', 'date']).reset_index(drop=True)
    df['season_week']  = df['season'] + df['week'] / 1000
    df['cume_week_id'] = df.groupby(['season_week']).ngroup() + 1

    df['winner_season'] = df['winner'] + ' - ' + df['season'].astype(str)
    df['loser_season']  = df['loser']  + ' - ' + df['season'].astype(str)

    df = df.drop_duplicates(subset=['id'], keep='first').reset_index(drop=True)
    df.to_csv('all_NCAA_games.csv', index=False)
    print(f'Prepared {len(df):,} FBS-involved games ({df["rated"].sum():,} FBS-vs-FBS rated) '
          f'across {df["cume_week_id"].max()} game-weeks')
    return df


# =========================================================
# FAKERONJAN WLS RATINGS - homebrew weighted least squares solver
# =========================================================

def _apply_margin_transform(margin, transform, cap):
    """Sign-preserving transform applied to (raw_margin - hca)."""
    m = np.asarray(margin, dtype=float)
    if transform == "raw":
        return m
    if transform == "sqrt":
        return np.sign(m) * np.sqrt(np.abs(m))
    if transform == "cap":
        return np.clip(m, -cap, cap)
    if transform == "log":
        return np.sign(m) * np.log1p(np.abs(m))
    if transform == "tanh":
        return cap * np.tanh(m / cap)
    raise ValueError(f"Unknown MARGIN_TRANSFORM: {transform}")


# Mock games (2026-12, the fleet's shortened-season damping): every team-rating solve adds RIDGE_LAM
# mock games per FBS team that pull it toward its own conference's average in the window
# (r_i - mean of i's conference = 0), not toward zero, so a team keeps about E / (E + RIDGE_LAM) of its
# distance from its conference average (E = its recency-weighted games in the window) while conference
# levels stay where the non-conference and bowl games put them (ZIDANE's league pull). Pulling toward
# zero instead halved the Power-vs-Group-of-5 gap. RIDGE_LAM = 20% of a median team's full regular season
# of evidence in this window (E_full = 6.75 weighted games). Conference = the team's most common one in
# its latest season at or before the window's; independents are pulled toward zero; the pooled FCS
# opponent gets no pull.
RIDGE_LAM = 1.35
_CONF_HIST = None
def _conf_P(window_df, teams):
    global _CONF_HIST
    lam = RIDGE_LAM
    if lam <= 0:
        return None, 0.0
    if _CONF_HIST is None:
        g = pd.read_csv('all_NCAA_games.csv', low_memory=False, usecols=['season', 'home_team_name', 'visitor_team_name', 'homeConference', 'awayConference'])
        c = pd.concat([g[['season', 'home_team_name', 'homeConference']].set_axis(['season', 'team', 'conf'], axis=1),
                       g[['season', 'visitor_team_name', 'awayConference']].set_axis(['season', 'team', 'conf'], axis=1)]).dropna()
        c = c.groupby(['team', 'season']).conf.agg(lambda s: s.mode().iloc[0]).reset_index().sort_values('season')
        _CONF_HIST = {}
        for t, se, cf in zip(c.team, c.season, c.conf):
            _CONF_HIST.setdefault(t, []).append((int(se), None if 'Independent' in cf else cf))
    cur = int(window_df['season'].max()); n = len(teams); P = np.eye(n); mem = {}
    for j, t in enumerate(teams):
        if t == FCS_ANCHOR_NAME:
            P[j, j] = 0.0; continue
        h = [cf for se, cf in _CONF_HIST.get(t, []) if se <= cur]
        if h and h[-1] is not None:
            mem.setdefault(h[-1], []).append(j)
    for cf, js in mem.items():
        for j in js:
            P[j, js] -= 1.0 / len(js)
    return P, lam


def _solve_wls(window_df, weighting_mode, margin_transform, margin_cap):
    """
    Solve for team fakeronjan WLS ratings on a single rolling window.

    Builds X (n_games × n_teams) with +1 for home, -1 for visitor, y from
    the transformed HCA-adjusted home margin, and W from the recency
    weights. Solves min sum_i w_i * (X_i r - y_i)^2 with a zero-sum
    constraint enforced as an extra high-weight row.

    HCA is per-game (column 'hca' in window_df) - supports neutral-site
    games (CFP semis/finals, bowls, international kickoffs) where HCA
    should be 0.
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    X = np.zeros((n_games + 1, n_teams))
    y = np.zeros(n_games + 1)
    w = np.zeros(n_games + 1)

    home_pts    = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    hca         = window_df["hca"].to_numpy(dtype=float)
    weights     = window_df["date_weight"].to_numpy(dtype=float)
    home_names    = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    raw_margin  = home_pts - visitor_pts - hca
    transformed = _apply_margin_transform(raw_margin, margin_transform, margin_cap)

    for i in range(n_games):
        X[i, team_idx[home_names[i]]] = 1.0
        X[i, team_idx[visitor_names[i]]] = -1.0

    if weighting_mode == "wls":
        y[:n_games] = transformed
        w[:n_games] = weights
    elif weighting_mode == "margin_scale":
        y[:n_games] = transformed * weights
        w[:n_games] = 1.0
    else:
        raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum constraint via high-weight extra row. FCS_ANCHOR_NAME is
    # excluded: it's a pooled stand-in for every FCS opponent, not a real
    # FBS team, and its (deliberately very low) rating shouldn't be part of
    # what the FBS rating scale centers on.
    X[-1, :] = 1.0
    if FCS_ANCHOR_NAME in team_idx:
        X[-1, team_idx[FCS_ANCHOR_NAME]] = 0.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    P, _lam = _conf_P(window_df, teams)
    if P is not None:
        X = np.vstack([X, P]); y = np.concatenate([y, np.zeros(n_teams)]); w = np.concatenate([w, np.full(n_teams, _lam)])

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    r, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({"name": teams, "rating": r})
    out["rank"] = out["rating"].rank(ascending=False, method="min").astype(int)
    return out


def _solve_wls_od(window_df, weighting_mode, hca_off_share=0.5):
    """
    Solve for team OFFENSIVE + DEFENSIVE WLS ratings (Massey-style split).

    Each game contributes 2 rows:
      home_O - visitor_D = home_pts - mu - hca * off_share
      visitor_O - home_D = visitor_pts - mu + hca * def_share

    Where mu = league mean points / team / game across the window, so O and D
    are centered on zero. hca_off_share allocates the home-field advantage
    between offense (h_off) and defense (h_def). 0.5 = 50/50 split. For SALAAM
    that is 1.75 / 1.75 of the 3.5-point HCA.

    Parameter vector layout: [O_1..O_n, D_1..D_n]. Two zero-sum constraint
    rows pin both vectors. A team's net contribution to point margin is
    REACT_team = O_team + D_team; the home-vs-visitor margin then satisfies
    margin = (home_REACT - visitor_REACT) + HCA, matching the single-rating
    solver's interpretation.

    No half-equation cap on first pass (the single-rating solver's MARGIN_CAP
    operates on net margin, which has no clean per-side analog). The REACT-
    calibration step in compute_ratings re-anchors O+D to the capped REACT,
    so the cap carries through to O/D without a separate per-side clip.
    """
    teams = sorted(set(window_df["home_team_name"]) | set(window_df["visitor_team_name"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    home_pts    = window_df["home_pts"].to_numpy(dtype=float)
    visitor_pts = window_df["visitor_pts"].to_numpy(dtype=float)
    hca         = window_df["hca"].to_numpy(dtype=float)
    weights     = window_df["date_weight"].to_numpy(dtype=float)
    home_names    = window_df["home_team_name"].to_numpy()
    visitor_names = window_df["visitor_team_name"].to_numpy()

    mu = (home_pts.sum() + visitor_pts.sum()) / (2 * n_games)
    h_off_share = float(hca_off_share)
    h_def_share = 1.0 - h_off_share

    # 2 rows per game + 2 zero-sum constraint rows
    X = np.zeros((2 * n_games + 2, 2 * n_teams))
    y = np.zeros(2 * n_games + 2)
    w = np.zeros(2 * n_games + 2)

    for i in range(n_games):
        h_idx = team_idx[home_names[i]]
        v_idx = team_idx[visitor_names[i]]
        # Half-equation: home_O - visitor_D = home_pts - mu - hca*h_off_share
        X[2*i,     h_idx]              = 1.0          # +home_O
        X[2*i,     n_teams + v_idx]    = -1.0         # -visitor_D
        y_home = home_pts[i] - mu - hca[i] * h_off_share
        # Half-equation: visitor_O - home_D = visitor_pts - mu + hca*h_def_share
        X[2*i + 1, v_idx]              = 1.0          # +visitor_O
        X[2*i + 1, n_teams + h_idx]    = -1.0         # -home_D
        y_vis  = visitor_pts[i] - mu + hca[i] * h_def_share

        if weighting_mode == "wls":
            y[2*i]     = y_home
            y[2*i + 1] = y_vis
            w[2*i]     = weights[i]
            w[2*i + 1] = weights[i]
        elif weighting_mode == "margin_scale":
            y[2*i]     = y_home * weights[i]
            y[2*i + 1] = y_vis  * weights[i]
            w[2*i]     = 1.0
            w[2*i + 1] = 1.0
        else:
            raise ValueError(f"Unknown WEIGHTING_MODE: {weighting_mode}")

    # Zero-sum on O
    X[-2, :n_teams] = 1.0
    y[-2] = 0.0
    w[-2] = 1.0e8
    # Zero-sum on D
    X[-1, n_teams:] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    P, _lam = _conf_P(window_df, teams)
    if P is not None:
        Z = np.zeros_like(P)
        X = np.vstack([X, np.hstack([P, Z]), np.hstack([Z, P])]); y = np.concatenate([y, np.zeros(2 * n_teams)])
        w = np.concatenate([w, np.full(2 * n_teams, _lam)])

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    sol, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({
        "name":     teams,
        "rating_o": sol[:n_teams],
        "rating_d": sol[n_teams:],
    })
    out["rank_o"] = out["rating_o"].rank(ascending=False, method="min").astype(int)
    out["rank_d"] = out["rating_d"].rank(ascending=False, method="min").astype(int)
    return out


def compute_ratings(master_df, existing_ratings_df, window, label, compute_od=False):
    """
    Compute fakeronjan WLS ratings using a rolling `window`-game-week window.
    Skips ranking_ids already cached, but always recomputes the latest
    one (in case mid-week games arrive between runs).
    """
    max_date_id = int(master_df['cume_week_id'].max())
    min_date_id = window

    if len(existing_ratings_df) > 0 and 'ranking_id' in existing_ratings_df.columns:
        max_ranked = int(existing_ratings_df['ranking_id'].max())
        min_ranked = int(existing_ratings_df['ranking_id'].min())
    else:
        max_ranked = -1
        min_ranked = -1

    print(f'Running {label} ratings ({window}-week window)...')
    new_frames = []

    for i in range(min_date_id, max_date_id + 1):
        if min_ranked <= i < max_ranked:
            continue

        win = master_df[
            (master_df['cume_week_id'] >= i - (window - 1)) &
            (master_df['cume_week_id'] <= i)
        ].copy()

        win['date_weight'] = (win['cume_week_id'] - i + window) / window

        current_week = win['season_week'].max()
        season       = int(win['season'].max())

        # REACT gets FBS-vs-FBS + FCS-collapsed games (FCS_ANCHOR_NAME pools
        # every FCS opponent into one node, so an upset/close call shows up
        # as real signal - see prepare_game_data()). The O/D split stays
        # FBS-vs-FBS only: it centers on raw mean points/game across the
        # window with no margin cap, and FCS blowout scores would skew that
        # mean for every team in the window, not just the one that played FCS.
        ranked = _solve_wls(
            win,
            weighting_mode=WEIGHTING_MODE,
            margin_transform=MARGIN_TRANSFORM,
            margin_cap=MARGIN_CAP,
        )
        # Drop the pooled FCS node, and any team whose only games this window
        # were against it - a rating needs at least one real FBS opponent to
        # mean anything; a team with zero rated games this window has no O/D
        # split to merge against either.
        rated_teams = set(win.loc[win['rated'], 'home_team_name']) | set(win.loc[win['rated'], 'visitor_team_name'])
        ranked = ranked[ranked['name'].isin(rated_teams)].reset_index(drop=True)
        if compute_od:
            win_od = win[win['rated']]
            ranked_od = _solve_wls_od(win_od, weighting_mode=WEIGHTING_MODE)
            ranked = ranked.merge(ranked_od, on='name', how='left')
            # REACT-calibrated O/D: shift each team's (O_raw, D_raw) by the same
            # delta so O+D == REACT exactly. The shape of the split (O - D, i.e.
            # the offensive vs defensive lean) is preserved; only the absolute
            # level is anchored to REACT. This means REACT's MARGIN_CAP - which
            # handles garbage-time blowouts in the single-rating fit - carries
            # through to O/D too, without needing a separate half-equation cap.
            #
            # delta = (REACT - O_raw - D_raw) / 2  per team
            # O = O_raw + delta;  D = D_raw + delta
            # => O + D = O_raw + D_raw + 2*delta = REACT
            # => O - D = O_raw - D_raw (split preserved)
            # Zero-sum stays intact because sum(delta) = 0 (all three vectors
            # are zero-sum across the league).
            delta = (ranked['rating'] - ranked['rating_o'] - ranked['rating_d']) / 2.0
            ranked['rating_o'] = ranked['rating_o'] + delta
            ranked['rating_d'] = ranked['rating_d'] + delta
            ranked['rank_o'] = ranked['rating_o'].rank(ascending=False, method='min').astype(int)
            ranked['rank_d'] = ranked['rating_d'].rank(ascending=False, method='min').astype(int)
        ranked['season_week'] = current_week
        ranked['ranking_id']  = i
        ranked['season']      = season
        new_frames.append(ranked)

    df = pd.concat([existing_ratings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    # Empty-cache reads land columns as object dtype; coerce to numeric so
    # downstream merges + assemble_final work cleanly (same fix as DILLON).
    for col in ('season', 'ranking_id', 'season_week'):
        df[col] = pd.to_numeric(df[col])
    df['season']     = df['season'].astype(int)
    df['ranking_id'] = df['ranking_id'].astype(int)
    df['week'] = (df['season_week'] - df['season']) * 1000
    df.sort_values(['ranking_id', 'name'], inplace=True)
    df.drop_duplicates(subset=['ranking_id', 'name'], keep='last', inplace=True)
    print(f'CSV of {label} ratings is ready!')
    return df


# =========================================================
# STANDINGS (cumulative season W-L-T per game-week)
# =========================================================

def _make_pivot(df, value_col, index_col, new_value_name, aggfunc=np.sum):
    pivot = pd.pivot_table(df, values=value_col, index=[index_col], aggfunc=aggfunc)
    return pivot.fillna(0).reset_index().rename(columns={value_col: new_value_name, index_col: 'name'})


def compute_standings(master_df, existing_standings_df):
    """
    Cumulative season W-L-T standings per cume_week_id.
    Ties existed in CFB through 1995 (OT introduced 1996), so we keep the
    DILLON-style tie tracking for historical accuracy.
    """
    df_for_calc = master_df[['season', 'season_week', 'cume_week_id',
                             'winner', 'loser', 'is_tie']].copy()
    df_for_calc['winner_real_win']  = np.where(df_for_calc['is_tie'] == 0, 1, 0)
    df_for_calc['loser_real_loss']  = np.where(df_for_calc['is_tie'] == 0, 1, 0)
    df_for_calc['winner_tie']       = df_for_calc['is_tie']
    df_for_calc['loser_tie']        = df_for_calc['is_tie']

    max_date_id = int(master_df['cume_week_id'].max())
    min_date_id = WEEKS_REACT

    if len(existing_standings_df) > 0 and 'ranking_id' in existing_standings_df.columns:
        max_ranked = int(existing_standings_df['ranking_id'].max())
        min_ranked = int(existing_standings_df['ranking_id'].min())
    else:
        max_ranked = -1
        min_ranked = -1

    print('Producing standings...')
    new_frames = []

    for i in range(min_date_id, max_date_id + 1):
        if min_ranked <= i < max_ranked:
            continue

        slicer = df_for_calc[df_for_calc['cume_week_id'] <= i]
        season = int(slicer['season'].max())
        slicer = slicer[slicer['season'] == season]
        ranking_week = slicer['season_week'].max()

        wins_w = _make_pivot(slicer, 'winner_real_win', 'winner', 'wins_as_winner')
        loss_l = _make_pivot(slicer, 'loser_real_loss', 'loser',  'losses_as_loser')
        tie_w  = _make_pivot(slicer, 'winner_tie',      'winner', 'ties_as_winner')
        tie_l  = _make_pivot(slicer, 'loser_tie',       'loser',  'ties_as_loser')

        merged = (wins_w.merge(loss_l, on='name', how='outer')
                        .merge(tie_w,  on='name', how='outer')
                        .merge(tie_l,  on='name', how='outer')
                        .fillna(0))

        merged['wins']   = merged['wins_as_winner'].astype(int)
        merged['losses'] = merged['losses_as_loser'].astype(int)
        merged['ties']   = (merged['ties_as_winner'] + merged['ties_as_loser']).astype(int)

        def _fmt(row):
            if row['ties'] > 0:
                return f"{row['wins']}-{row['losses']}-{row['ties']}"
            return f"{row['wins']}-{row['losses']}"
        merged['record'] = merged.apply(_fmt, axis=1)

        merged = merged[['name', 'wins', 'losses', 'ties', 'record']]
        merged['ranking_id']   = i
        merged['season_week']  = ranking_week
        merged['season']       = season
        new_frames.append(merged)

    df = pd.concat([existing_standings_df] + new_frames, axis=0, sort=False).reset_index(drop=True)
    df.sort_values(['ranking_id', 'name'], inplace=True)
    df.drop_duplicates(subset=['ranking_id', 'name'], keep='last', inplace=True)
    print('CSV of standings is ready!')
    return df


# =========================================================
# FINAL ASSEMBLY
# =========================================================

def assemble_final(master_df, react_df, standings_df):
    """Merge REACT ratings + standings, add week/season flags."""
    print('Final step - merging SALAAM ratings and standings...')

    final_df = pd.merge(react_df, standings_df, how='left', on=['ranking_id', 'name'])
    final_df.rename(columns={'season_week_x': 'season_week', 'season_x': 'season'}, inplace=True)
    final_df['season'] = final_df['season'].round(0).astype(int)
    final_df['record'] = final_df['record'].fillna('0-0')

    final_df['week']        = ((final_df['season_week'] - final_df['season']) * 1000).round(0).astype(int)
    final_df['name_season'] = final_df['name'] + ' - ' + final_df['season'].map(str)

    latest_week_id = final_df['ranking_id'].max()
    final_df['most_recent_week'] = (final_df['ranking_id'] == latest_week_id).astype(int)

    # season_flag: only populated for fully-complete seasons.
    # A season is "fully complete" the moment the National Championship game
    # (week 104 in our taxonomy) lands in the games data - event-based,
    # mirrors GRIFFEY's WS-walker and new ZIDANE's CL-Final-date gate. No
    # date cushion means badges show the day after the title game instead
    # of waiting until February.
    # Historical seasons (anything except the latest in data) are always
    # complete - the title game itself sat in different "weeks" across eras
    # (pre-2006 BCS title was bundled into a normal bowl = week 101; 2007's
    # title game lost its notes label and never got promoted to week 104;
    # week=104 was only consistently used 2008+). Without this carve-out,
    # the whole pre-2006 + 2007 history drops out of the Team Summary
    # "all seasons" view.
    _latest_season = int(master_df['season'].max())
    def season_is_fully_complete(season):
        if int(season) < _latest_season:
            return True
        title = master_df[(master_df['season'] == season) & (master_df['week'] == 104)]
        return not title.empty

    seasons = sorted(final_df['season'].unique())

    # Regular-season / postseason boundary for W-L record split.
    # Per NCAA convention, Conference Championship games (week=100) count
    # toward the regular-season record, not the postseason record. Bowls
    # and CFP rounds (weeks 101+) are the postseason. Side benefit: if
    # CCG detection mis-flags a late-season neutral-site rivalry as a
    # CCG (Army-Navy, Wrigley-stadium games, etc.), it stays in
    # regular_record where it belongs - detection accuracy stops mattering
    # for the record split.
    REG_RECORD_INCLUDES_THROUGH = POSTSEASON_WEEK_OFFSET  # week 100 = CCG

    # Last regular-season week marker (always populated, in-progress seasons too)
    final_df['last_week_of_regular_season'] = 0
    for s in seasons:
        season_rows = final_df[final_df['season'] == s]
        reg = season_rows[season_rows['week'] <= REG_RECORD_INCLUDES_THROUGH]
        if reg.empty:
            continue
        max_reg_week = reg['season_week'].max()
        final_df.loc[final_df['season_week'] == max_reg_week, 'last_week_of_regular_season'] = 1

    # season_flag: 0=regular, 1=last regular-season week (incl CCG), 2=postseason terminal week
    # Only set for fully-complete seasons.
    final_df['season_flag'] = 0
    for s in seasons:
        if not season_is_fully_complete(s):
            continue
        season_rows = final_df[final_df['season'] == s]
        reg = season_rows[season_rows['week'] <= REG_RECORD_INCLUDES_THROUGH]
        if not reg.empty:
            max_reg_week = reg['season_week'].max()
            final_df.loc[
                (final_df['season'] == s) & (final_df['season_week'] == max_reg_week),
                'season_flag'
            ] = 1
        post = season_rows[season_rows['week'] > REG_RECORD_INCLUDES_THROUGH]
        if not post.empty:
            max_post_week = post['season_week'].max()
            final_df.loc[
                (final_df['season'] == s) & (final_df['season_week'] == max_post_week),
                'season_flag'
            ] = 2

    # Last game info per (season, week, team). Pre-aggregate so a team that
    # plays multiple games in the same collapsed postseason week (e.g.,
    # 1996 Florida won SEC Championship + Sugar Bowl, both tier-1 here)
    # produces ONE row in the merge - joining their game strings with ' · '
    # - instead of duplicating the whole standings row downstream.
    _SEP = ' · '
    lastgamew = (master_df[['season', 'week', 'winner', 'winner_last_game', 'loser']]
                 .rename(columns={'winner': 'name'})
                 .groupby(['season', 'week', 'name'], as_index=False)
                 .agg({'winner_last_game': lambda s: _SEP.join(s),
                       'loser':            lambda s: _SEP.join(s)}))
    lastgamel = (master_df[['season', 'week', 'loser', 'loser_last_game', 'winner']]
                 .rename(columns={'loser': 'name'})
                 .groupby(['season', 'week', 'name'], as_index=False)
                 .agg({'loser_last_game': lambda s: _SEP.join(s),
                       'winner':          lambda s: _SEP.join(s)}))
    final_df = final_df.merge(lastgamew, how='left', on=['season', 'week', 'name'])
    final_df = final_df.merge(lastgamel, how='left', on=['season', 'week', 'name'])

    for col in ['winner_last_game', 'loser_last_game', 'winner', 'loser']:
        final_df[col] = final_df[col].fillna('')

    # Combine winner-side + loser-side strings; insert separator between them
    # only when both exist (otherwise we'd get ' · L 0-3 vs X' or 'W 7-3 vs Y · ').
    final_df['lastgame'] = final_df.apply(
        lambda r: _SEP.join(p for p in [r['winner_last_game'], r['loser_last_game']] if p),
        axis=1,
    )
    final_df['opponent'] = final_df['loser'] + final_df['winner']

    final_df = final_df[final_df['record'] != '0-0']

    final_df = final_df[[
        'ranking_id', 'season_week', 'season', 'week', 'name', 'name_season',
        'rating', 'rank',
        'rating_o', 'rank_o', 'rating_d', 'rank_d',
        'record', 'most_recent_week', 'last_week_of_regular_season',
        'season_flag', 'lastgame', 'opponent'
    ]]

    final_df.to_csv('salaam_ratings_with_standings.csv', index=False)
    print(f'CSV of everything is ready! ({len(final_df):,} rows)')
    return final_df


# =========================================================
# MAIN
# =========================================================

if __name__ == '__main__':
    # 1. Load cached games
    raw_df = load_games(MIN_SEASON)

    # 2. Prepare
    master_df = prepare_game_data(raw_df)

    # 3. REACT ratings - drop the current season from the cache before
    # recomputing. cume_week_ids are assigned via groupby().ngroup() over
    # all (season, season_week) pairs, so adding/reclassifying a game in
    # the current season can shift its cume_week_ids and leave cached
    # ranking_ids pointing at stale weeks. Past seasons are stable
    # (CFBD doesn't backfill historical games), so their cache stays valid.
    current_season = int(master_df['season'].max())
    try:
        existing_react = pd.read_csv('salaam_react_ratings.csv')
        existing_react = existing_react[existing_react['season'] != current_season].reset_index(drop=True)
    except FileNotFoundError:
        existing_react = pd.DataFrame()
    react_df = compute_ratings(master_df, existing_react, WEEKS_REACT, 'REACT', compute_od=True)
    react_df.to_csv('salaam_react_ratings.csv', index=False)

    # 4. Standings (same cache-trim rationale)
    try:
        existing_standings = pd.read_csv('weekly_standings.csv')
        existing_standings = existing_standings[existing_standings['season'] != current_season].reset_index(drop=True)
    except FileNotFoundError:
        existing_standings = pd.DataFrame()
    standings_df = compute_standings(master_df, existing_standings)
    standings_df.to_csv('weekly_standings.csv', index=False)

    # 5. Final assembly
    assemble_final(master_df, react_df, standings_df)
