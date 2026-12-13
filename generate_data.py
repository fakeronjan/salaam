"""
generate_data.py - turns SALAAM ratings + standings + cached games into the
JSON the SALAAM web frontend reads. Run after salaam.py. Outputs to docs/data/.

CFB-specific tweaks vs DILLON:
  - Per-(team, season) conference (handles realignment + rebrands)
  - P5 + Big East + Other bucketing for the toggle
  - Phase 1: CFP-era championship attribution (2014+) only
  - Postseason week labels derived from game notes
"""

import pandas as pd
import json
import os
import re
from pathlib import Path
from bisect import bisect_right
from datetime import datetime, timezone

from postseason_overrides import CCG_OVERRIDE_IDS

DATA_DIR = Path(__file__).parent / 'data'
OUT_DIR  = Path(__file__).parent / 'docs' / 'data'

CFP_FIRST_SEASON = 2014  # Phase 1 championship attribution starts here

# BCS era (1998-2013). Hardcoded because CFBD only tags "BCS championship" in
# game notes for 2006+; 1998-2005 used a rotating BCS bowl whose notes just say
# "Fiesta Bowl" / "Sugar Bowl" / etc. without mentioning BCS championship.
BCS_CHAMPIONS = {
    1998: {'champion': 'Tennessee',     'runner_up': 'Florida State', 'final_score': '23-16'},
    1999: {'champion': 'Florida State', 'runner_up': 'Virginia Tech', 'final_score': '46-29'},
    2000: {'champion': 'Oklahoma',      'runner_up': 'Florida State', 'final_score': '13-2'},
    2001: {'champion': 'Miami',         'runner_up': 'Nebraska',      'final_score': '37-14'},
    2002: {'champion': 'Ohio State',    'runner_up': 'Miami',         'final_score': '31-24'},   # 2OT
    2003: {'champion': 'LSU',           'runner_up': 'Oklahoma',      'final_score': '21-14'},   # AP gave to USC - handled in Track B (poll era)
    2004: {'champion': 'USC',           'runner_up': 'Oklahoma',      'final_score': '55-19'},   # vacated by NCAA but still BCS-recorded champion
    2005: {'champion': 'Texas',         'runner_up': 'USC',           'final_score': '41-38'},
    2006: {'champion': 'Florida',       'runner_up': 'Ohio State',    'final_score': '41-14'},
    2007: {'champion': 'LSU',           'runner_up': 'Ohio State',    'final_score': '38-24'},
    2008: {'champion': 'Florida',       'runner_up': 'Oklahoma',      'final_score': '24-14'},
    2009: {'champion': 'Alabama',       'runner_up': 'Texas',         'final_score': '37-21'},
    2010: {'champion': 'Auburn',        'runner_up': 'Oregon',        'final_score': '22-19'},
    2011: {'champion': 'Alabama',       'runner_up': 'LSU',           'final_score': '21-0'},
    2012: {'champion': 'Alabama',       'runner_up': 'Notre Dame',    'final_score': '42-14'},
    2013: {'champion': 'Florida State', 'runner_up': 'Auburn',        'final_score': '34-31'},
}

# AP poll override: years where AP awarded the title to a different team than
# the BCS title game winner. For 2003, AP went USC; BCS/Coaches went LSU.
AP_OVERRIDES = {
    2003: 'USC',
}

# Poll era (1982-1997). AP and Coaches sometimes agreed, sometimes split.
# Coaches Poll = UPI through 1990, then USA Today/CNN from 1991 onward.
# Splits in this window: 1990 (CU/GT), 1991 (Miami/UW), 1997 (Michigan/Nebraska).
POLL_CHAMPIONS = {
    1982: {'AP': 'Penn State',     'Coaches': 'Penn State'},
    1983: {'AP': 'Miami',          'Coaches': 'Miami'},
    1984: {'AP': 'BYU',            'Coaches': 'BYU'},
    1985: {'AP': 'Oklahoma',       'Coaches': 'Oklahoma'},
    1986: {'AP': 'Penn State',     'Coaches': 'Penn State'},
    1987: {'AP': 'Miami',          'Coaches': 'Miami'},
    1988: {'AP': 'Notre Dame',     'Coaches': 'Notre Dame'},
    1989: {'AP': 'Miami',          'Coaches': 'Miami'},
    1990: {'AP': 'Colorado',       'Coaches': 'Georgia Tech'},   # split
    1991: {'AP': 'Miami',          'Coaches': 'Washington'},     # split
    1992: {'AP': 'Alabama',        'Coaches': 'Alabama'},
    1993: {'AP': 'Florida State',  'Coaches': 'Florida State'},
    1994: {'AP': 'Nebraska',       'Coaches': 'Nebraska'},
    1995: {'AP': 'Nebraska',       'Coaches': 'Nebraska'},
    1996: {'AP': 'Florida',        'Coaches': 'Florida'},
    1997: {'AP': 'Michigan',       'Coaches': 'Nebraska'},       # split
}

# Conference bucketing for the site toggle. 'Big 8' is the Big 12 lineage,
# 'Pac-10' is the Pac-12 lineage, 'Big East' surfaces only while it existed
# as a football conference (1991-2012).
CONF_LINEAGE = {
    'Big 8':   'Big 12',
    'Pac-10':  'Pac-12',
}
P5_OR_PRE_CFP = {'ACC', 'Big Ten', 'Big 12', 'Pac-12', 'SEC', 'Big East'}
BIG_EAST_LAST_SEASON = 2012


def conf_bucket(conf, season):
    if not conf:
        return 'Other'
    bucket = CONF_LINEAGE.get(conf, conf)
    if bucket == 'Big East' and int(season) > BIG_EAST_LAST_SEASON:
        return 'Other'
    if bucket in P5_OR_PRE_CFP:
        return bucket
    return 'Other'


# ── Setup output dirs ──────────────────────────────────────────────────────────
os.makedirs(OUT_DIR / 'teams',   exist_ok=True)
os.makedirs(OUT_DIR / 'seasons', exist_ok=True)


# ── Load ratings ──────────────────────────────────────────────────────────────
print('Reading ratings...')
df = pd.read_csv('salaam_ratings_with_standings.csv')

# ── Load games (for date lookups + championship attribution) ──────────────────
print('Reading games...')
games = pd.read_csv('all_NCAA_games.csv', low_memory=False)
# Date column has mixed formats: legacy 'YYYY-MM-DD' for early seasons + CFBD-era
# 'YYYY-MM-DD HH:MM:SS' for recent. pandas 2.x's stricter to_datetime can coerce
# mixed-format strings to NaT under errors='coerce', causing every downstream
# date lookup to fail (seen on CI 2026-05-11). Pre-strip time portion.
games['date'] = games['date'].astype(str).str.split(' ').str[0]
games['date'] = pd.to_datetime(games['date'], errors='coerce')

_sw_to_date = (
    games.dropna(subset=['date'])
    .groupby('season_week')['date']
    .max()
    .dt.date
    .to_dict()
)


def sw_to_date_str(sw):
    d = _sw_to_date.get(float(sw))
    return str(d) if d else ''


df['date'] = df['season_week'].apply(sw_to_date_str)

# Per-(team, season_week) date the team actually played. The week's snapshot
# date above is its LAST game, so a Saturday game shown under it can read a
# day or more late.
_team_game_date = {}
for _col in ('winner', 'loser'):
    for (_t, _sw), _d in games.dropna(subset=['date']).groupby([_col, 'season_week'])['date'].max().items():
        _team_game_date[(_t, float(_sw))] = str(_d.date())


def team_game_date(team, sw, fallback):
    return _team_game_date.get((team, float(sw)), fallback)


# ── Per-(team, season) conference + current mascot from cached teams_*.json ────
print('Loading per-season team conferences...')
team_conf_raw = {}    # (team, season) → raw CFBD conference string
team_mascot    = {}    # team (school) → current mascot (CFBD always reports the
                        # CURRENT mascot regardless of which year's file you read
                        # - verified teams_1990.json already shows Arkansas State
                        # as "Red Wolves", 20 years before the real 2008 rename -
                        # so this is only ever the present-day mascot, never an
                        # era-accurate one; see NCAA_TEAM_DISPLAY_HISTORY below)
for f in sorted((DATA_DIR / 'teams').glob('teams_*.json')):
    year = int(f.stem.split('_')[1])
    for t in json.loads(f.read_text()):
        team_conf_raw[(t['school'], year)] = t.get('conference') or 'Other'
        if t.get('mascot'):
            team_mascot[t['school']] = t['mascot']


def conf_raw(team, season):
    return team_conf_raw.get((team, int(season)), 'Other')


def conf(team, season):
    return conf_bucket(conf_raw(team, season), season)


# ── Era-aware full-name history ─────────────────────────────────────────────
# CFBD's `school`/`mascot` fields are always the CURRENT identity, backfilled
# onto every historical season (confirmed empirically - see comment above).
# Unlike DILLON, where PFR's raw game data already carried era-accurate names
# and the work was CONSOLIDATING old names into one canonical key, here the
# API gives us one stable canonical key for free but no historical accuracy,
# so it has to be hand-maintained. Canonical CFBD `school` → list of
# (start_season, end_season_inclusive, display_school, display_mascot).
# Only covers researched/sourced renames within SALAAM's 1982+ window; not
# guaranteed exhaustive across 130+ programs and 44 seasons.
NCAA_TEAM_DISPLAY_HISTORY = {
    'Miami (OH)': [
        (1982, 1996, 'Miami (OH)', 'Redskins'),
        (1997, 9999, 'Miami (OH)', 'RedHawks'),
    ],
    'Eastern Michigan': [
        (1982, 1990, 'Eastern Michigan', 'Hurons'),
        (1991, 9999, 'Eastern Michigan', 'Eagles'),
    ],
    'Louisiana': [
        (1982, 1998, 'Southwestern Louisiana', "Ragin' Cajuns"),
        (1999, 9999, 'Louisiana', "Ragin' Cajuns"),
    ],
    'UL Monroe': [
        (1982, 1998, 'Northeast Louisiana', 'Indians'),
        (1999, 2005, 'Louisiana-Monroe', 'Indians'),
        (2006, 9999, 'Louisiana-Monroe', 'Warhawks'),
    ],
    'Syracuse': [
        (1982, 2003, 'Syracuse', 'Orangemen'),
        (2004, 9999, 'Syracuse', 'Orange'),
    ],
    "Hawai'i": [
        (1982, 1999, "Hawai'i", 'Rainbow Warriors'),
        (2000, 2012, "Hawai'i", 'Warriors'),
        (2013, 9999, "Hawai'i", 'Rainbow Warriors'),
    ],
    'Arkansas State': [
        (1982, 2007, 'Arkansas State', 'Indians'),
        (2008, 9999, 'Arkansas State', 'Red Wolves'),
    ],
    'Troy': [
        (1982, 2004, 'Troy State', 'Trojans'),
        (2005, 9999, 'Troy', 'Trojans'),
    ],
    'North Texas': [
        (1982, 1987, 'North Texas State', 'Mean Green'),
        (1988, 9999, 'North Texas', 'Mean Green'),
    ],
}


def _full_name_of(school, mascot):
    return f'{school} {mascot}'.strip() if mascot else school


def full_name(team, season):
    """Era-appropriate 'School Mascot' display name for the given canonical
    team and season."""
    history = NCAA_TEAM_DISPLAY_HISTORY.get(team)
    if history:
        s = int(season)
        for start, end, school, mascot in history:
            if start <= s <= end:
                return _full_name_of(school, mascot)
    return _full_name_of(team, team_mascot.get(team))


def current_full_name(team):
    """The team's most recent display name (dropdowns / current snapshot)."""
    history = NCAA_TEAM_DISPLAY_HISTORY.get(team)
    if history:
        _, _, school, mascot = history[-1]
        return _full_name_of(school, mascot)
    return _full_name_of(team, team_mascot.get(team))


def historical_full_names(team):
    """Prior display names (most recent first), excluding the current one.
    Used to render '(formerly X / Y)' hints in the Team Summary dropdown."""
    history = NCAA_TEAM_DISPLAY_HISTORY.get(team)
    if not history:
        return []
    current = _full_name_of(history[-1][2], history[-1][3])
    seen = {current}
    out = []
    for _, _, school, mascot in reversed(history[:-1]):
        name = _full_name_of(school, mascot)
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


# ── CFP + Conference championship attribution ────────────────────────────────
print('Building championship attribution...')
cfp_outcomes = {}        # season → {champion, runner_up, final_score, appearances}
conf_champs = {}         # (team, season) → conference name (e.g., 'SEC')

# Tier-based postseason week labels (matches salaam.py tier numbering).
# Week 100 covers all conference championship games (regardless of whether
# CFBD classified them as postseason or regular). Bowls + CFP First Round
# collapse into 101; later CFP rounds get their own slot.
POSTSEASON_LABELS = {
    100: 'Conference Championships',
    101: 'Bowls / CFP 1st Round',
    102: 'CFP Quarterfinals',
    103: 'CFP Semifinals',
    104: 'National Championship',
}

# Conferences we attribute champions for - both modern P5 buckets and their
# historical predecessors (Big 8 → Big 12, Pac-10 → Pac-12), plus Big East and
# the dissolved Southwest Conference.
HISTORICAL_P5 = {'ACC', 'Big Ten', 'Big 12', 'Big 8', 'Pac-10', 'Pac-12',
                 'SEC', 'Big East', 'Southwest'}


def _conf_record_champions(year_games, members):
    """Compute team(s) with the best regular-season conference record. Returns
    list (multiple = ties / co-champions). Min 4 conf games to count."""
    record = {team: {'w': 0, 'l': 0, 't': 0} for team in members}
    for g in year_games:
        if not g.get('conferenceGame') or g.get('seasonType') != 'regular' or not g.get('completed'):
            continue
        h, a = g['homeTeam'], g['awayTeam']
        if h not in members or a not in members:
            continue
        hp, ap = g.get('homePoints'), g.get('awayPoints')
        if hp is None or ap is None:
            continue
        if hp > ap:   record[h]['w'] += 1; record[a]['l'] += 1
        elif hp < ap: record[a]['w'] += 1; record[h]['l'] += 1
        else:         record[h]['t'] += 1; record[a]['t'] += 1

    def wp(r):
        n = r['w'] + r['l'] + r['t']
        return -1.0 if n < 4 else (r['w'] + 0.5 * r['t']) / n

    if not record:
        return []
    best = max(wp(r) for r in record.values())
    if best <= 0:
        return []
    return sorted([t for t, r in record.items() if wp(r) == best])


def _detect_title_game(year_games, members):
    """Return the title-game winner if a championship game can be identified.
    Layered detection:
      1) Game notes contain "championship" (CFBD has these for 2022+).
      2) Neutral-site conference game between two members in the standard
         CCG window (mid-Nov through mid-Dec). seasonType varies (regular
         in modern years, postseason in some older years like 1994 SEC),
         and CFBD's neutralSite flag is unreliable pre-2003 - so we just
         take the latest qualifying game in the window. The Dec 15 cutoff
         keeps BCS/CFP National Championships out (those are Jan 1+).
    Returns team name (string) or None."""
    # Hardcoded CCG overrides (2001-2007 games CFBD misclassifies as regular).
    for g in year_games:
        if g.get('id') in CCG_OVERRIDE_IDS:
            if g.get('homeTeam') not in members or g.get('awayTeam') not in members:
                continue
            hp, ap = g.get('homePoints'), g.get('awayPoints')
            if hp is None or ap is None:
                continue
            return g['homeTeam'] if hp >= ap else g['awayTeam']

    # CFBD notes
    for g in year_games:
        if not g.get('completed'):
            continue
        if g.get('homeTeam') not in members or g.get('awayTeam') not in members:
            continue
        notes = (g.get('notes') or '').lower()
        if 'championship' not in notes:
            continue
        hp, ap = g.get('homePoints'), g.get('awayPoints')
        if hp is None or ap is None:
            continue
        return g['homeTeam'] if hp >= ap else g['awayTeam']

    # Neutral-site heuristic - date-window based (handles year-by-year
    # inconsistency in seasonType + week numbering).
    cands = []
    for g in year_games:
        if not g.get('completed') or not g.get('conferenceGame') or not g.get('neutralSite'):
            continue
        if g.get('homeTeam') not in members or g.get('awayTeam') not in members:
            continue
        if g.get('homePoints') is None or g.get('awayPoints') is None:
            continue
        date_str = (g.get('startDate') or '')[:10]
        if not date_str:
            continue
        # CCG window: Nov 15 → Dec 20 (inclusive). The Dec 20 cutoff catches
        # COVID-shifted dates (2020 Big 12 CCG was Dec 19) and any future year
        # where weather or scheduling pushes a CCG late. Bowls + CFP First
        # Round happen in this window too, but they're inter-conference so
        # the same-conf members filter excludes them.
        month_day = date_str[5:10]
        if not ('11-15' <= month_day <= '12-20'):
            continue
        cands.append((date_str, g))
    if cands:
        cands.sort(key=lambda x: x[0])
        _, g = cands[-1]
        return g['homeTeam'] if g['homePoints'] >= g['awayPoints'] else g['awayTeam']

    return None


for f in sorted((DATA_DIR / 'games').glob('games_*.json')):
    year = int(f.stem.split('_')[1])
    raw = json.loads(f.read_text())

    # Build per-conference team rosters for this year
    teams_year = json.loads((DATA_DIR / 'teams' / f'teams_{year}.json').read_text())
    by_conf = {}
    for t in teams_year:
        c = t.get('conference')
        if c in HISTORICAL_P5:
            by_conf.setdefault(c, set()).add(t['school'])

    for conf_name, members in by_conf.items():
        # No champion while any game between two members is still unplayed
        # (the title game included). Otherwise the best-record fallback
        # crowns whoever leads the conference in October.
        if any(not g.get('completed') and g.get('homeTeam') in members
               and g.get('awayTeam') in members for g in raw):
            continue
        title_winner = _detect_title_game(raw, members)
        if title_winner:
            # Title game determined - single official champion
            conf_champs[(title_winner, year)] = conf_name
        else:
            # No title game (or pre-CCG era) - best conf record, ties = co-champions
            for team in _conf_record_champions(raw, members):
                conf_champs[(team, year)] = conf_name

    post = [g for g in raw if g.get('seasonType') == 'postseason' and g.get('completed')]
    if not post or year < CFP_FIRST_SEASON:
        continue

    title_game = None
    for g in post:
        notes = (g.get('notes') or '').lower()
        if 'national championship' in notes:
            title_game = g
            break
    if title_game is None:
        continue

    if title_game['homePoints'] > title_game['awayPoints']:
        champ, ru = title_game['homeTeam'], title_game['awayTeam']
        score = f"{int(title_game['homePoints'])}-{int(title_game['awayPoints'])}"
    else:
        champ, ru = title_game['awayTeam'], title_game['homeTeam']
        score = f"{int(title_game['awayPoints'])}-{int(title_game['homePoints'])}"

    cfp_appearances = set()
    for g in post:
        notes = (g.get('notes') or '').lower()
        if 'college football playoff' in notes or 'cfp ' in notes:
            cfp_appearances.add(g['homeTeam'])
            cfp_appearances.add(g['awayTeam'])

    cfp_outcomes[year] = {
        'era':          'CFP',
        'champion':     champ,
        'runner_up':    ru,
        'final_score':  score,
        'appearances':  cfp_appearances,
    }


# Layer in BCS-era champions from the hardcoded table. CFBD's notes-based
# detection is unreliable pre-2006 because the BCS title rotated through
# Fiesta/Sugar/Rose/Orange - those games' notes don't mention "BCS championship".
# Also include co_champion when AP picked a different team than the BCS title game.
for year, info in BCS_CHAMPIONS.items():
    co_champ = AP_OVERRIDES.get(year)  # AP picked a different team
    cfp_outcomes[year] = {
        'era':            'BCS',
        'champion':       info['champion'],
        'co_champion':    co_champ,
        'runner_up':      info['runner_up'],
        'final_score':    info['final_score'],
        'appearances':    set(),
        'selectors':      {info['champion']: ['BCS', 'Coaches']},  # primary
    }
    if co_champ:
        cfp_outcomes[year]['selectors'][co_champ] = ['AP']

# Add CFP selectors so per-team badges render uniformly
for year, out in cfp_outcomes.items():
    if out['era'] == 'CFP' and 'selectors' not in out:
        out['selectors'] = {out['champion']: ['CFP']}

# Poll era (1982-1997). Each year has AP champion + Coaches champion (often the
# same team). When they agree, the team gets selectors=['AP','Coaches']. When
# they split, each team gets only their own selector.
for year, polls in POLL_CHAMPIONS.items():
    ap_champ      = polls['AP']
    coaches_champ = polls['Coaches']
    selectors = {}
    selectors.setdefault(ap_champ,      []).append('AP')
    selectors.setdefault(coaches_champ, []).append('Coaches')
    is_split = ap_champ != coaches_champ
    cfp_outcomes[year] = {
        'era':            'Poll',
        'champion':       ap_champ,                       # AP gets the primary slot
        'co_champion':    coaches_champ if is_split else None,
        'runner_up':      None,                           # no title game in poll era
        'final_score':    '',
        'appearances':    set(),
        'selectors':      selectors,
    }


def cfp_status(team, season):
    """0 = none, 1 = runner-up, 2 = champion (or co-champion). Works across CFP/BCS/Poll."""
    out = cfp_outcomes.get(int(season))
    if not out:
        return 0
    if team == out['champion'] or team == out.get('co_champion'):
        return 2
    if team == out.get('runner_up'):
        return 1
    return 0


def cfp_appearance(team, season):
    out = cfp_outcomes.get(int(season))
    if not out:
        return 0
    return 1 if team in out['appearances'] else 0


def champ_era(season):
    """Returns 'CFP', 'BCS', 'Poll', or '' (no champion attribution available)."""
    out = cfp_outcomes.get(int(season))
    return out['era'] if out else ''


def title_selectors(team, season):
    """Returns the list of selector(s) (e.g. ['AP'], ['AP','Coaches'], ['BCS','Coaches'])
    that named this team national champion in this season. Empty list if not a champion."""
    out = cfp_outcomes.get(int(season))
    if not out:
        return []
    return out.get('selectors', {}).get(team, [])


def conf_champ(team, season):
    """Returns the conference name string if team won their conference championship game that year, else ''."""
    return conf_champs.get((team, int(season)), '')


# ── Postseason week labels (tier-based, era-agnostic) ─────────────────────────
def week_label(season, wk):
    wk = int(wk)
    if wk < 100:
        return f'Week {wk}'
    return POSTSEASON_LABELS.get(wk, 'Postseason')


def snapshot_label(season, wk, flag):
    base = week_label(season, wk)
    if flag == 1:
        return f'{base} · End of regular season'
    if flag == 2:
        return f'{base} · End of playoffs'
    return base


# ── Helpers ───────────────────────────────────────────────────────────────────
def clean(val):
    if pd.isna(val):
        return ''
    return str(val)


def slug(name):
    return re.sub(r'[^\w]', '_', name).strip('_')


# generate_data.py builds last_match strings using the canonical school name
# (e.g. "W 27-21 vs. Arkansas State" for a 1995 game when the opponent was
# actually the Indians, not the Red Wolves yet). Rewrite the opponent portion
# with the era-appropriate full name so historical Team Summary / Standings
# views read correctly. Handles `vs.`, `@`, and `vs. (N)` (neutral-site).
_LAST_MATCH_RE = re.compile(r'^([WLT])\s+(\d+\s*-\s*\d+)\s+(vs\.?(?:\s*\(N\))?|@)\s+(.+)$')

def era_aware_last_match(raw, season):
    if not raw:
        return raw
    m = _LAST_MATCH_RE.match(str(raw))
    if not m:
        return raw
    letter, score, venue, opponent = m.groups()
    return f"{letter} {score} {venue} {full_name(opponent.strip(), season)}"


def _played(result):
    """True iff this row represents an actual game played. Upstream now
    writes empty strings for non-game-days (was 'Bye / No Game' previously)
    - both must be treated as "didn't play" or the forward-fill of
    last_match breaks for any week a team had a bye."""
    if result is None or pd.isna(result):
        return False
    s = str(result).strip()
    return s not in ('', 'Bye / No Game')


df['is_game_day']      = df['lastgame'].apply(_played).astype(int)
df['is_end_of_season'] = df['season_flag'].isin([1, 2]).astype(int)


# Per-(team, ranking_id) conference rank - position within the team's
# conference at that snapshot, sorted by overall REACT rank. Lets the
# Standings / Champions tabs show CONF # alongside OVR # (mirrors ZIDANE).
print('Computing conference ranks...')
conf_rank_map = {}
for ranking_id, group in df.groupby('ranking_id'):
    season = int(group['season'].iloc[0])
    counter = {}
    for _, r in group.sort_values('rank').iterrows():
        c = conf(r['name'], season)
        counter[c] = counter.get(c, 0) + 1
        conf_rank_map[(r['name'], int(ranking_id))] = counter[c]


def conf_rank(team, ranking_id):
    return conf_rank_map.get((team, int(ranking_id)))


# Per-(team, season) forward-filled last game. Keying by season prevents
# cross-season carry-forward - at the start of a new season, teams that
# haven't played yet correctly show empty rather than their previous-season
# bowl/playoff result.
_last_game_history = {}
for (team, season), tdf in df[df['is_game_day'] == 1].sort_values('season_week').groupby(['name', 'season']):
    _last_game_history[(team, int(season))] = (
        list(tdf['season_week']),
        list(tdf['lastgame']),
        [team_game_date(team, sw, d) for sw, d in zip(tdf['season_week'], tdf['date'])],
    )


def last_game_as_of(team, sw, season):
    entry = _last_game_history.get((team, int(season)))
    if not entry:
        return ''
    sws, games_list, _ = entry
    idx = bisect_right(sws, sw) - 1
    return games_list[idx] if idx >= 0 else ''


def last_game_date_as_of(team, sw, season):
    entry = _last_game_history.get((team, int(season)))
    if not entry:
        return ''
    sws, _, dates = entry
    idx = bisect_right(sws, sw) - 1
    return dates[idx] if idx >= 0 else ''


# Per-season last regular-season week
_rs_end_sw = (
    df[df['season_flag'] == 1]
    .groupby('season')['season_week']
    .max()
    .to_dict()
)


def is_postseason(season, sw):
    rs_end = _rs_end_sw.get(season)
    if rs_end is None:
        return False
    return sw > rs_end


# Regular-season-end record per (team, season)
_reg_record_lookup = {
    (row['name'], int(row['season'])): row['record']
    for _, row in df[df['season_flag'] == 1].iterrows()
}


def _parse_record(rec):
    if not rec or pd.isna(rec):
        return None
    parts = str(rec).split('-')
    try:
        if len(parts) == 2:
            return int(parts[0]), int(parts[1]), 0
        if len(parts) == 3:
            return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    return None


def playoff_record(full_record, regular_record):
    f = _parse_record(full_record)
    r = _parse_record(regular_record)
    if not f or not r:
        return ''
    pw = f[0] - r[0]
    pl = f[1] - r[1]
    if pw < 0 or pl < 0:
        return ''
    return f'{pw}-{pl}'


# ── Title odds (season + CFP Monte Carlo, playoff_sim.py) ──────────────────────
# Every weekly snapshot from 2014 on simulates the rest of the season, the
# conference title games, the selection committee (committee_model.py) and the
# playoff. Finished seasons come from a per-season cache (title_odds_cache/).
print('Computing title odds (season + CFP Monte Carlo)...')
import playoff_sim
_g_sim, _r_sim, _cfp_sim = playoff_sim.load_inputs()
_po, _brackets = playoff_sim.compute_cached(_g_sim, _r_sim, _cfp_sim, int(df['season'].max()))
_odds = {}
for (s_, w_), x in _po.groupby(['season', 'week']):
    x = x.copy()
    for col in ('champ', 'field'):
        # Ties (e.g. several teams at 100%) break by name so ranks don't depend on pandas' sort.
        pos = x[x[col] > 0].sort_values([col, 'team'], ascending=[False, True], kind='stable')
        x[col + '_rank'] = x['team'].map(dict(zip(pos['team'], range(1, len(pos) + 1))))
    for row in x.itertuples(index=False):
        _odds[(int(s_), int(w_), row.team)] = row


def proj_fields(team, season, week):
    """Projected regular-season record for Standings' Proj Record bar: the
    10th/50th/90th percentile of simulated wins, while games remain."""
    o = _odds.get((int(season), int(week), team))
    if o is None or not hasattr(o, 'proj_mid') or pd.isna(o.proj_mid):
        return {}
    return {'proj': [int(o.proj_lo), int(o.proj_mid), int(o.proj_hi)], 'proj_games': int(o.proj_games)}


def odds_fields(team, season, week):
    """Title / playoff / bye odds for a snapshot row (none before 2014)."""
    o = _odds.get((int(season), int(week), team))
    if o is None:
        return {}
    rk = lambda v: None if pd.isna(v) else int(v)
    return {'title_odds': round(float(o.champ), 4), 'title_odds_rank': rk(o.champ_rank),
            'cfp_odds': round(float(o.field), 4), 'cfp_odds_rank': rk(o.field_rank),
            'bye_odds': round(float(o.bye), 4) if playoff_sim.fmt(season) != 'four' else None,
            'conf_odds': round(float(o.conf), 4)}


# ── 1. Current standings ──────────────────────────────────────────────────────
print('Writing current_standings.json...')
latest_id = int(df['ranking_id'].max())
latest = df[df['ranking_id'] == latest_id].sort_values('rank').copy()
latest_date = str(latest['date'].iloc[0]) if not latest.empty else ''
latest_season = int(latest['season'].iloc[0]) if not latest.empty else None

standings_data = {
    'updated': latest_date,
    'season':  latest_season,
    'teams': [
        {
            'rank':            int(r['rank']),
            'conf_rank':       conf_rank(r['name'], r['ranking_id']),
            'team':            r['name'],
            'display_name':    full_name(r['name'], r['season']),
            'conference':      conf(r['name'], r['season']),
            'conference_raw':  conf_raw(r['name'], r['season']),
            'rating':          round(float(r['rating']), 3),
            'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
            'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
            'rank_o':          int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
            'rank_d':          int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
            'record':          clean(r['record']),
            'last_match':      era_aware_last_match(clean(r['lastgame']) if _played(r['lastgame']) else last_game_as_of(r['name'], r['season_week'], r['season']), r['season']),
            'cfp_status':       cfp_status(r['name'], r['season']),
            'cfp_appearance':   cfp_appearance(r['name'], r['season']),
            'champ_era':        champ_era(r['season']),
            'title_selectors':  title_selectors(r['name'], r['season']),
            'conference_champ': conf_champ(r['name'], r['season']),
            **odds_fields(r['name'], r['season'], r['week']),
            **proj_fields(r['name'], r['season'], r['week']),
        }
        for _, r in latest.iterrows()
    ],
}
with open(OUT_DIR / 'current_standings.json', 'w') as f:
    json.dump(standings_data, f, separators=(',', ':'))

# ── 2. GOAT table ─────────────────────────────────────────────────────────────
print('Writing GOAT files...')

# Short / disrupted seasons - flagged on GOAT/Champions/Standings/TeamSummary
# rows so the UI can tag them inline + footnote.
SHORT_SEASONS = {
    2020: {
        'tag': 'COVID',
        'category': 'covid',
        'note': "Conferences ran independent schedules in 2020 with very few cross-conference games. Game counts ranged from 4 to 13 per team. Cross-cluster calibration is weak - some ratings will look inflated relative to AP/Coaches polls.",
    },
}


def _build_goat(rows, sort_field='rating'):
    """Top-50 single-season list ranked by sort_field (rating / rating_o /
    rating_d). The all-time 'rank' is the position in THIS sort, so the
    Offense list ranks by offense, etc. Mirrors DILLON's six goat files."""
    # Length rounds down to the nearest 10, capped at 50. The RS pool (all
    # teams) is huge so it always hits 50; the champions-only PS pool rounds
    # down (e.g. 43 champion seasons -> top 40).
    _n = min(50, (len(rows) // 10) * 10)
    top = rows.sort_values(sort_field, ascending=False).head(_n).reset_index(drop=True)
    out = []
    for i, (_, r) in enumerate(top.iterrows()):
        reg = _reg_record_lookup.get((r['name'], int(r['season'])), '')
        s = int(r['season'])
        out.append({
            'rank':            i + 1,
            'team':            r['name'],
            'display_name':    full_name(r['name'], r['season']),
            'conference':      conf(r['name'], r['season']),
            'conference_raw':  conf_raw(r['name'], r['season']),
            'season':          s,
            'short_season':          s in SHORT_SEASONS,
            'short_season_tag':      SHORT_SEASONS.get(s, {}).get('tag', '')      if s in SHORT_SEASONS else '',
            'short_season_category': SHORT_SEASONS.get(s, {}).get('category', '') if s in SHORT_SEASONS else '',
            'short_season_note':     SHORT_SEASONS.get(s, {}).get('note', '')     if s in SHORT_SEASONS else '',
            'rating':          round(float(r['rating']), 3),
            'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
            'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
            'rank_o':          int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
            'rank_d':          int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
            'record':          clean(r['record']),
            'regular_record':  reg,
            'playoff_record':  playoff_record(r['record'], reg),
            'cfp_status':       cfp_status(r['name'], r['season']),
            'cfp_appearance':   cfp_appearance(r['name'], r['season']),
            'champ_era':        champ_era(r['season']),
            'title_selectors':  title_selectors(r['name'], r['season']),
            'conference_champ': conf_champ(r['name'], r['season']),
        })
    return out


# Six GOAT files: {Rating, Offense, Defense} x {RS-end, PS-end}. PS-end is
# restricted to national-title contenders (champ via any selector OR title-game
# runner-up) so the list shows actual championship contenders; RS-end is ALL
# teams (best regular seasons regardless of the postseason - e.g. high-octane
# offenses that never reached the title game). Mirrors DILLON's split exactly.
rs_rows = df[df['season_flag'] == 1].copy()
ps_rows = df[df['season_flag'] == 2].copy()
ps_rows = ps_rows[ps_rows.apply(lambda r: cfp_status(r['name'], r['season']) == 2, axis=1)].copy()  # champions only

goat_files = [
    ('goat_rs.json',   rs_rows, 'rating'),
    ('goat_ps.json',   ps_rows, 'rating'),
    ('goat_rs_o.json', rs_rows, 'rating_o'),
    ('goat_rs_d.json', rs_rows, 'rating_d'),
    ('goat_ps_o.json', ps_rows, 'rating_o'),
    ('goat_ps_d.json', ps_rows, 'rating_d'),
]
for _fname, _src, _field in goat_files:
    with open(OUT_DIR / _fname, 'w') as f:
        json.dump(_build_goat(_src, _field), f, separators=(',', ':'))

# ── 3. Per-team JSON files ────────────────────────────────────────────────────
print('Writing per-team JSON files...')
team_data = df[(df['is_game_day'] == 1) | (df['is_end_of_season'] == 1)].copy()
team_data = team_data.sort_values(['name', 'season', 'season_week'])

all_teams = sorted(df['name'].unique())
teams_index = []

for team in all_teams:
    tdf = team_data[team_data['name'] == team]
    if len(tdf) == 0:
        continue

    team_slug = slug(team)
    most_recent_season = int(tdf['season'].max())
    # Every conference bucket the team has been in across all seasons
    # (lets the conference pill filter on Team Summary catch teams that
    # have switched leagues - USC pre-2024 Pac-12 vs USC 2024+ Big Ten).
    team_seasons_played = sorted(tdf['season'].unique())
    all_confs = sorted(set(conf(team, s) for s in team_seasons_played))
    teams_index.append({
        'name':              team,
        'display_name':      current_full_name(team),
        'historical_names':  historical_full_names(team),
        'conference':        conf(team, most_recent_season),
        'all_conferences':   all_confs,
        'slug':              team_slug,
    })

    seasons = {}
    for season, sdf in tdf.groupby('season'):
        rs_end = _rs_end_sw.get(season)
        final_reg = _reg_record_lookup.get((team, int(season)))
        entries = []
        for _, r in sdf.sort_values('season_week').iterrows():
            in_post = (rs_end is not None) and (r['season_week'] > rs_end) and (final_reg is not None)
            if in_post:
                reg = final_reg
                po  = playoff_record(r['record'], final_reg)
            else:
                reg = clean(r['record'])
                po  = ''
            entries.append({
                'date':              clean(r['date']),
                'season_week':       float(r['season_week']),
                'week':              int(r['week']),
                'week_label':        week_label(season, r['week']),
                'display_name':      full_name(team, season),
                'rating':            round(float(r['rating']), 3),
                'rating_o':          round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
                'rating_d':          round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
                'rank_o':            int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
                'rank_d':            int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
                'rank':              int(r['rank']),
                'conf_rank':         conf_rank(team, r['ranking_id']),
                'record':            clean(r['record']),
                'regular_record':    reg,
                'playoff_record':    po,
                'last_match':        era_aware_last_match(clean(r['lastgame']) if _played(r['lastgame']) else last_game_as_of(team, r['season_week'], season), season),
                'game_date':         team_game_date(team, r['season_week'], None) if _played(r['lastgame']) else None,
                'is_end_of_season':  int(r['is_end_of_season']),
                'season_flag':       int(r['season_flag']),
                'is_playoff':        int(is_postseason(season, r['season_week'])),
                'cfp_status':        cfp_status(team, season),
                'cfp_appearance':    cfp_appearance(team, season),
                'champ_era':         champ_era(season),
                'title_selectors':   title_selectors(team, season),
                'conference_champ':  conf_champ(team, season),
                'conference':        conf(team, season),
                'conference_raw':    conf_raw(team, season),
                **odds_fields(team, season, r['week']),
                **proj_fields(team, season, r['week']),
            })
        seasons[int(season)] = entries

    with open(OUT_DIR / 'teams' / f'{team_slug}.json', 'w') as f:
        json.dump({
            'team':          team,
            'display_name':  current_full_name(team),
            'conference':    conf(team, most_recent_season),
            'seasons':       seasons,
        }, f, separators=(',', ':'))

teams_index.sort(key=lambda x: x['name'])
with open(OUT_DIR / 'teams_index.json', 'w') as f:
    json.dump(teams_index, f, separators=(',', ':'))

# ── 4. Season standings files ─────────────────────────────────────────────────
print('Writing season standings files...')
all_seasons = sorted(df['season'].unique())

for season in all_seasons:
    sdf = df[df['season'] == season]
    snapshots = []
    for ranking_id, rdf in sdf.groupby('ranking_id'):
        rdf = rdf.sort_values('rank')
        snap_sw   = rdf['season_week'].iloc[0]
        snap_date = clean(rdf['date'].iloc[0])
        wk        = int(rdf['week'].iloc[0])
        flag      = int(rdf['season_flag'].iloc[0])
        label     = snapshot_label(season, wk, flag)

        rs_end = _rs_end_sw.get(season)
        in_post = (rs_end is not None) and (snap_sw > rs_end)

        teams_snap = []
        for _, r in rdf.iterrows():
            if in_post:
                reg = _reg_record_lookup.get((r['name'], int(season)), r['record'])
                po  = playoff_record(r['record'], reg)
            else:
                reg = clean(r['record'])
                po  = ''
            played_today = _played(r['lastgame'])
            teams_snap.append({
                'rank':            int(r['rank']),
                'conf_rank':       conf_rank(r['name'], r['ranking_id']),
                'team':            r['name'],
                'display_name':    full_name(r['name'], season),
                'conference':      conf(r['name'], season),
                'conference_raw':  conf_raw(r['name'], season),
                'rating':          round(float(r['rating']), 3),
                'rating_o':        round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
                'rating_d':        round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
                'rank_o':          int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
                'rank_d':          int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
                'record':          clean(r['record']),
                'regular_record':  reg,
                'playoff_record':  po,
                'last_match':      era_aware_last_match(clean(r['lastgame']) if played_today else last_game_as_of(r['name'], snap_sw, season), season),
                'last_match_date': team_game_date(r['name'], snap_sw, snap_date) if played_today else last_game_date_as_of(r['name'], snap_sw, season),
                'cfp_status':       cfp_status(r['name'], season),
                'cfp_appearance':   cfp_appearance(r['name'], season),
                'champ_era':        champ_era(season),
                'title_selectors':  title_selectors(r['name'], season),
                'conference_champ': conf_champ(r['name'], season),
                **odds_fields(r['name'], season, wk),
                **proj_fields(r['name'], season, wk),
            })
        snapshots.append({
            'date':        snap_date,
            'season_week': float(snap_sw),
            'week':        wk,
            'label':       label,
            'teams':       teams_snap,
        })

    snapshots.sort(key=lambda x: x['season_week'])
    with open(OUT_DIR / 'seasons' / f'{int(season)}.json', 'w') as f:
        json.dump({'season': int(season), 'snapshots': snapshots}, f, separators=(',', ':'))

seasons_meta = {
    'seasons':    [int(s) for s in reversed(all_seasons)],
    'first_date': str(games['date'].min().date()),
    'last_date':  str(games['date'].max().date()),
    'generated_at': datetime.now(timezone.utc).isoformat(),
    'disrupted_seasons': {
        str(year): {'tag': info['tag'], 'category': info['category'], 'note': info['note']}
        for year, info in SHORT_SEASONS.items()
    },
}
with open(OUT_DIR / 'seasons_index.json', 'w') as f:
    json.dump(seasons_meta, f, separators=(',', ':'))

# ── Playoff odds tab (docs/data/playoff_odds/) ────────────────────────────────
# Same schema as the other fleet sites: per season, a snapshot for every week
# from selection day on, with seeds, games so far, and the chance to get past
# each round (last = title odds).
print('Writing playoff_odds/...')
(OUT_DIR / 'playoff_odds').mkdir(parents=True, exist_ok=True)
_rt = df.set_index(['season', 'week', 'name'])
_po_seasons = []
_int_or_none = lambda v: None if pd.isna(v) else int(v)
for season in sorted(_brackets, reverse=True):
    names, short = playoff_sim.round_names(season)
    enter = playoff_sim.entry_rounds(season)
    four = playoff_sim.fmt(season) == 'four'
    keys = ['F', 'champ'] if four else ['QF', 'SF', 'F', 'champ']
    rnd_ix = {'R1': 1, 'QF': 2, 'SF': 3 - four * 2, 'F': 4 - four * 2}
    snaps = []
    for snap_date, (seeds, matchups, n_sims, odds, wk) in sorted(_brackets[season].items()):
        odds = odds.set_index('team')
        series = {}
        for rnd, ta, tb, sc, winner in matchups:
            for me, opp in ((ta, tb), (tb, ta)):
                e = {'round': short[rnd_ix[rnd] - 1], 'opp': full_name(opp, season), 'w': int(winner == me),
                     'l': int(winner == opp), 'best_of': 1, 'done': winner is not None, 'won': winner == me}
                if sc is not None:
                    mine, theirs = (sc[2], sc[3]) if sc[0] == me else (sc[3], sc[2])
                    e['score'] = f"{int(mine)}-{int(theirs)}"
                series.setdefault(me, []).append(e)
        teams_ = []
        for team, seed in seeds.items():
            if team not in odds.index or (season, wk, team) not in _rt.index:
                continue
            pr = odds.loc[team]
            r = _rt.loc[(season, wk, team)]
            ser = series.get(team, [])
            teams_.append({
                'team': full_name(team, season), 'seed': int(seed), 'enter': int(enter[seed]),
                'rating': round(float(r['rating']), 2), 'rank': _int_or_none(r['rank']),
                'rating_o': None if pd.isna(r['rating_o']) else round(float(r['rating_o']), 2),
                'rank_o': _int_or_none(r['rank_o']),
                'rating_d': None if pd.isna(r['rating_d']) else round(float(r['rating_d']), 2),
                'rank_d': _int_or_none(r['rank_d']),
                'adv': [round(float(pr[k]), 4) for k in keys],
                'eliminated': any(x['done'] and not x['won'] for x in ser),
                'series': ser,
            })
        played = [m for m in matchups if m[4] is not None]
        live = [m for m in matchups if m[4] is None]
        if any(t['adv'][-1] >= 1.0 for t in teams_):
            stage = 'Champion'
        elif not played:
            stage = 'Before playoffs'
        else:
            stage = names[min(rnd_ix[m[0]] for m in live) - 1]
        snaps.append({'date': snap_date, 'stage': stage, 'n_sims': int(n_sims), 'results': [],
                      'teams': teams_})
    _po_seasons.append({'season': int(season), 'rounds': names, 'rounds_short': short, 'snapshots': snaps})
    with open(OUT_DIR / 'playoff_odds' / f'{season}.json', 'w') as f:
        json.dump(_po_seasons[-1], f, separators=(',', ':'))
with open(OUT_DIR / 'playoff_odds' / 'index.json', 'w') as f:
    json.dump({'n_sims': playoff_sim.N_SIMS, 'current_season': int(df['season'].max()),
               'seasons': [x['season'] for x in _po_seasons]}, f, separators=(',', ':'))
print(f'  {len(_po_seasons)} seasons of playoff odds written')

# ── Weekly Matchups tab (docs/data/weekly_matchups/) ──────────────────────────
# Every FBS game of a week previewed from the ratings going into it (win
# probability, line, O/U) plus its stakes: each team's CFP and title odds
# with a win vs a loss, from the season sim split by that game's result.
# 2014 on; finished seasons are cached (weekly_matchups.py, matchups_cache/).
import weekly_matchups
print('Writing weekly_matchups/...')
(OUT_DIR / 'weekly_matchups').mkdir(parents=True, exist_ok=True)
_cur = int(df['season'].max())
_wm_all = weekly_matchups.build_cached(_g_sim, _r_sim, _cfp_sim, _cur)
# Seasons before the CFP sim (1983-2013): Quality only, placed within the CFP era's distribution (so no
# 2014+ value moves), for Rivalries; the Weekly Matchups tab stays 2014 on.
import matchup_history
_wm_hist = matchup_history.history(_g_sim)
weekly_matchups.add_juice({**_wm_all, **_wm_hist}, {s for s in _wm_all if s != _cur})   # ranked against completed seasons
for _s, _weeks in _wm_all.items():
    for _w in _weeks:
        for _g in _w['games']:
            if _g['stakes'] is not None:
                _g['stakes'] = {'home': _g['stakes'][_g['home']], 'away': _g['stakes'][_g['away']]}
            _g['home_school'], _g['away_school'] = _g['home'], _g['away']
            _g['home'], _g['away'] = full_name(_g['home'], _s), full_name(_g['away'], _s)
    with open(OUT_DIR / 'weekly_matchups' / f'{_s}.json', 'w') as f:
        json.dump({'season': _s, 'weeks': _weeks}, f, separators=(',', ':'))
with open(OUT_DIR / 'weekly_matchups' / 'index.json', 'w') as f:
    json.dump({'seasons': sorted(_wm_all, reverse=True), 'current_season': _cur,
               'n_sims': weekly_matchups.N_SIMS}, f, separators=(',', ':'))
print(f'  {len(_wm_all)} season(s) of weekly matchups written')

# Rivalries (after the display-name pass: stakes are home/away, schools in *_school)
import rivalries
print('Writing rivalries/...')
rivalries.build({**_wm_hist, **_wm_all}, full_name, slug, _g_sim)

# ── 5. Champions table (CFP + BCS + Poll eras) ────────────────────────────────
print('Writing champions.json...')


def _team_block(team_name, season, sdf, selectors):
    """Build a {team, conference, rating, ...} dict for a champion or RU.
    Returns None if the team has no flag=2 row in this season's data (e.g.,
    1982 warm-up, missing data)."""
    rows = sdf[sdf['name'] == team_name]
    reg = _reg_record_lookup.get((team_name, season), '')
    base = {
        'team':             team_name,
        'display_name':     full_name(team_name, season),
        'conference':       conf(team_name, season),
        'conference_raw':   conf_raw(team_name, season),
        'conference_champ': conf_champ(team_name, season),
        'selectors':        selectors,           # ['AP'], ['AP','Coaches'], etc.
        'regular_record':   reg,
    }
    if rows.empty:
        # No rating snapshot available (warm-up window). Surface the team without metrics.
        base.update({'rating': None, 'rating_o': None, 'rating_d': None,
                     'rank': None, 'rank_o': None, 'rank_d': None,
                     'conf_rank': None, 'record': '', 'playoff_record': ''})
        return base
    r = rows.iloc[0]
    base.update({
        'rating':         round(float(r['rating']), 3),
        'rating_o':       round(float(r['rating_o']), 3) if 'rating_o' in r and not pd.isna(r['rating_o']) else None,
        'rating_d':       round(float(r['rating_d']), 3) if 'rating_d' in r and not pd.isna(r['rating_d']) else None,
        'rank':           int(r['rank']),
        'rank_o':         int(r['rank_o']) if 'rank_o' in r and not pd.isna(r['rank_o']) else None,
        'rank_d':         int(r['rank_d']) if 'rank_d' in r and not pd.isna(r['rank_d']) else None,
        'conf_rank':      conf_rank(team_name, r['ranking_id']),
        'record':         clean(r['record']),
        'playoff_record': playoff_record(r['record'], reg),
    })
    return base


def _list_fields(team_name, season, is_champ):
    """League History lists (as DUNCAN's champions.json): ratings going into the title game (*_pre, the last
    snapshot before the season's final one) and, for a champion, its rating and CFP title odds at the end of
    the regular season (rating_rs, rs_title_odds; odds from 2014 on)."""
    sw = df[df['season'] == season]
    out = {}
    fin = sw.loc[sw['season_flag'] == 2, 'season_week']
    if len(fin):
        before = sw[sw['season_week'] < fin.iloc[0]]
        if len(before):
            p = before[before['season_week'] == before['season_week'].max()]
            p = p[p['name'] == team_name]
            if len(p):
                p = p.iloc[0]
                out.update({'rating_pre': round(float(p['rating']), 3), 'rank_pre': int(p['rank']),
                            'rating_o_pre': round(float(p['rating_o']), 3), 'rating_d_pre': round(float(p['rating_d']), 3),
                            'rank_o_pre': int(p['rank_o']), 'rank_d_pre': int(p['rank_d']),
                            'playoff_record_pre': playoff_record(p['record'], _reg_record_lookup.get((team_name, season), ''))})
    if is_champ:
        rs = sw[(sw['season_flag'] == 1) & (sw['name'] == team_name)]
        if len(rs):
            rs = rs.iloc[0]
            out['rating_rs'] = round(float(rs['rating']), 3)
            o = odds_fields(team_name, season, rs['week'])
            if o.get('title_odds') is not None:
                out['rs_title_odds'] = o['title_odds']
                out['rs_title_odds_rank'] = o['title_odds_rank']
    return out


champions = []
for season in sorted(cfp_outcomes.keys(), reverse=True):
    out = cfp_outcomes[season]
    sdf = df[(df['season'] == season) & (df['season_flag'] == 2)]
    selectors_map = out.get('selectors', {})

    champ = _team_block(out['champion'], season, sdf, selectors_map.get(out['champion'], []))
    co_champ = (
        _team_block(out['co_champion'], season, sdf, selectors_map.get(out['co_champion'], []))
        if out.get('co_champion') else None
    )
    ru = (
        _team_block(out['runner_up'], season, sdf, [])
        if out.get('runner_up') else None
    )

    # Skip the row only if we can't even name a champion (shouldn't happen)
    if champ is None:
        continue
    champ.update(_list_fields(out['champion'], season, True))
    if co_champ:
        co_champ.update(_list_fields(out['co_champion'], season, True))
    if ru:
        ru.update(_list_fields(out['runner_up'], season, False))

    champions.append({
        'season':       season,
        'era':          out['era'],
        'final_score':  out['final_score'],
        'champion':     champ,
        'co_champion':  co_champ,
        'runner_up':    ru,
    })

# Running title counts - count BOTH champion and co_champion (split years
# count both teams). RU counts apply to teams that lost a title game.
_champ_count = {}
_ru_count    = {}
for entry in reversed(champions):
    ct = entry['champion']['team']
    _champ_count[ct] = _champ_count.get(ct, 0) + 1
    entry['champion']['title_count'] = _champ_count[ct]
    if entry.get('co_champion'):
        cct = entry['co_champion']['team']
        _champ_count[cct] = _champ_count.get(cct, 0) + 1
        entry['co_champion']['title_count'] = _champ_count[cct]
    if entry.get('runner_up'):
        rt = entry['runner_up']['team']
        _ru_count[rt] = _ru_count.get(rt, 0) + 1
        entry['runner_up']['runner_up_count'] = _ru_count[rt]

with open(OUT_DIR / 'champions.json', 'w') as f:
    json.dump({'CFB': champions}, f, separators=(',', ':'))

print(f'\nDone. {len(teams_index)} teams, {len(standings_data["teams"])} in current standings.')
print(f'Wrote {len(all_seasons)} season files. Standings date: {latest_date}')
_by_era = {}
for c in champions:
    _by_era[c['era']] = _by_era.get(c['era'], 0) + 1
print(f'Champions: {len(champions)} entries - ' + ', '.join(f'{n} {e}' for e, n in sorted(_by_era.items())))
