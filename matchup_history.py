"""Matchup Quality for the seasons before Weekly Matchups (1983-2013, before the CFP sim): every FBS vs FBS
game with the ratings going into it and the win probability, so add_juice can score its Quality within the CFP
era's distribution (no 2014+ value moves). For Rivalries' Legacy (matchup quality); the Weekly Matchups tab
stays 2014 on. Kept out of weekly_matchups.py so its season cache (keyed on that file) isn't rebuilt."""
import numpy as np
from scipy.special import ndtr

import playoff_sim
from weekly_matchups import FIRST_SEASON, WEEK_CCG, _snapshots, load_ratings


def history(g, rf=None, log=print):
    """{season: weeks} for the seasons before FIRST_SEASON (no CFP sim): every FBS vs FBS game with the
    ratings going into it and the win probability, so its Quality can be scored (add_juice; Rivalries).
    No stakes. The win probability carries the season sim's rating uncertainty for that point of the
    season, as the sim's own win probabilities do: p = Phi(A * edge / sqrt(1 + 2 * (A * drift_sd)^2)),
    edge = home rating - away rating + the era's home edge (0 at neutral sites)."""
    rf = load_ratings() if rf is None else rf
    out = {}
    for season in sorted(int(s) for s in rf['season'].unique() if s < FIRST_SEASON):
        gs = g[(g['season'] == season) & (g['homeClassification'] == 'fbs') & (g['awayClassification'] == 'fbs')
               & g['homePoints'].notna() & g['awayPoints'].notna()]
        if not len(gs):
            continue
        snaps, _ = _snapshots(season, rf)
        keys = sorted(snaps)
        A, hp = playoff_sim.era_params(season)
        reg = sorted(int(w) for w in gs['week'].unique() if w < WEEK_CCG)
        first, last = (reg[0], reg[-1]) if reg else (1, 15)
        weeks = []
        for wk, x in gs.groupby('week'):
            wk = int(wk)
            k = max([k for k in keys if k < wk] or [-1])
            sn = snaps[k]
            frac_left = max(0.0, (last - wk + 1) / max(last - first + 1, 1)) if wk < WEEK_CCG else 0.0
            sd = playoff_sim.drift_sd(frac_left)
            rows = []
            for r in x.itertuples(index=False):
                if r.homeTeam not in sn or r.awayTeam not in sn:
                    continue
                rh, ra = sn[r.homeTeam][0], sn[r.awayTeam][0]
                edge = rh - ra + (0.0 if bool(r.neutralSite) else hp)
                p = float(ndtr(A * edge / np.sqrt(1 + 2 * (A * sd) ** 2)))
                rows.append({'id': int(r.id), 'home': r.homeTeam, 'away': r.awayTeam, 'home_rating': round(float(rh), 2),
                             'away_rating': round(float(ra), 2), 'p_home': round(p, 3), 'stakes': None})
            if rows:
                weeks.append({'week': wk, 'games': rows})
        out[season] = weeks
    log(f'  weekly matchups history: {len(out)} seasons before {FIRST_SEASON}, {sum(len(w["games"]) for ws in out.values() for w in ws)} games (Quality only)')
    return out
