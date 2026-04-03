"""Generate realistic synthetic NBA data for training when the API is unavailable."""

import numpy as np
import pandas as pd
from nba_api.stats.static import teams

_ABBREV_MAP = {t["id"]: t["abbreviation"] for t in teams.get_teams()}


def _team_archetypes() -> dict[int, dict]:
    """Create stat profiles for each team to produce realistic correlations."""
    rng = np.random.RandomState(42)
    return {
        t["id"]: {
            "name": t["full_name"], "strength": rng.normal(0, 1),
            "off_bias": rng.normal(0, 0.5), "def_bias": rng.normal(0, 0.5),
            "pace_bias": rng.normal(0, 0.5), "three_bias": rng.normal(0, 0.3),
        } for t in teams.get_teams()
    }


def _clip(val, lo, hi):
    return np.clip(val, lo, hi)


def generate_team_stats(season: str = "2024-25", seed: int = 42) -> pd.DataFrame:
    """Generate team per-game stats mimicking LeagueDashTeamStats output."""
    rng, archetypes, rows = np.random.RandomState(seed), _team_archetypes(), []
    for tid, a in archetypes.items():
        s, o = a["strength"], a["off_bias"]
        w_pct = _clip(0.5 + s * 0.12, 0.15, 0.85)
        W = int(round(w_pct * 82))
        rows.append({
            "TEAM_ID": tid, "TEAM_NAME": a["name"], "GP": 82, "W": W, "L": 82 - W,
            "W_PCT": round(w_pct, 3),
            "FG_PCT": round(_clip(0.46 + (s+o)*0.01 + rng.normal(0,0.008), 0.42, 0.52), 3),
            "FG3_PCT": round(_clip(0.36 + a["three_bias"]*0.02 + rng.normal(0,0.01), 0.32, 0.41), 3),
            "FT_PCT": round(_clip(0.78 + rng.normal(0,0.02), 0.72, 0.84), 3),
            "OREB": round(_clip(10 + rng.normal(0,1), 7, 14), 1),
            "DREB": round(_clip(34 + s*1.5 + rng.normal(0,1.5), 33, 40), 1),
            "REB": round(_clip(44 + s*1.5 + rng.normal(0,1.5), 40, 50), 1),
            "AST": round(_clip(25 + (s+o)*1.2 + rng.normal(0,1.5), 20, 30), 1),
            "TOV": round(_clip(14 - s*0.5 + rng.normal(0,1), 11, 18), 1),
            "STL": round(_clip(7.5 + s*0.3 + rng.normal(0,0.5), 6, 10), 1),
            "BLK": round(_clip(5 + rng.normal(0,0.8), 3, 8), 1),
            "PTS": round(_clip(110 + (s+o)*4 + rng.normal(0,2), 98, 125), 1),
            "PLUS_MINUS": round((s + o/2)*3 + rng.normal(0,1), 1), "SEASON": season,
        })
    return pd.DataFrame(rows)


def generate_team_advanced_stats(season: str = "2024-25", seed: int = 42) -> pd.DataFrame:
    """Generate advanced team stats mimicking LeagueDashTeamStats Advanced output."""
    rng, archetypes, rows = np.random.RandomState(seed), _team_archetypes(), []
    for tid, a in archetypes.items():
        s, o, d, p = a["strength"], a["off_bias"], a["def_bias"], a["pace_bias"]
        off_rtg = _clip(112 + (s+o)*3 + rng.normal(0,1.5), 105, 122)
        def_rtg = _clip(112 - (s+d)*3 + rng.normal(0,1.5), 105, 120)
        rows.append({
            "TEAM_ID": tid, "TEAM_NAME": a["name"], "GP": 82,
            "OFF_RATING": round(off_rtg, 1), "DEF_RATING": round(def_rtg, 1),
            "NET_RATING": round(off_rtg - def_rtg, 1),
            "PACE": round(_clip(99 + p*3 + rng.normal(0,1.5), 94, 106), 1),
            "PIE": round(_clip(0.50 + s*0.03 + rng.normal(0,0.01), 0.42, 0.58), 3),
            "EFG_PCT": round(_clip(0.53 + (s+o)*0.015 + rng.normal(0,0.008), 0.48, 0.59), 3),
            "TS_PCT": round(_clip(0.57 + (s+o)*0.012 + rng.normal(0,0.008), 0.53, 0.62), 3),
            "AST_PCT": round(_clip(0.60 + o*0.02 + rng.normal(0,0.02), 0.54, 0.68), 3),
            "AST_TO": round(_clip(1.8 + s*0.15 + rng.normal(0,0.15), 1.3, 2.3), 2),
            "OREB_PCT": round(_clip(0.26 + rng.normal(0,0.02), 0.20, 0.32), 3),
            "DREB_PCT": round(_clip(0.74 + d*0.01 + rng.normal(0,0.015), 0.68, 0.80), 3),
            "REB_PCT": round(_clip(0.50 + s*0.01 + rng.normal(0,0.01), 0.46, 0.54), 3),
            "TM_TOV_PCT": round(_clip(0.13 - s*0.005 + rng.normal(0,0.008), 0.10, 0.17), 3),
            "SEASON": season,
        })
    return pd.DataFrame(rows)


def generate_game_logs(season: str = "2024-25", seed: int = 42) -> pd.DataFrame:
    """Generate game logs mimicking LeagueGameLog output (~1230 games)."""
    rng, archetypes = np.random.RandomState(seed), _team_archetypes()
    all_team_ids = list(archetypes.keys())
    games, gid = [], 22000001

    for date in pd.date_range("2024-10-22", periods=180, freq="D"):
        n = min(rng.poisson(7), 15)
        avail = list(all_team_ids)
        rng.shuffle(avail)
        for i in range(0, min(n*2, len(avail)) - 1, 2):
            h_id, a_id = avail[i], avail[i+1]
            h_a, a_a = archetypes[h_id], archetypes[a_id]
            hw_prob = _clip(0.6 + (h_a["strength"] - a_a["strength"])*0.15, 0.15, 0.85)
            hw = rng.random() < hw_prob
            pts_h = int(_clip(110 + (h_a["strength"]+h_a["off_bias"])*3 + rng.normal(0,10), 85, 145))
            pts_a = int(_clip(110 + (a_a["strength"]+a_a["off_bias"])*3 + rng.normal(0,10), 85, 145))
            if hw and pts_h <= pts_a:
                pts_h = pts_a + rng.randint(1, 8)
            elif not hw and pts_a <= pts_h:
                pts_a = pts_h + rng.randint(1, 8)

            game_id, gid = f"00{gid}", gid + 1
            for is_h, tid in [(True, h_id), (False, a_id)]:
                ar = archetypes[tid]
                pts = pts_h if is_h else pts_a
                opp = a_id if is_h else h_id
                games.append({
                    "TEAM_ID": tid, "TEAM_ABBREVIATION": _ABBREV_MAP[tid],
                    "TEAM_NAME": ar["name"], "GAME_ID": game_id,
                    "GAME_DATE": date.strftime("%b %d, %Y").upper(),
                    "MATCHUP": f"{ar['name']} vs. {archetypes[opp]['name']}" if is_h
                               else f"{ar['name']} @ {archetypes[opp]['name']}",
                    "WL": "W" if (is_h == hw) else "L", "PTS": pts,
                    "FG_PCT": round(_clip(0.46+ar["strength"]*0.01+rng.normal(0,0.04), 0.33, 0.60), 3),
                    "FG3_PCT": round(_clip(0.36+ar["three_bias"]*0.02+rng.normal(0,0.06), 0.20, 0.55), 3),
                    "FT_PCT": round(_clip(0.78+rng.normal(0,0.06), 0.55, 0.95), 3),
                    "REB": int(_clip(44+ar["strength"]*1.5+rng.normal(0,5), 30, 60)),
                    "AST": int(_clip(25+ar["strength"]*1+rng.normal(0,4), 14, 38)),
                    "STL": int(_clip(7.5+rng.normal(0,2), 2, 15)),
                    "BLK": int(_clip(5+rng.normal(0,2), 0, 12)),
                    "TOV": int(_clip(14+rng.normal(0,3), 5, 25)),
                    "PLUS_MINUS": (pts_h-pts_a) if is_h else (pts_a-pts_h),
                    "SEASON": season,
                })
    return pd.DataFrame(games)


def generate_all_data(seasons: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Generate complete synthetic dataset. Same structure as collect_multi_season_data()."""
    if seasons is None:
        seasons = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
    ts, ta, gl = [], [], []
    for i, season in enumerate(seasons):
        seed = 42 + i
        ts.append(generate_team_stats(season, seed))
        ta.append(generate_team_advanced_stats(season, seed))
        gl.append(generate_game_logs(season, seed))
    return {
        "team_stats": pd.concat(ts, ignore_index=True),
        "team_advanced": pd.concat(ta, ignore_index=True),
        "game_logs": pd.concat(gl, ignore_index=True),
    }
