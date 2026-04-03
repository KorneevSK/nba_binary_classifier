"""NBA team lookup utilities."""

from nba_api.stats.static import teams


TEAM_LOOKUP = {t["full_name"].lower(): t for t in teams.get_teams()}
ABBREV_LOOKUP = {t["abbreviation"].lower(): t for t in teams.get_teams()}
NICKNAME_LOOKUP = {t["nickname"].lower(): t for t in teams.get_teams()}


def resolve_team(name: str) -> dict:
    """Resolve a team name/abbreviation/nickname to a team dict.

    Returns dict with keys: id, full_name, abbreviation, nickname, city, state, year_founded.
    Raises ValueError if not found.
    """
    key = name.strip().lower()

    if key in ABBREV_LOOKUP:
        return ABBREV_LOOKUP[key]
    if key in NICKNAME_LOOKUP:
        return NICKNAME_LOOKUP[key]
    if key in TEAM_LOOKUP:
        return TEAM_LOOKUP[key]

    # Partial match
    for full_name, team in TEAM_LOOKUP.items():
        if key in full_name:
            return team

    available = sorted(t["full_name"] for t in teams.get_teams())
    raise ValueError(
        f"Unknown team: '{name}'. Available teams:\n" + "\n".join(f"  - {t}" for t in available)
    )


def list_teams() -> list[str]:
    """Return sorted list of all NBA team full names."""
    return sorted(t["full_name"] for t in teams.get_teams())
