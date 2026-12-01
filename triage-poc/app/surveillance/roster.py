"""Who the surveillance agent can contact, per village.

DEMONSTRATION ROSTER: synthetic names and +91-00000 placeholder numbers for the
same five demo villages as app.routing.demo_facilities. No real person or number.
A deployment gives its ASHA / ANM / district-officer directory as a JSON file
(`load_contacts_file`, SURVEILLANCE_ROSTER_FILE in the app); the agent only
needs a `contacts_for(area, roles)` function.
"""
from __future__ import annotations

import json
import re

ROLE_ASHA = "asha"
ROLE_ANM = "anm"
ROLE_DISTRICT_OFFICER = "district_officer"

ROSTER: dict[str, list[dict]] = {
    "Denkanikottai": [
        {"name": "ASHA Denkanikottai-1 (demo)", "role": ROLE_ASHA, "phone": "+910000000101"},
        {"name": "ANM Denkanikottai (demo)", "role": ROLE_ANM, "phone": "+910000000102"},
    ],
    "Anchetty": [
        {"name": "ASHA Anchetty-1 (demo)", "role": ROLE_ASHA, "phone": "+910000000201"},
        {"name": "ASHA Anchetty-2 (demo)", "role": ROLE_ASHA, "phone": "+910000000202"},
        {"name": "ANM Anchetty (demo)", "role": ROLE_ANM, "phone": "+910000000203"},
    ],
    "Thally": [
        {"name": "ASHA Thally-1 (demo)", "role": ROLE_ASHA, "phone": "+910000000301"},
    ],
    "Kelamangalam": [
        {"name": "ASHA Kelamangalam-1 (demo)", "role": ROLE_ASHA, "phone": "+910000000401"},
    ],
    "Bannerghatta": [
        {"name": "ASHA Bannerghatta-1 (demo)", "role": ROLE_ASHA, "phone": "+910000000501"},
    ],
}

DISTRICT_OFFICER = {"name": "District Surveillance Officer (demo)", "role": ROLE_DISTRICT_OFFICER,
                    "phone": "+910000000901"}


def contacts_for(area: str, roles: tuple[str, ...]) -> list[dict]:
    out = [c for c in ROSTER.get(area, []) if c["role"] in roles]
    if ROLE_DISTRICT_OFFICER in roles:
        out.append(DISTRICT_OFFICER)
    return out


_E164 = re.compile(r"^\+[1-9]\d{7,14}$")


def load_contacts_file(path: str):
    """A real contact list, same shape as the demo one:
    {"villages": {"<village>": [{"name", "role", "phone"}, ...]},
     "district_officer": {"name", "role": "district_officer", "phone"}}
    Phones in E.164 ("+91..."). Returns a contacts_for(area, roles) function.
    Raises ValueError for a missing, unreadable or malformed file, so the
    caller can fall back to the offline messenger instead of texting a bad list."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        villages = data["villages"]
        officer = data.get("district_officer")
        everyone = [c for cs in villages.values() for c in cs] + ([officer] if officer else [])
        for c in everyone:
            if not (c["name"] and c["role"] in (ROLE_ASHA, ROLE_ANM, ROLE_DISTRICT_OFFICER)
                    and _E164.match(c["phone"])):
                raise ValueError(f"bad contact entry: {c.get('name')!r}")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"contact list {path!r} could not be read: {type(exc).__name__}") from exc

    def contacts(area: str, roles: tuple[str, ...]) -> list[dict]:
        out = [c for c in villages.get(area, []) if c["role"] in roles]
        if ROLE_DISTRICT_OFFICER in roles and officer:
            out.append(officer)
        return out

    return contacts
