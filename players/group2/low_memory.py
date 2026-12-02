"""Group 2 low-memory strategy: runs below REQUIRED_BYTES, using 1 byte.

Ride one current until you hit the zone you need (on a torus a straight line
wraps around, so you never have to come back the way you came). Hold there on
DEEP; if you drift out, ride a "rebound" depth back in. The byte remembers
what worked, and offspring inherit it.

Byte: bits 0-1 travel depth, 2-3 rebound depth, 4 arrived, 5 which zone.
"""

from core.action import Action
from core.depth import Depth
from core.snapshot import JellyfishSnapshot

SPRING_DEPART, FALL_DEPART, TRY_DAYS = 45, 225, 20


def one_byte(rng, s: JellyfishSnapshot) -> Action:
    b = s.memory[0]
    if s.birth_year == 1 and s.birth_day_of_year == 1 and s.age_days == 0:
        b = rng.randrange(3) << 2  # founder: travel on surface, random rebound
    travel, rebound, arrived, zone = b & 3, b >> 2 & 3, b >> 4 & 1, b >> 5 & 1
    today, doy = int(s.depth), s.day_of_year

    # Breed only with babies to have; otherwise stay with the food.
    breed = int(s.reproduction_capacity > 0 and not SPRING_DEPART <= doy < FALL_DEPART)
    if zone != breed:
        arrived = 0

    inside = s.in_breeding_zone if breed else s.in_feeding_zone
    if inside:
        if not arrived:
            travel = today  # remember the depth that got us here
        arrived, zone, depth = 1, breed, Depth.DEEP
    elif arrived:  # drifted out: rebound, and switch if yesterday's failed
        if today == rebound:
            rebound = (rebound + 1) % 3
        depth = rebound
    else:  # still looking: try the next depth every TRY_DAYS
        start = FALL_DEPART if breed else SPRING_DEPART
        depth = (travel + (doy - start) % 360 // TRY_DAYS) % 4
    if s.in_predator_zone:
        depth = Depth.SURFACE  # get out fast

    s.memory[0] = travel | rebound << 2 | arrived << 4 | zone << 5
    return Action(Depth(depth))
