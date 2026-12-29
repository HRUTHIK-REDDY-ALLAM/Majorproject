"""Trajectory agent: reconstructs where the people in the case were, and
marks every part of that which was not actually seen.

For each tracked person (or badge holder) it lays their sightings end to
end. A stretch in view of a camera is OBSERVED. Everything between two
sightings is INFERRED, with a stated confidence:

* same camera, time has passed: the person was out of view. Where they
  were is not known, only for how long;
* a different camera, and the camera layout is known: the Markov model
  over that layout gives the possible routes through the blind spot with
  a probability for each, and whether the time allowed for the journey;
* a different camera, layout not known: they got from one to the other
  somehow, and that is all that can be said.

When a case has several recordings, people were labelled separately in
each one. A small model call decides which labels are the same person
seen by different cameras (from appearance and whether the times allow
it), so that a person can be followed across cameras at all.

The Critic is shown this reconstruction precisely so that it can object
when something inferred is being treated as if it had been seen.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime
from typing import Any

from detective_ai import llm
from detective_ai.agents.common import as_list, text_of, turn
from detective_ai.agents.state import AgentState

logger = logging.getLogger(__name__)

# Sightings on one camera this close together are one continuous presence.
_CONTINUOUS_GAP = 45.0
_MAX_ENTITIES = 5
_MAX_LINES = 12

_LINK_PROMPT = """People were labelled separately in each recording of a case, \
from appearance only. Decide which labels in DIFFERENT recordings are the same \
person seen by different cameras.

Two labels can be the same person only if the appearance matches AND the times \
allow it: one person cannot be in view of two cameras at the same moment unless \
the cameras overlap. Similar clothing alone is weak when the description is \
generic. Never match two labels from the same recording.

Reply with ONE JSON object:
{"matches": [{"a": "<label, e.g. V1/P1>", "b": "<label in another recording>",
  "certainty": "likely | possible", "why": "<short reason>"}]}
Use an empty list if nobody can be matched."""


def _when(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _span(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _unaccounted(gap: float, travel: float) -> int:
    """Seconds between two sightings that the journey does not explain, or
    0 when the time is about what the journey takes.

    Only a clear excess counts (five times the journey and at least five
    minutes more): cameras' clocks and a person's pace both vary.
    """
    travel = max(0.0, float(travel or 0.0))
    if gap > max(5 * travel, travel + 300):
        return int(round(gap - travel))
    return 0


def _label(sighting: dict, key: str, moment: datetime | None) -> str:
    if sighting.get(key):
        return str(sighting[key])
    return moment.strftime("%H:%M:%S") if moment else "?"


def link_people_across_videos(state: AgentState) -> tuple[dict[str, str], list[dict]]:
    """Which person labels in different recordings are the same person.

    Returns (label -> the label it is merged into, the matches found).
    Only "likely" matches are merged; "possible" ones are reported.
    """
    people = [p for p in state.get("people") or [] if p.get("video") and p.get("label")]
    if len({p["video"] for p in people}) < 2 or not llm.is_configured():
        return {}, []
    listing = "\n".join(
        f"- {p['video']}/{p['label']} (camera {p.get('camera') or '?'}): "
        f"{p.get('appearance') or 'no description'}; seen {p.get('first_seen')} to "
        f"{p.get('last_seen')}"
        for p in people[:40]
    )
    try:
        data = llm.chat_json(
            _LINK_PROMPT, listing, role="summary", max_tokens=900, expect_output=250,
            what="Matching people across cameras",
        )
    except llm.DailyQuotaError:
        return {}, []
    valid = {f"{p['video']}/{p['label']}" for p in people}
    matches = []
    parent: dict[str, str] = {}

    def root(label: str) -> str:
        while parent.get(label, label) != label:
            label = parent[label]
        return label

    for item in as_list((data or {}).get("matches"))[:20]:
        if not isinstance(item, dict):
            continue
        a, b = text_of(item.get("a"), 20).upper(), text_of(item.get("b"), 20).upper()
        if a not in valid or b not in valid or a.split("/")[0] == b.split("/")[0]:
            continue
        certainty = text_of(item.get("certainty"), 10).lower()
        certainty = certainty if certainty in ("likely", "possible") else "possible"
        matches.append({"a": a, "b": b, "certainty": certainty,
                        "why": text_of(item.get("why"), 240)})
        if certainty == "likely":
            first, second = sorted((root(a), root(b)))
            if first != second:
                parent[second] = first
    return {label: root(label) for label in valid if root(label) != label}, matches


def _topology(state: AgentState):
    data = state.get("topology")
    if not data:
        return None
    try:
        from detective_ai.trajectory.camera_topology import CameraTopology

        return data if isinstance(data, CameraTopology) else CameraTopology.from_dict(data)
    except Exception as e:
        logger.warning(f"Camera layout could not be read: {e}")
        return None


def reconstruct(entity: str, sightings: list[dict], topology=None,
                case_id: str = "") -> list[dict]:
    """One person's movement as a list of observed and inferred segments."""
    items = []
    for sighting in sightings:
        start = _when(sighting.get("start") or sighting.get("timestamp"))
        if start is None:
            continue
        end = _when(sighting.get("end")) or start
        items.append((start, max(start, end), sighting))
    items.sort(key=lambda item: item[0])

    gap_filler = None
    if topology is not None:
        from detective_ai.trajectory.gap_filler import GapFiller

        gap_filler = GapFiller(topology)

    segments: list[dict] = []
    for position, (start, end, sighting) in enumerate(items):
        camera = str(sighting.get("camera_id") or "?")
        if end > start or position == 0 or str(items[position - 1][2].get("camera_id")) != camera:
            segments.append({
                "entity": entity,
                "from_camera": camera, "to_camera": camera,
                "from_time": _label(sighting, "label_start", start),
                "to_time": _label(sighting, "label_end", end),
                "from_iso": start.isoformat(), "to_iso": end.isoformat(),
                "movement_type": "observed",
                "confidence": round(float(sighting.get("confidence") or 0.85), 2),
                "possible_routes": [], "route_probabilities": [],
                "evidence": [sighting["ref"]] if sighting.get("ref") else [],
                "note": (sighting.get("note") or f"In view of {camera}."),
            })
        if position + 1 >= len(items):
            continue
        next_start, _next_end, following = items[position + 1]
        next_camera = str(following.get("camera_id") or "?")
        gap = (next_start - end).total_seconds()
        base = {
            "entity": entity, "from_camera": camera, "to_camera": next_camera,
            "from_time": _label(sighting, "label_end", end),
            "to_time": _label(following, "label_start", next_start),
            "from_iso": end.isoformat(), "to_iso": next_start.isoformat(),
            "possible_routes": [], "route_probabilities": [],
            "evidence": [r for r in (sighting.get("ref"), following.get("ref")) if r],
        }
        if camera == next_camera:
            if gap <= _CONTINUOUS_GAP:
                continue
            uncertain = bool(sighting.get("uncertain") or following.get("uncertain"))
            segments.append({
                **base, "movement_type": "inferred",
                "confidence": 0.35 if uncertain else 0.5,
                "note": (
                    f"Not in view of {camera} for {_span(gap)}. Where they were is not "
                    f"known" + (", and it is not certain that it is the same person "
                                "before and after." if uncertain else ".")
                ),
            })
        elif topology is not None and gap_filler is not None \
                and camera in topology.cameras and next_camera in topology.cameras:
            if not topology.has_blind_spot(camera, next_camera):
                walk = topology.get_travel_time(camera, next_camera) or 0.0
                spare = _unaccounted(gap, walk)
                if spare:
                    # Their views adjoin, but far more time passed than the
                    # walk takes: they were somewhere unseen in between.
                    segments.append({
                        **base, "movement_type": "inferred", "confidence": 0.5,
                        "unaccounted_seconds": spare,
                        "note": (
                            f"Seen by {camera}, then by {next_camera} {_span(gap)} later. "
                            f"Their views adjoin and the walk takes about {_span(walk)}: "
                            f"{_span(spare)} is unaccounted for, and where they were in "
                            f"that time was not seen."
                        ),
                    })
                else:
                    segments.append({
                        **base, "movement_type": "observed", "confidence": 0.9,
                        "note": f"Passed from {camera} to {next_camera}: their views adjoin.",
                    })
                continue
            inferred = gap_filler.infer_trajectory(
                camera, next_camera, end, next_start, entity, case_id=case_id,
            )
            times = [topology.get_path_travel_time(route) for route in inferred.possible_routes]
            fastest = min(times, default=None)
            spare = _unaccounted(gap, max(times, default=0.0)) if times else 0
            if fastest is not None and fastest > max(gap, 0) * 1.25 + 5:
                note = (
                    f"Through a blind spot between {camera} and {next_camera}. The "
                    f"quickest route takes about {_span(fastest)} but only {_span(gap)} "
                    f"passed: this journey is doubtful as stated."
                )
            else:
                note = (
                    f"Through a blind spot between {camera} and {next_camera}: "
                    f"{len(inferred.possible_routes)} possible route(s). This movement "
                    f"was not seen."
                )
                if spare:
                    note += (
                        f" The route takes about {_span(max(times))} but {_span(gap)} "
                        f"passed: {_span(spare)} is unaccounted for."
                    )
            segment = {
                **base, "movement_type": "inferred",
                "confidence": round(float(inferred.confidence), 2),
                "possible_routes": inferred.possible_routes,
                "route_probabilities": inferred.route_probabilities,
                "note": note,
            }
            if spare:
                segment["unaccounted_seconds"] = spare
            segments.append(segment)
        else:
            segments.append({
                **base, "movement_type": "inferred", "confidence": 0.4,
                "note": (
                    f"Went from {camera} to {next_camera} in {_span(gap)}. The camera "
                    f"layout is not known, so the route was not seen and cannot be "
                    f"reconstructed."
                ),
            })
    return segments


def _matches_subject(entity: str, subject: str) -> bool:
    entity, subject = entity.lower(), subject.lower().strip()
    if not subject:
        return False
    return subject in entity or entity in subject or entity.split("/")[-1] == subject


def trajectory_node(state: AgentState) -> dict[str, Any]:
    """Reconstruct movement for the people the case turns on."""
    sightings = [dict(s) for s in state.get("sightings") or []]
    leading = state.get("leading_hypothesis") or {}
    subject = str(leading.get("subject") or "")

    merged, matches = link_people_across_videos(state)
    for sighting in sightings:
        entity = str(sighting.get("entity") or "")
        if entity.upper() in merged:
            sighting["entity"] = merged[entity.upper()]
            sighting["uncertain"] = True  # a cross-camera match is never certain

    by_entity: dict[str, list[dict]] = defaultdict(list)
    for sighting in sightings:
        if sighting.get("entity"):
            by_entity[str(sighting["entity"])].append(sighting)

    chosen = [e for e in by_entity if _matches_subject(e, subject)]
    if not chosen:
        chosen = sorted(by_entity, key=lambda e: -len(by_entity[e]))[:_MAX_ENTITIES]

    topology = _topology(state)
    segments: list[dict] = []
    for entity in chosen[:_MAX_ENTITIES]:
        segments.extend(
            reconstruct(entity, by_entity[entity], topology, state.get("case_id", ""))
        )
    inferred = [s for s in segments if s["movement_type"] == "inferred"]

    lines: list[str] = []
    if not sightings:
        lines.append(
            "No movement could be reconstructed: the evidence does not follow any "
            "individual person from one sighting to the next."
        )
    for entity in chosen[:_MAX_ENTITIES]:
        own = [s for s in segments if s["entity"] == entity]
        lines.append(f"Movement of {entity}:")
        for segment in own[:_MAX_LINES]:
            where = (
                segment["from_camera"] if segment["from_camera"] == segment["to_camera"]
                else f"{segment['from_camera']} -> {segment['to_camera']}"
            )
            kind = (
                "OBSERVED" if segment["movement_type"] == "observed"
                else f"INFERRED, confidence {segment['confidence']:.0%}"
            )
            cites = f" [{', '.join(segment['evidence'])}]" if segment["evidence"] else ""
            lines.append(
                f"- {segment['from_time']} to {segment['to_time']}, {where} ({kind}): "
                f"{segment['note']}{cites}"
            )
            if segment["possible_routes"]:
                for route, probability in zip(
                    segment["possible_routes"][:3], segment["route_probabilities"][:3]
                ):
                    lines.append(f"    route {' -> '.join(route)} (probability {probability:.0%})")
        if len(own) > _MAX_LINES:
            lines.append(f"- ...and {len(own) - _MAX_LINES} more segment(s).")
    for match in matches:
        lines.append(
            f"Across cameras: {match['a']} and {match['b']} are {match['certainty']} "
            f"the same person ({match['why']})."
        )
    summary = "\n".join(lines)[:3200]

    note = (
        f"{len(segments)} segment(s) for {len(chosen[:_MAX_ENTITIES])} tracked subject(s): "
        f"{len(segments) - len(inferred)} observed, {len(inferred)} inferred."
    )
    logger.info(f"Trajectory: {note}")
    return {
        "trajectory_segments": segments,
        "trajectory_summary": summary,
        "gaps_filled": len(inferred),
        "current_phase": "orchestrator",
        "messages": [turn("Trajectory", note, {"cross_camera_matches": matches})],
    }
