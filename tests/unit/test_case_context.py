"""Tests for the evidence of a case as the reasoning stages see it:
references, the times a question points at, the context built for a
question, and the digest built for an investigation.

Rows are plain objects with the attributes of the database rows, so no
database is needed except for the one test of which rows belong to a case.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from detective_ai.storage import case_context as cc
from detective_ai.storage.case_context import CaseEvidence
from detective_ai.storage.database import DatabaseManager

START = datetime(2026, 11, 10, 14, 0, 0)
DURATION = 2100.0  # a 35-minute recording


@pytest.fixture(autouse=True)
def no_embedding_model(monkeypatch):
    """Keep the tests offline: questions are matched by words and times."""
    monkeypatch.setattr(cc, "_question_embedding", lambda question: None)


# ── Rows ──────────────────────────────────────────────────────────────────────


def _label(seconds: float, kind: str, start: datetime = START) -> str:
    if kind == "clock":
        return (start + timedelta(seconds=seconds)).strftime("%H:%M:%S")
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _clip(i, start_s, end_s, text, *, video="v1", camera="GATE", kind="clock",
          vision=True, start=START, **meta):
    span = f"{_label(start_s, kind, start)}-{_label(end_s, kind, start)}"
    return SimpleNamespace(
        id=f"{video}-clip{i}", type="video_frame", source=camera,
        timestamp=start + timedelta(seconds=start_s),
        description=f"[{span}] Camera {camera}: {text}",
        embedding=None, confidence_score=0.85 if vision else 0.5,
        metadata_={
            "is_video_clip": True, "video_id": video, "clip_index": i,
            "start_s": float(start_s), "end_s": float(end_s),
            "end_time": (start + timedelta(seconds=end_s)).isoformat(),
            "t_start": _label(start_s, kind, start), "t_end": _label(end_s, kind, start),
            "time_kind": kind, "vision_reviewed": vision, **meta,
        },
    )


def _summary(*, video="v1", camera="GATE", kind="clock", duration=DURATION, start=START,
             **meta):
    base = {
        "is_video_summary": True, "video_id": video, "duration_s": duration,
        "time_kind": kind, "summary": "One person comes to the gate twice.",
        "setting": "A gated yard seen from above.", "clips_total": 3, "clips_vision": 2,
        "activity_seconds": 142.0, "clock_source": "on-screen clock",
        "source_name": "gate.mp4", "distinct_people_observed": 1,
        "people": [{"id": "P1", "look": "white top, dark trousers",
                    "first_seen": _label(360, kind, start),
                    "last_seen": _label(1140, kind, start),
                    "clips": [0, 1], "uncertain_matches": 0}],
    }
    if kind == "clock":
        base["start_time"] = start.isoformat()
    base.update(meta)
    return SimpleNamespace(
        id=f"{video}-summary", type="video_frame", source=camera, timestamp=start,
        description=f"Camera {camera}: the full account of the recording.",
        embedding=None, confidence_score=0.9, metadata_=base,
    )


def _recording(kind="clock", **summary_meta):
    """A 35-minute recording with activity at 6, 18 and 30 minutes."""
    return [
        _summary(kind=kind, **summary_meta),
        _clip(0, 360, 420, "P1 (white top) walks to the gate and reaches up at the wall.",
              kind=kind, people=["P1"], priority=3.0, tiles=[361.0, 380.0, 400.0]),
        _clip(1, 1080, 1140, "P1 comes back carrying a blue bucket and sets it down.",
              kind=kind, people=["P1"], priority=2.0),
        _clip(2, 1800, 1822, "Movement for about 12s; up to 1 person detected.",
              kind=kind, vision=False, max_people=1, active_seconds=12.0),
    ]


def _log(i=1, minutes=5, seconds=40, name="A. Kumar", person="P001", action="entry",
         location="Main Entrance"):
    return SimpleNamespace(
        id=f"log{i}", person_id=person, person_name=name, location=location,
        timestamp=START + timedelta(minutes=minutes, seconds=seconds), action=action,
        metadata_={},
    )


def _statement(i=1, text="I think the delivery driver forced the gate.", reliability=0.4):
    return SimpleNamespace(
        id=f"st{i}", source="Guard", text=text, timestamp=START + timedelta(hours=2),
        event_time=START + timedelta(minutes=10), reliability_score=reliability,
        metadata_={},
    )


def _case(kind="clock"):
    return CaseEvidence(_recording(kind), [_log()], [_statement()])


# ── The times a question points at ────────────────────────────────────────────


class TestPositionsInTheVideo:
    @pytest.mark.parametrize("question,expected", [
        ("What happened in the first 10 minutes?", (0, 600)),
        ("what about the first minute", (0, 60)),
        ("the opening 30 seconds", (0, 30)),
        ("what happened in the first few minutes?", (0, 180)),
        ("what happens in the last 5 minutes?", (1800, 2100)),
        ("Anything between 10 and 15 minutes?", (600, 900)),
        ("from 30 seconds to 2 minutes", (30, 120)),
        ("what happens five minutes in?", (270, 360)),
        ("what happened about six minutes into the video?", (330, 420)),
        ("around the 20 minute mark", (1170, 1260)),
        ("at the 20-minute mark", (1170, 1260)),
        ("what is going on at minute 12", (690, 780)),
        ("what happened after 20 minutes?", (1200, 1410)),
        ("did anyone come within 2 minutes?", (0, 120)),
        ("what happens half an hour in?", (1770, 1860)),
        ("what happens halfway through?", (840, 1260)),
    ])
    def test_phrases(self, question, expected):
        assert cc.question_offset_ranges(question, DURATION) == [
            pytest.approx(expected)
        ]

    def test_a_question_without_a_time_points_nowhere(self):
        assert cc.question_offset_ranges("who picked up the yellow box?", DURATION) == []
        assert cc.question_offset_ranges("what did P2 do at the gate?", DURATION) == []

    def test_a_stretch_is_cut_to_the_length_of_the_recording(self):
        assert cc.question_offset_ranges("the first 10 minutes", 300) == [(0, 300)]
        assert cc.question_offset_ranges("the last 5 minutes", 120) == [(0, 120)]

    def test_the_end_cannot_be_found_without_knowing_the_length(self):
        assert cc.question_offset_ranges("the last 5 minutes", 0) == []

    def test_a_time_past_the_end_is_kept_as_asked(self):
        # Not clamped: the answer has to be able to say it is not covered.
        assert cc.question_offset_ranges("what happens at minute 50?", DURATION) == [
            (2970, 3060)
        ]

    def test_a_bare_time_is_a_clock_time_when_the_clock_is_known(self):
        assert cc.question_offset_ranges("what happens at 1:30?", DURATION, "clock") == []

    def test_a_bare_time_is_a_position_when_it_is_not(self):
        assert cc.question_offset_ranges("what happens at 1:30?", DURATION, "video") == [
            (70, 130)
        ]
        assert cc.question_offset_ranges("at 0:45:10", 3 * 3600, "video") == [(2690, 2750)]

    def test_in_a_long_recording_a_bare_time_may_mean_hours(self):
        windows = cc.question_offset_ranges("what happens at 1:30?", 2 * 3600, "video")
        assert sorted(windows) == [(70, 130), (5380, 5440)]  # 1m30s in, or 1h30m in


# ── Matching a question to the clips by its words ─────────────────────────────


class TestWords:
    @pytest.mark.parametrize("forms", [
        ("carry", "carries", "carried", "carrying"),
        ("walk", "walks", "walked", "walking"),
        ("sit", "sits", "sitting"),
        ("stop", "stops", "stopped", "stopping"),
        ("leave", "leaves", "leaving"),
        ("close", "closes", "closed", "closing"),
        ("enter", "enters", "entered", "entering"),
        ("box", "boxes"),
        ("gate", "gates"),
        ("pass", "passes", "passed", "passing"),
    ])
    def test_the_forms_of_a_word_count_as_one(self, forms):
        assert len({cc._stem(form) for form in forms}) == 1, forms

    def test_different_words_stay_different(self):
        assert len({cc._stem(w) for w in ("gate", "gap", "bus", "box", "bag", "glass")}) == 6

    def test_numbers_always_count(self):
        # "crate 57", "bay 3": the number is what tells the clips apart.
        assert cc._words("Who carried crate 57 to bay 3?") == {"carry", "crat", "57", "bay", "3"}

    def test_the_commonest_words_do_not(self):
        assert cc._words("What did the person do at the gate?") == {"person", "gat"}

    def test_a_number_in_the_question_finds_its_clip(self):
        clips = [
            _clip(i, i * 60, i * 60 + 30, f"P1 carries crate {i} from the van to shelf {i % 7}.")
            for i in range(60)
        ]
        hits = cc.rank_clips("who carried crate 57?", clips, top_k=1)
        assert hits[0].id == "v1-clip57"


# ── References ────────────────────────────────────────────────────────────────


class TestReferences:
    def test_every_item_gets_a_short_reference(self):
        other = SimpleNamespace(
            id="doc1", type="document", source="email", timestamp=START,
            description="A delivery was booked for 14:15.", confidence_score=0.6,
            embedding=None, metadata_={},
        )
        evidence = CaseEvidence(_recording() + [other], [_log()], [_statement()])
        assert list(evidence.items) == ["V1", "V1-C1", "V1-C2", "V1-C3", "L1", "W1", "E1"]
        assert evidence.items["V1-C2"].evidence_id == "v1-clip1"
        assert evidence.items["E1"].kind == "other"
        assert not evidence.is_empty

    def test_an_item_says_what_it_is_and_how_far_to_trust_it(self):
        index = _case().index()
        clip = index["V1-C1"]
        assert clip["kind"] == "video_clip" and clip["time"] == "14:06:00-14:07:00"
        assert clip["text"].startswith("P1 (white top) walks to the gate")  # no prefix
        assert (clip["start_s"], clip["end_s"], clip["video_id"]) == (360.0, 420.0, "v1")
        assert clip["observed"] is True and clip["reliability"] == 0.85
        # A clip only the detector saw counts for less, and says so.
        assert index["V1-C3"]["observed"] is False and index["V1-C3"]["reliability"] == 0.5
        assert index["L1"]["reliability"] == 0.95
        assert index["L1"]["text"] == "A. Kumar (P001): entry at Main Entrance"
        assert index["W1"]["reliability"] == 0.4 and index["W1"]["source"] == "Guard"
        assert index["V1"]["kind"] == "video"

    def test_the_recording_itself_can_be_cited_for_what_did_not_happen(self):
        # The clips say what happened when something moved; only the
        # recording as a whole can say that nothing moved the rest of the time.
        assert _case().index()["V1"]["text"] == (
            "Recording of 35m00s; movement was detected in 2m22s of it (6.8%), cut into "
            "3 clip(s); nothing moved the rest of the time. One person comes to the gate twice."
        )
        quiet = CaseEvidence([_summary(activity_seconds=0.0, clips_total=0)])
        assert quiet.index()["V1"]["text"].startswith(
            "Recording of 35m00s; no movement was detected anywhere in it. ")
        # A recording stored by the earlier pipeline says how long it was.
        assert _old_case().index()["V1"]["text"].startswith(
            "Recording of 6s. Camera cam_c57d86f8 footage analysis")

    def test_references_are_found_however_a_model_writes_them(self):
        evidence = _case()
        assert evidence.resolve("[v1-c2]").ref == "V1-C2"
        assert evidence.resolve(" l1 ").ref == "L1"
        assert evidence.resolve("C3").ref == "V1-C3"  # one video: C3 can only be V1-C3
        assert evidence.resolve("V1-C9") is None
        assert evidence.resolve("") is None
        assert evidence.refs_in("V1-C1, L1; W1 nonsense V1-C1") == ["V1-C1", "L1", "W1"]
        assert evidence.refs_in(["W1", "V7-C1", None, "w1"]) == ["W1"]
        assert evidence.refs_in(None) == []

    def test_videos_are_numbered_in_the_order_they_were_recorded(self):
        late = START + timedelta(hours=1)
        rows = [
            _summary(video="late", camera="STORE", start=late),
            _clip(0, 10, 40, "Someone opens the store.", video="late", camera="STORE",
                  start=late),
            *_recording(),
        ]
        evidence = CaseEvidence(rows)
        assert [(m.ref, m.video_id, m.camera_id) for m in evidence.videos] == [
            ("V1", "v1", "GATE"), ("V2", "late", "STORE"),
        ]
        assert evidence.items["V2-C1"].source == "STORE"
        assert evidence.resolve("C1") is None  # two videos: C1 is ambiguous
        assert evidence.video("V2").video_id == "late"
        assert evidence.video("late").ref == "V2"

    def test_a_clip_reference_leads_back_to_its_row(self):
        evidence = _case()
        mem, row = evidence.clip_row("v1-c2")
        assert mem.ref == "V1" and row.id == "v1-clip1"
        assert evidence.clip_row("L1") == (None, None)
        assert evidence.clip_row("V1-C9") == (None, None)

    def test_an_empty_case(self):
        evidence = CaseEvidence([])
        assert evidence.is_empty and evidence.index() == {}
        assert evidence.digest() == "No evidence has been ingested for this case."
        assert evidence.question_context("what happened?").text == (
            "No evidence has been ingested for this case."
        )
        assert evidence.stats()["videos"] == 0


class TestHeadlines:
    def test_a_described_clip_is_headed_by_its_first_sentence(self):
        row = _clip(0, 0, 30, "P1 walks to the gate. P1 then sits down.")
        assert cc.clip_headline(row) == "P1 walks to the gate."

    def test_a_stored_headline_is_used(self):
        row = _clip(0, 0, 30, "P1 walks to the gate.", headline="A person at the gate")
        assert cc.clip_headline(row) == "A person at the gate"

    def test_a_clip_only_the_detector_saw_never_reads_as_a_description(self):
        row = _recording()[3]
        assert cc.clip_headline(row) == (
            "(detector only) movement for about 12s, up to 1 person(s) detected"
        )

    def test_the_span_comes_from_the_times_the_recording_uses(self):
        assert cc.clip_span_label(_clip(0, 360, 420, "x")) == "14:06:00-14:07:00"
        assert cc.clip_span_label(_clip(0, 360, 420, "x", kind="video")) == "00:06:00-00:07:00"


# ── People and movement ───────────────────────────────────────────────────────


class TestPeopleAndSightings:
    def test_people_carry_the_clips_they_appear_in(self):
        assert _case().people() == [{
            "video": "V1", "camera": "GATE", "label": "P1",
            "appearance": "white top, dark trousers",
            "first_seen": "14:06:00", "last_seen": "14:19:00",
            "clips": ["V1-C1", "V1-C2"], "uncertain_matches": 0,
        }]

    def test_a_sighting_for_every_clip_a_person_is_in_and_every_badge_event(self):
        sightings = _case().sightings()
        seen = [s for s in sightings if s["entity"] == "V1/P1"]
        assert [(s["ref"], s["camera_id"], s["label_start"]) for s in seen] == [
            ("V1-C1", "GATE", "14:06:00"), ("V1-C2", "GATE", "14:18:00"),
        ]
        assert seen[0]["start"] == "2026-11-10T14:06:00"
        assert seen[0]["end"] == "2026-11-10T14:07:00"
        assert seen[0]["uncertain"] is False
        badge = next(s for s in sightings if s["ref"] == "L1")
        assert badge["entity"] == "A. Kumar" and badge["camera_id"] == "Main Entrance"
        assert badge["note"] == "Badge entry at Main Entrance."

    def test_an_uncertain_match_is_carried_into_the_sighting(self):
        rows = _recording()
        rows[0].metadata_["people"][0]["uncertain_matches"] = 1
        assert all(s["uncertain"] for s in CaseEvidence(rows).sightings())


# ── What a model is shown for a question ──────────────────────────────────────


class TestQuestionContext:
    def test_shows_what_the_recording_is_the_matches_and_an_index_of_everything(self):
        context = _case().question_context("who carried the blue bucket?")
        text = context.text
        assert "## Video V1: camera GATE" in text
        assert "length 35m00s" in text
        assert "starts 2026-11-10 14:00:00 (clock times; source: on-screen clock)" in text
        assert "Overall: One person comes to the gate twice." in text
        assert "- P1: white top, dark trousers; seen 14:06:00 to 14:19:00" in text
        assert "[V1-C2 14:18:00-14:19:00] (match) P1 comes back carrying a blue bucket" in text
        assert "### Index of all activity in this recording" in text
        assert "[V1-C3 14:30:00-14:30:22] (detector only) movement for about 12s" in text
        # The best match first, as a row that can be looked at again.
        assert context.hits[0][0].ref == "V1" and context.hits[0][1].id == "v1-clip1"

    def test_why_times_are_or_are_not_clock_times_is_passed_on(self):
        note = ("An on-screen clock was found, but it does not advance in step with the "
                "video: it shows 2026-11-11 07:56:23 at 00:00:00 into the video.")
        evidence = CaseEvidence(_recording("video", clock_note=note))
        text = evidence.question_context("what time of day was this recorded?").text
        assert f"About its clock: {note}" in text  # the only clue to the time of day
        assert f"About its clock: {note}" in evidence.digest()
        assert evidence.overview()["videos"][0]["clock_note"] == note
        assert _case().overview()["videos"][0]["clock_note"] == ""

    def test_logs_and_statements_are_part_of_it(self):
        text = _case().question_context("who entered?").text
        assert "## Access-control log (1 entries, time order)" in text
        assert "- [L1 2026-11-10 14:05:40] A. Kumar (P001): entry at Main Entrance" in text
        assert "- [W1] Guard (assessed reliability 40%, about 2026-11-10 14:10):" in text

    def test_a_clip_not_yet_described_is_marked(self):
        text = _case().question_context("what happened at 14:30?").text
        assert "[V1-C3 14:30:00-14:30:22] (match; not yet looked at by the vision model)" in text

    def test_a_quiet_time_is_stated_with_the_activity_around_it(self):
        text = _case().question_context("what happened at 14:12?").text
        assert (
            "About the time asked about: No movement was recorded between 14:11:30 and "
            "14:13:29. The last activity before it was V1-C1 (14:06:00-14:07:00). The "
            "next activity after it was V1-C2 (14:18:00-14:19:00)."
        ) in text

    def test_a_time_with_activity_gets_no_such_note(self):
        text = _case().question_context("what happened at 14:06?").text
        assert "About the time asked about" not in text
        assert "[V1-C1 14:06:00-14:07:00] (match)" in text

    def test_a_position_in_the_video_works_when_the_clock_is_known(self):
        text = _case().question_context("what happened twelve minutes in?").text
        assert "No movement was recorded between 14:11:30 and 14:13:00." in text

    def test_positions_are_used_when_the_start_time_is_unknown(self):
        context = _case("video").question_context("what happens at minute 6?")
        assert "start time unknown, so times are positions in the video" in context.text
        assert "[V1-C1 00:06:00-00:07:00] (match)" in context.text
        assert context.hits[0][1].id == "v1-clip0"
        quiet = _case("video").question_context("what happens 12 minutes in?").text
        assert "No movement was recorded between 00:11:30 and 00:13:00." in quiet
        assert "The last activity before it was V1-C1 (00:06:00-00:07:00)." in quiet

    def test_a_time_the_recording_does_not_cover_is_said_to_be_outside_it(self):
        after = _case().question_context("what happened at 16:00?").text
        assert (
            "That time is outside this recording, which runs from 14:00:00 to 14:35:00."
        ) in after
        before = _case().question_context("what happened at 9:15?").text
        assert "That time is outside this recording" in before
        video_time = _case("video").question_context("what happens at minute 50?").text
        assert (
            "That time is outside this recording, which runs from 00:00:00 to 00:35:00."
        ) in video_time

    def test_stays_within_its_budget_however_much_evidence_there_is(self):
        rows = [_summary()] + [
            _clip(i, i * 20, i * 20 + 15, "P1 does something long-winded. " * 30)
            for i in range(100)
        ]
        logs = [_log(i, minutes=i % 30, seconds=i % 60) for i in range(1, 81)]
        text = CaseEvidence(rows, logs, [_statement()]).question_context(
            "what happened?", char_budget=14500).text
        assert len(text) <= 14600
        assert "...and 55 more entries." in text  # the log is cut, and says so


class TestIndex:
    def _memory(self, clips):
        return cc.group_videos([_summary(), *clips])[0]

    def _mixed(self):
        """One described clip, thirty the detector alone saw, one described."""
        clips = [_clip(0, 0, 10, "P1 walks in.")]
        clips += [
            _clip(i, i * 30, i * 30 + 10, "Movement.", vision=False, max_people=i % 3)
            for i in range(1, 31)
        ]
        clips.append(_clip(31, 1000, 1010, "P1 walks out."))
        return clips

    def test_every_clip_has_a_line_when_there_is_room(self):
        lines = cc._index_lines(self._memory(self._mixed()), char_budget=10_000)
        assert len(lines) == 32
        assert lines[0] == "[V1-C1 14:00:00-14:00:10] P1 walks in."

    def test_runs_the_detector_alone_saw_are_folded_first(self):
        lines = cc._index_lines(self._memory(self._mixed()), char_budget=600)
        assert lines == [
            "[V1-C1 14:00:00-14:00:10] P1 walks in.",
            "[V1-C2..C31 14:00:30-14:15:10] (detector only) 30 clips of movement, up to "
            "2 person(s) detected",
            "[V1-C32 14:16:40-14:16:50] P1 walks out.",
        ]

    def test_a_clip_that_matters_to_the_question_is_never_folded_away(self):
        clips = self._mixed()
        lines = cc._index_lines(self._memory(clips), char_budget=600, keep={clips[10].id})
        assert any(line.startswith("[V1-C11 ") for line in lines)
        assert any(line.startswith("[V1-C2..C10 ") for line in lines)
        assert any(line.startswith("[V1-C12..C31 ") for line in lines)

    def test_when_even_that_is_too_long_the_most_significant_are_kept(self):
        clips = [
            _clip(i, i * 30, i * 30 + 10, f"P1 does thing number {i} at the gate.",
                  priority=float(i))
            for i in range(60)
        ]
        lines = cc._index_lines(self._memory(clips), char_budget=700, keep={clips[0].id})
        assert lines[-1].startswith("(index shortened: ")
        assert " of 60 clips are not listed)" in lines[-1]
        listed = lines[:-1]
        assert listed[0].startswith("[V1-C1 ")  # kept because the question needs it
        assert listed[-1].startswith("[V1-C60 ")  # the most significant
        assert sum(len(line) + 1 for line in lines) <= 800


# ── What the investigation is shown ───────────────────────────────────────────


class TestDigest:
    def test_everything_is_there_with_its_reference(self):
        text = _case().digest()
        assert "## Video V1: camera GATE" in text
        assert "### Key moments in full (3 of 3 activity clips, time order)" in text
        assert "- [V1-C1 14:06:00-14:07:00] P1 (white top) walks to the gate" in text
        assert "- [V1-C3 14:30:00-14:30:22] Movement for about 12s" in text
        assert "## Access-control log (1 entries, time order)" in text
        assert "- [L1 2026-11-10 14:05:40] A. Kumar (P001): entry at Main Entrance" in text
        assert '"I think the delivery driver forced the gate."' in text

    def test_described_clips_come_before_those_only_the_detector_saw(self):
        clips = [
            _clip(i, i * 30, i * 30 + 10, "Movement.", vision=False, priority=9.0)
            for i in range(20)
        ]
        clips += [_clip(20, 900, 910, "P1 opens the gate.", priority=0.1)]
        text = cc.video_context_for_investigation([_summary(), *clips], max_clips=5)
        key_moments = text.split("### Index of all activity")[0]
        assert "[V1-C21 14:15:00-14:15:10] P1 opens the gate." in key_moments
        assert "### Key moments in full (5 of 21 activity clips, time order)" in text
        assert "### Index of all activity (one line per clip)" in text

    def test_stays_within_its_budget(self):
        rows = [_summary()] + [
            _clip(i, i * 20, i * 20 + 15, "P1 does something long-winded. " * 30)
            for i in range(100)
        ]
        logs = [_log(i, minutes=i % 30, seconds=i % 60) for i in range(1, 81)]
        text = CaseEvidence(rows, logs, [_statement("word " * 400)]).digest(char_budget=12500)
        assert len(text) <= 12600


class TestOverview:
    def test_lays_the_case_out_for_display(self):
        overview = _case().overview()
        assert overview["stats"] == {
            "videos": 1, "video_clips": 3, "clips_described": 2,
            "access_log_entries": 1, "witness_statements": 1, "footage_seconds": 2100.0,
        }
        video = overview["videos"][0]
        assert (video["ref"], video["video_id"], video["camera"]) == ("V1", "v1", "GATE")
        assert video["name"] == "gate.mp4" and video["time_kind"] == "clock"
        assert video["clock_source"] == "on-screen clock"
        assert video["has_footage"] is False  # no file was kept for this one
        first = video["clips"][0]
        assert (first["ref"], first["t_start"], first["t_end"]) == (
            "V1-C1", "14:06:00", "14:07:00")
        assert first["described"] is True and first["people"] == ["P1"]
        assert first["tiles"] == [361.0, 380.0, 400.0]
        assert video["clips"][2]["described"] is False
        assert video["clips"][2]["headline"].startswith("(detector only)")
        assert overview["access_logs"][0]["ref"] == "L1"
        assert overview["statements"][0]["ref"] == "W1"

    def test_says_whether_the_footage_was_kept(self, tmp_path):
        kept = tmp_path / "gate.mp4"
        kept.write_bytes(b"not really a video")
        rows = _recording(source_path=str(kept))
        assert CaseEvidence(rows).overview()["videos"][0]["has_footage"] is True
        kept.unlink()
        assert CaseEvidence(rows).overview()["videos"][0]["has_footage"] is False


# ── Evidence stored by the earlier pipelines ───────────────────────────────────

OLD_TEXT = (
    "1. **SUBJECTS:** One person is clearly visible in the foreground.\n"
    "2. **BACKGROUND:** Two other people stand at the far tables.\n"
    "3. **ACTIONS:** The person picks up a phone box, looks at it and puts it back."
)


def _window(i, start_s, end_s, text=OLD_TEXT):
    """A time window as the first, window-based pipeline stored it."""
    begins = START + timedelta(seconds=start_s)
    span = f"{_label(start_s, 'clock')}-{_label(end_s, 'clock')}"
    return SimpleNamespace(
        id=f"window{i}", type="video_frame", source="cam_c57d86f8", timestamp=begins,
        description=f"[{span}] Camera cam_c57d86f8: {text}", embedding=None,
        confidence_score=0.85,
        metadata_={"is_video_segment": True, "segment_index": i, "camera_id": "cam_c57d86f8",
                   "segment_start_s": float(start_s), "segment_end_s": float(end_s),
                   "frames_in_segment": 6},
    )


def _old_case():
    summary = SimpleNamespace(
        id="old-summary", type="video_frame", source="cam_c57d86f8", timestamp=START,
        description="Camera cam_c57d86f8 footage analysis: the full recording was reviewed "
                    "by a vision model in 2 consecutive time windows.",
        embedding=None, confidence_score=0.9,
        metadata_={"is_video_summary": True, "camera_id": "cam_c57d86f8",
                   "analysis_mode": "vision", "distinct_people_observed": 3},
    )
    frame = SimpleNamespace(  # one of the hundreds of per-frame detector rows
        id="frame0", type="video_frame", source="cam_c57d86f8", timestamp=START,
        description="[14:00:00] Camera cam_c57d86f8, frame 0: 3 people detected",
        embedding=None, confidence_score=0.55, metadata_={"frame_number": 0},
    )
    return CaseEvidence([summary, frame, _window(0, 0, 3), _window(1, 3, 6)])


class TestEarlierPipelines:
    def test_old_time_windows_can_be_cited(self):
        evidence = _old_case()
        assert list(evidence.items) == ["V1", "V1-S1", "V1-S2"]  # not the per-frame rows
        window = evidence.items["V1-S2"]
        assert window.kind == "video_clip" and window.time == "14:00:03-14:00:06"
        assert (window.start_s, window.end_s) == (3.0, 6.0)
        assert window.text.startswith("1. **SUBJECTS:**")
        assert evidence.resolve("v1-s1").ref == "V1-S1"
        # There is no footage to look at again for these.
        assert evidence.clip_row("V1-S1") == (None, None)

    def test_old_cases_are_shown_not_left_empty(self):
        overview = _old_case().overview()
        assert overview["stats"]["video_clips"] == 2
        assert overview["stats"]["clips_described"] == 2
        assert overview["stats"]["footage_seconds"] == 6.0
        video = overview["videos"][0]
        assert video["duration_s"] == 6.0 and video["clips_described"] == 2
        assert video["summary"].startswith("Camera cam_c57d86f8 footage analysis")
        assert [c["ref"] for c in video["clips"]] == ["V1-S1", "V1-S2"]
        first = video["clips"][0]
        assert (first["t_start"], first["t_end"]) == ("14:00:00", "14:00:03")
        assert first["described"] is True
        # The marked-up list reads as plain text in a headline.
        assert first["headline"].startswith("SUBJECTS: One person is clearly visible")
        assert "**" not in first["headline"]

    def test_the_agents_and_ask_are_shown_them_with_references(self):
        evidence = _old_case()
        assert "- [V1-S1 14:00:00-14:00:03] 1. **SUBJECTS:**" in evidence.digest()
        context = evidence.question_context("what did the person pick up?")
        assert "- [V1-S2 14:00:03-14:00:06] 1. **SUBJECTS:**" in context.text

    def test_a_numbered_list_is_not_headed_by_its_number(self):
        row = _clip(0, 0, 4, "1. **SUBJECTS:** 0. No people are visible in the foreground.\n"
                             "2. **ACTIONS:** The camera view shifts to a blue gate.")
        headline = cc.clip_headline(row)
        assert headline.startswith("SUBJECTS: 0. No people are visible in the foreground.")
        assert "The camera view shifts" in headline

    def test_a_plain_description_is_still_headed_by_its_first_sentence(self):
        row = _clip(0, 0, 4, "A person in a red jacket walks to the shelf. They pick up a box.")
        assert cc.clip_headline(row) == "A person in a red jacket walks to the shelf."


# ── Which rows belong to a case ───────────────────────────────────────────────


class TestCaseRows:
    @pytest.fixture
    def database(self, tmp_path):
        manager = DatabaseManager(f"sqlite:///{(tmp_path / 'rows.db').as_posix()}")
        manager.init_db()
        return manager

    def _add(self, manager, session, evidence_id, case_id=None):
        manager.insert_evidence(
            session, id=evidence_id, type="document", source="test", timestamp=START,
            description=evidence_id, metadata_={"case_id": case_id} if case_id else {},
        )

    def test_a_case_sees_its_own_evidence_and_never_another_cases(self, database):
        with database.session() as session:
            self._add(database, session, "a1", "case-a")
            self._add(database, session, "a2", "case-a")
            self._add(database, session, "b1", "case-b")
            self._add(database, session, "loose")
            ids = {r.id for r in cc.case_evidence_rows(session, "case-a")}
        assert ids == {"a1", "a2"}

    def test_a_case_with_nothing_filed_falls_back_to_unfiled_evidence_only(self, database):
        with database.session() as session:
            self._add(database, session, "b1", "case-b")
            self._add(database, session, "loose")
            ids = {r.id for r in cc.case_evidence_rows(session, "case-new")}
        assert ids == {"loose"}

    def test_logs_and_statements_are_loaded_by_case(self, database):
        with database.session() as session:
            self._add(database, session, "a1", "case-a")
            for case_id in ("case-a", "case-b"):
                database.insert_access_log(
                    session, id=f"log-{case_id}", person_id="P001", person_name="A. Kumar",
                    location="Main Entrance", timestamp=START, action="entry",
                    metadata_={"case_id": case_id},
                )
                database.insert_statement(
                    session, id=f"st-{case_id}", source="Guard", text="I saw nothing.",
                    timestamp=START, reliability_score=0.6, metadata_={"case_id": case_id},
                )
            evidence = CaseEvidence.load(session, "case-a")
            assert [log.id for log in evidence.logs] == ["log-case-a"]
            assert [st.id for st in evidence.statements] == ["st-case-a"]
            assert list(evidence.items) == ["L1", "W1", "E1"]
