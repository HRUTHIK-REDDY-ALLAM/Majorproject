"""Tests for the event-driven long-video pipeline (scan, events, clips,
vision selection, people, period memory, retrieval).

All offline: the vision model is disabled and videos are generated here.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from detective_ai.ingestion import video_memory as vm
from detective_ai.ingestion import video_scan as vs
from detective_ai.ingestion import video_understanding as vu
from detective_ai.storage import case_context as cc

START = datetime(2026, 11, 9, 14, 0, 0)
CLOCK = vs.Timebase(START, known=True)
VIDEO_TIME = vs.Timebase(START, known=False)


# ── helpers ───────────────────────────────────────────────────────────────────


def _bucket(index, active=0, people=0, seconds=4.0, motion=0.02, box=None):
    b = vs.Bucket(index=index, start=index * seconds, end=(index + 1) * seconds)
    b.samples = 8
    b.still = (int(b.start * 10), b.start)
    for k in range(active):
        offset = b.start + k * 0.5
        b.active.append(vs.Sample(frame_index=int(offset * 10), offset=offset, score=motion,
                                  box=box, motion=motion))
        b.motion_sum += motion
        b.motion_peak = max(b.motion_peak, motion)
    b.max_people = people
    return b


def _timeline(spec: str) -> list[vs.Bucket]:
    """'..##..P' -> buckets: '.' quiet, '#' motion, 'P' motion with a person."""
    return [
        _bucket(i, active=0 if c == "." else 4, people=1 if c == "P" else 0)
        for i, c in enumerate(spec)
    ]


def _record(index, start, end, vision=True, text="", people=1, observation=None):
    return vm.ClipRecord(
        index=index, start=start, end=end,
        start_time=START + timedelta(seconds=start),
        end_time=START + timedelta(seconds=end),
        description=text or f"clip {index}", vision=vision, max_people=people,
        person_tracks=people, active_seconds=end - start, priority=1.0,
        event_index=index, observation=observation,
    )


def _write_video(path, seconds, fps, draw, size=(320, 240)):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    rng = np.random.default_rng(0)
    background = np.full((h, w, 3), 90, np.uint8)
    for i in range(int(seconds * fps)):
        frame = cv2.add(background, rng.integers(0, 4, background.shape, dtype=np.uint8))
        draw(frame, i / fps)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def synthetic_video(tmp_path):
    """60 s, 10 fps: moving blocks at 20-30 s and 45-48 s, noise elsewhere."""
    def draw(frame, t):
        if 20 <= t < 30:
            x = int(20 + (t - 20) * 25)
            cv2.rectangle(frame, (x, 80), (x + 40, 200), (30, 30, 200), -1)
        if 45 <= t < 48:
            x = int(250 - (t - 45) * 50)
            cv2.rectangle(frame, (x, 60), (x + 30, 190), (200, 200, 30), -1)

    return _write_video(tmp_path / "synthetic.avi", 60, 10, draw)


@pytest.fixture
def clock_video(tmp_path):
    """90 s with a clock burned into the top-right corner whose seconds
    change every second, and one object crossing at 50-56 s."""
    def draw(frame, t):
        cv2.rectangle(frame, (0, 0), (320, 22), (25, 25, 25), -1)
        stamp = (START + timedelta(seconds=int(t))).strftime("%H:%M:%S")
        cv2.putText(frame, stamp, (228, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        if 50 <= t < 56:
            x = int(30 + (t - 50) * 40)
            cv2.rectangle(frame, (x, 100), (x + 36, 210), (30, 30, 200), -1)

    return _write_video(tmp_path / "clock.avi", 90, 10, draw)


# ── Layer 1: scan ─────────────────────────────────────────────────────────────


class TestScan:
    def test_finds_activity_only_where_something_moves(self, synthetic_video):
        result = vs.scan_video(synthetic_video, sample_fps=2, detector=lambda f: [])
        assert result.duration == pytest.approx(60, abs=0.5)
        events = vs.segment_events(result.buckets, result.sample_fps)
        spans = [(e[0].start, e[-1].end) for e in events]
        assert len(spans) == 2
        assert spans[0][0] == pytest.approx(20, abs=4) and spans[0][1] <= 36
        assert spans[1][0] == pytest.approx(44, abs=4) and spans[1][1] <= 52

    def test_detector_runs_only_when_needed(self, synthetic_video):
        calls = []
        result = vs.scan_video(
            synthetic_video, sample_fps=2, detector=lambda f: calls.append(1) or []
        )
        # ~13 s of motion at <=1 detector run/s, plus an idle check every 30 s.
        assert len(calls) == result.detections_run
        assert len(calls) < 25
        assert result.samples == 120

    def test_records_the_quiet_frame_before_activity(self, synthetic_video):
        result = vs.scan_video(synthetic_video, sample_fps=2, detector=lambda f: [])
        events = vs.segment_events(result.buckets, result.sample_fps)
        assert events[0][0].preroll is not None
        assert events[0][0].preroll[1] < events[0][0].active[0].offset

    def test_records_where_in_the_picture_the_movement_was(self, synthetic_video):
        result = vs.scan_video(synthetic_video, sample_fps=2, detector=lambda f: [])
        events = vs.segment_events(result.buckets, result.sample_fps)
        boxes = [s.box for b in events[0] for s in b.active if s.box]
        assert boxes
        # The first block moves across the middle band of the picture.
        assert all(0.2 < box[1] and box[3] < 0.95 for box in boxes)

    def test_detector_is_shown_a_crop_around_the_movement(self, synthetic_video):
        seen = []
        vs.scan_video(synthetic_video, sample_fps=2,
                      detector=lambda f: seen.append(f.shape[:2]) or [])
        # While something moves the detector gets a crop, not the whole frame.
        assert any(shape != (240, 320) for shape in seen)

    def test_detections_in_a_crop_are_placed_back_in_the_frame(self, synthetic_video):
        def detector(frame):
            if frame.shape[:2] == (240, 320):
                return []
            return [{"bbox_x": 1.0, "bbox_y": 1.0, "bbox_w": 20.0, "bbox_h": 60.0,
                     "confidence": 0.9, "label": "person"}]

        result = vs.scan_video(synthetic_video, sample_fps=2, detector=detector)
        frames = [f for b in result.buckets for f in b.person_frames]
        assert frames
        # A box at (1, 1) in a crop is somewhere inside the frame, not its corner.
        assert any(f["detections"][0]["bbox_x"] > 5 or f["detections"][0]["bbox_y"] > 5
                   for f in frames)

    def test_fetch_frames_returns_resized_frames(self, synthetic_video):
        frames = vs.fetch_frames(synthetic_video, [0, 250, 255, 590])
        assert set(frames) == {0, 250, 255, 590}
        assert all(f.shape[1] == vs.THUMB_WIDTH for f in frames.values())

    def test_fetch_frames_at_matches_frames_by_time(self, synthetic_video):
        # The red block is at x = 20 + (t - 20) * 25 between 20 s and 30 s.
        frames = vs.fetch_frames_at(synthetic_video, [5.0, 24.0, 28.0])
        assert set(frames) == {5.0, 24.0, 28.0}

        def red_left_edge(frame):
            red = (frame[:, :, 2] > 150) & (frame[:, :, 0] < 90)
            columns = np.flatnonzero(red.any(axis=0))
            return int(columns[0]) if len(columns) else None

        assert red_left_edge(frames[5.0]) is None
        assert red_left_edge(frames[24.0]) == pytest.approx(120, abs=6)
        assert red_left_edge(frames[28.0]) == pytest.approx(220, abs=6)

    def test_static_false_person_is_ignored_after_repeats(self):
        f = vs._StaticFilter()
        box = {"bbox_x": 10, "bbox_y": 10, "bbox_w": 50, "bbox_h": 100}
        kept = [len(f.keep([dict(box)])) for _ in range(4)]
        assert kept == [1, 1, 0, 0]


class TestOnScreenClock:
    def test_a_ticking_clock_is_not_activity(self, clock_video):
        result = vs.scan_video(clock_video, sample_fps=2, detector=lambda f: [])
        events = vs.segment_events(result.buckets, result.sample_fps)
        # Only the object crossing at 50-56 s is an event: not the clock,
        # and not the moment the minute changes (at 60 s).
        assert len(events) == 1
        assert events[0][0].start == pytest.approx(48, abs=4)
        assert events[0][-1].end <= 60

    def test_the_clock_is_located(self, clock_video):
        result = vs.scan_video(clock_video, sample_fps=2, detector=lambda f: [])
        assert result.osd_box is not None
        x0, y0, x1, y1 = result.osd_box
        assert y1 < 0.12 and x0 > 0.6  # top-right corner

    def test_movement_at_the_edge_is_not_mistaken_for_a_clock(self, tmp_path):
        # A large object moving along the bottom edge for the whole video.
        def draw(frame, t):
            x = int(10 + (t % 10) * 28)
            cv2.rectangle(frame, (x, 205), (x + 60, 239), (30, 30, 200), -1)

        path = _write_video(tmp_path / "edge.avi", 40, 10, draw)
        result = vs.scan_video(path, sample_fps=2, detector=lambda f: [])
        assert result.osd_box is None
        assert vs.segment_events(result.buckets, result.sample_fps)


# ── Layer 2: events and clips ─────────────────────────────────────────────────


class TestEvents:
    def test_short_gaps_join_one_event(self):
        events = vs.segment_events(_timeline("##.##"), sample_fps=2, gap_seconds=6)
        assert len(events) == 1
        assert len(events[0]) == 5  # the quiet bucket is kept inside the event

    def test_long_gaps_split_events(self):
        events = vs.segment_events(_timeline("##....##"), sample_fps=2, gap_seconds=6)
        assert len(events) == 2

    def test_brief_flicker_without_people_is_noise(self):
        buckets = [_bucket(0, active=1), _bucket(5, active=1, people=1)]
        events = vs.segment_events(buckets, sample_fps=2, gap_seconds=1,
                                   min_active_seconds=1.0)
        assert len(events) == 1 and events[0][0].index == 5


class TestClipPlanning:
    def test_a_clip_holds_what_one_sheet_can_show(self):
        # 8 buckets x 2 s of activity = 16 s; a sheet of 8 frames at 1 s each
        # holds 8 s, so the event is cut into two even clips.
        events = vs.segment_events(_timeline("P" * 8), sample_fps=2)
        clips = vs.plan_clips(events, sample_fps=2, budget=40, tiles=8, seconds_per_tile=1.0)
        assert len(clips) == 2
        assert [c.active_seconds for c in clips] == [8.0, 8.0]
        assert clips[0].end == clips[1].start

    def test_a_short_event_is_one_clip(self):
        events = vs.segment_events(_timeline("PP"), sample_fps=2)
        clips = vs.plan_clips(events, sample_fps=2, budget=40, tiles=16, seconds_per_tile=1.5)
        assert len(clips) == 1

    def test_long_busy_video_gets_capped_clip_length(self):
        events = vs.segment_events(_timeline("#" * 900), sample_fps=2)  # 1 hour
        clips = vs.plan_clips(events, sample_fps=2, budget=40, min_seconds=4,
                              max_seconds=120)
        assert all(c.duration <= 124 for c in clips)
        assert len(clips) == pytest.approx(40, abs=2)  # stretched to fit the budget
        # Even pieces, not 39 long ones and a stub.
        assert min(c.duration for c in clips) >= 80

    def test_brief_events_close_together_share_a_clip(self):
        events = vs.segment_events(_timeline("#....#....#"), sample_fps=2, gap_seconds=6)
        assert len(events) == 3
        clips = vs.plan_clips(events, sample_fps=2, budget=40)
        assert len(clips) == 1
        assert clips[0].events == 3
        assert clips[0].event_starts == [0.0, 20.0, 40.0]

    def test_events_far_apart_are_not_packed_together(self):
        buckets = _timeline("#" + "." * 60 + "#")  # 4 minutes apart
        events = vs.segment_events(buckets, sample_fps=2, gap_seconds=6)
        clips = vs.plan_clips(events, sample_fps=2, budget=40, max_seconds=120)
        assert len(clips) == 2

    def test_a_lull_stays_with_the_activity_before_it(self):
        events = vs.segment_events(_timeline("PP.PP"), sample_fps=2, gap_seconds=6)
        clips = vs.plan_clips(events, sample_fps=2, budget=40, tiles=4, seconds_per_tile=1.0)
        assert len(clips) == 2
        assert clips[0].end == 12.0  # the quiet bucket (8-12 s) closes the first clip
        assert len(clips[0].stills) == 1

    def test_people_raise_priority(self):
        quiet = vs.plan_clips([[_bucket(0, active=4)]], sample_fps=2)[0]
        busy = vs.plan_clips([[_bucket(0, active=4, people=2)]], sample_fps=2)[0]
        assert busy.priority > quiet.priority

    def test_vision_selection_covers_every_period_first(self):
        # Period 0 has many high-priority clips, period 1 one weak clip.
        clips = []
        for i in range(10):
            c = vs.plan_clips([[_bucket(i, active=4, people=2)]], 2, budget=1)[0]
            c.index, c.start = i, i * 10.0
            clips.append(c)
        weak = vs.plan_clips([[_bucket(0, active=1)]], 2, budget=1)[0]
        weak.index, weak.start = 10, 2000.0
        clips.append(weak)
        chosen = vs.select_for_vision(clips, budget=3, period_seconds=1800)
        assert len(chosen) == 3
        assert 10 in chosen

    def test_vision_selection_takes_all_when_budget_allows(self):
        events = vs.segment_events(_timeline("#" + "." * 60 + "#"), sample_fps=2, gap_seconds=6)
        clips = vs.plan_clips(events, sample_fps=2)
        assert vs.select_for_vision(clips, budget=40) == {c.index for c in clips}

    def test_zoom_region_covers_everything_that_moved(self):
        left = _bucket(0, active=4, box=(0.10, 0.40, 0.20, 0.70))
        right = _bucket(1, active=4, box=(0.30, 0.45, 0.42, 0.80))
        clip = vs.plan_clips([[left, right]], sample_fps=2)[0]
        x0, y0, x1, y1 = clip.roi
        assert x0 <= 0.10 and x1 >= 0.42 and y0 <= 0.40 and y1 >= 0.80
        assert (x1 - x0) * (y1 - y0) < 0.6

    def test_no_zoom_when_movement_spans_the_frame(self):
        wide = _bucket(0, active=4, box=(0.02, 0.05, 0.97, 0.95))
        assert vs.plan_clips([[wide]], sample_fps=2)[0].roi is None


class TestTiles:
    def test_tiles_start_with_before_frame_and_stay_in_order(self):
        bucket = _bucket(3, active=8, people=1)
        bucket.preroll = (100, 11.5)
        clip = vs.plan_clips([[bucket]], sample_fps=2, budget=1)[0]
        tiles = vs.select_tiles(clip, count=6)
        assert len(tiles) == 6
        assert tiles[0] == (100, 11.5, True)
        offsets = [t[1] for t in tiles]
        assert offsets == sorted(offsets)

    def test_tiles_are_spread_over_the_activity(self):
        bucket = _bucket(0, active=8)  # samples at 0.0 .. 3.5 s
        clip = vs.plan_clips([[bucket]], sample_fps=2, budget=1)[0]
        offsets = [t[1] for t in vs.select_tiles(clip, count=5)]
        assert offsets[0] == 0.0 and offsets[-1] == 3.5  # first and last moment
        assert max(b - a for a, b in zip(offsets, offsets[1:])) <= 1.5

    def test_tiles_favour_the_strongest_movement(self):
        bucket = _bucket(0, active=12)
        bucket.active[5].score = 0.9  # a peak in the middle
        clip = vs.plan_clips([[bucket]], sample_fps=2, budget=1)[0]
        offsets = [t[1] for t in vs.select_tiles(clip, count=5)]
        assert bucket.active[5].offset in offsets

    def test_every_packed_event_gets_a_frame(self):
        events = vs.segment_events(_timeline("####....#"), sample_fps=2, gap_seconds=6)
        clip = vs.plan_clips(events, sample_fps=2, budget=40)[0]
        assert clip.events == 2
        offsets = [t[1] for t in vs.select_tiles(clip, count=4)]
        assert any(o >= 32 for o in offsets)  # the brief second event is shown

    def test_a_lull_gets_a_frame(self):
        events = vs.segment_events(_timeline("####.####"), sample_fps=2, gap_seconds=6)
        clip = vs.plan_clips(events, sample_fps=2, budget=40)[0]
        offsets = [t[1] for t in vs.select_tiles(clip, count=8)]
        assert any(16 <= o < 20 for o in offsets)

    def test_someone_standing_still_is_still_shown(self):
        still = _bucket(2, active=0, people=1)  # detected, but nothing moved
        clip = vs.plan_clips([[still]], sample_fps=2, budget=1)[0]
        assert [t[1] for t in vs.select_tiles(clip, count=6)] == [8.0]


# ── Time labels ───────────────────────────────────────────────────────────────


class TestTimebase:
    def test_clock_times_when_the_start_is_known(self):
        assert CLOCK.label(125) == "14:02:05"
        assert CLOCK.span(60, 90) == "14:01:00-14:01:30"
        assert CLOCK.kind == "clock"

    def test_positions_in_the_video_when_it_is_not(self):
        assert VIDEO_TIME.label(125) == "00:02:05"
        assert VIDEO_TIME.label(3600 * 26 + 5) == "26:00:05"
        assert VIDEO_TIME.kind == "video"
        assert "not known" in VIDEO_TIME.describes

    def test_dates_appear_when_a_recording_crosses_midnight(self):
        late = vs.Timebase.for_video(datetime(2026, 11, 9, 23, 50), duration=1800)
        assert late.multi_day
        assert late.label(900) == "2026-11-10 00:05:00"

    def test_labels_convert_back_to_positions(self):
        assert CLOCK.offset_of("14:02:05") == 125
        assert CLOCK.offset_of("seen at 14:02:05 near the gate") == 125
        assert VIDEO_TIME.offset_of("00:02:05") == 125
        late = vs.Timebase.for_video(datetime(2026, 11, 9, 23, 50), duration=1800)
        assert late.offset_of("2026-11-10 00:05:00") == 900
        assert late.offset_of("00:05:00") == 900  # past midnight, date left off
        assert CLOCK.offset_of("no time here") is None

    def test_no_start_time_means_video_time(self):
        assert vs.Timebase.for_video(None, 60).kind == "video"


# ── People ────────────────────────────────────────────────────────────────────


def _obs(*people):
    return {"people": [dict(p) for p in people]}


class TestPeople:
    def test_first_person_is_numbered_from_one(self):
        registry = vm.PeopleRegistry()
        obs = _obs({"id": "", "look": "red jacket", "does": "walks in"})
        assert registry.assign(obs, 0, 10, 20) == ["P1"]
        assert obs["people"][0]["id"] == "P1" and obs["people"][0]["match"] == "new"

    def test_a_known_label_is_kept(self):
        registry = vm.PeopleRegistry()
        registry.assign(_obs({"id": "P1", "look": "red jacket", "does": "walks in"}), 0, 10, 20)
        obs = _obs({"id": "P1", "match": "probably same", "look": "red jacket", "does": "sits"})
        assert registry.assign(obs, 1, 600, 620) == ["P1"]
        person = registry.people["P1"]
        assert person.clips == [0, 1]
        assert person.first_s == 10 and person.last_s == 620
        assert person.uncertain_matches == 1

    def test_an_invented_label_becomes_the_next_person(self):
        registry = vm.PeopleRegistry()
        registry.assign(_obs({"id": "P1", "look": "red jacket", "does": "x"}), 0, 0, 5)
        obs = _obs({"id": "P7", "look": "blue coat", "does": "x"})
        assert registry.assign(obs, 1, 10, 15) == ["P2"]

    def test_one_label_cannot_be_two_people_in_a_clip(self):
        registry = vm.PeopleRegistry()
        obs = _obs({"id": "P1", "look": "red jacket", "does": "x"},
                   {"id": "P1", "look": "blue coat", "does": "y"})
        assert registry.assign(obs, 0, 0, 5) == ["P1", "P2"]

    def test_first_and_last_seen_come_from_the_times_quoted(self):
        registry = vm.PeopleRegistry()
        obs = _obs({"id": "", "look": "white top",
                    "does": "enters at 14:01:07, leaves by 14:01:19"})
        registry.assign(obs, 0, 60, 90, CLOCK)
        person = registry.people["P1"]
        assert (person.first_s, person.last_s) == (67, 79)
        assert person.to_dict(CLOCK)["first_seen"] == "14:01:07"

    def test_the_prompt_lists_recent_people_and_the_next_number(self):
        registry = vm.PeopleRegistry()
        for i in range(8):
            registry.assign(_obs({"id": "", "look": f"coat {i}", "does": "x"}), i, i * 100, i * 100 + 5)
        text = registry.prompt_lines(CLOCK, limit=3)
        assert "P8: coat 7" in text and "P1:" not in text
        assert "P9" in text  # tells the model which number is free


# ── Layer 4: memory ───────────────────────────────────────────────────────────


class TestPeriods:
    def test_clips_are_assigned_to_their_period(self):
        periods = vm.plan_periods(3600, 1800)
        vm.assign_clips(periods, [_record(0, 10, 20), _record(1, 1900, 1950)])
        assert [p.clip_indices for p in periods] == [[0], [1]]

    def test_detector_summary_never_claims_actions(self):
        periods = vm.plan_periods(600, 1800)
        clips = [_record(0, 10, 40, vision=False, people=2)]
        vm.assign_clips(periods, clips)
        vm.summarize_periods(periods, clips, START, use_llm=False)
        assert periods[0].method == "detector"
        assert "up to 2 person(s)" in periods[0].summary

    def test_open_threads_chain_into_the_next_period(self, monkeypatch):
        sent = []

        def fake_chat(system, user, **kwargs):
            sent.append(user)
            return {"summary": f"summary {len(sent)}", "people": "red jacket",
                    "open_threads": [f"thread {len(sent)}"]}

        monkeypatch.setattr(vu, "chat_json", fake_chat)
        monkeypatch.setattr(vu, "is_available", lambda: True)
        periods = vm.plan_periods(3600, 1800)
        clips = [_record(0, 10, 20), _record(1, 1900, 1950)]
        vm.assign_clips(periods, clips)
        vm.summarize_periods(periods, clips, CLOCK)
        assert [p.method for p in periods] == ["llm", "llm"]
        assert "thread 1" in sent[1] and "summary 1" in sent[1]

    def test_quota_exhaustion_falls_back_to_detector_summaries(self, monkeypatch):
        def no_quota(*a, **k):
            raise vu.DailyQuotaError("spent")

        monkeypatch.setattr(vu, "chat_json", no_quota)
        monkeypatch.setattr(vu, "is_available", lambda: True)
        periods = vm.plan_periods(600, 1800)
        clips = [_record(0, 10, 20)]
        vm.assign_clips(periods, clips)
        stats = vm.summarize_periods(periods, clips, START)
        assert stats["quota_exhausted"] and periods[0].method == "detector"

    def test_quiet_periods_are_folded(self):
        periods = vm.plan_periods(4 * 1800, 1800)
        for p in periods:
            p.method = "quiet"
        periods[3].method = "llm"
        runs = vm.fold_quiet(periods)
        assert [len(r) for r in runs] == [3, 1]


def _narrative(clips, synthesis=None, timebase=CLOCK, duration=7200, **kwargs):
    periods = vm.plan_periods(duration, 1800)
    vm.assign_clips(periods, clips)
    vm.summarize_periods(periods, clips, timebase, use_llm=False)
    return vm.render_narrative(
        camera_id="cam", timebase=timebase, duration=duration, periods=periods,
        clips=clips, events=len(clips), synthesis=synthesis, **kwargs,
    )


class TestNarrative:
    def test_states_limits_and_coverage(self):
        clips = [_record(0, 10, 20, vision=True), _record(1, 4000, 4050, vision=False)]
        text = _narrative(clips, {"distinct_people": 1})
        assert "1 person(s) are the subject" in text
        assert "Only 1 of 2 activity clips" in text
        assert "do NOT identify anyone" in text
        assert "do not establish intent" in text.lower()

    def test_uses_the_reconciled_account(self):
        text = _narrative(
            [_record(0, 10, 20)],
            {
                "distinct_people": 1,
                "people_reasoning": "the same person continues across both clips",
                "summary": "A person enters and takes an item.",
                "setting": "shop aisle",
                "timeline": [{"time": "14:00:18", "event": "item taken from shelf"}],
                "object_events": ["a small item is taken from the shelf"],
                "uncertainties": ["the item is not clearly identifiable"],
            },
        )
        for expected in ("shop aisle", "A person enters and takes an item.",
                         "item taken from shelf", "not clearly identifiable",
                         "the same person continues"):
            assert expected in text

    def test_background_people_are_kept_out_of_the_subject_count(self):
        """A busy shop must not turn bystanders into participants."""
        text = _narrative([_record(0, 10, 20)],
                          {"distinct_people": 1, "background_people": "a few passers-by"})
        assert "1 person(s) are the subject" in text
        assert "a few passers-by" in text
        assert "NOT part of the subject count" in text

    def test_without_reconciliation_the_clips_are_the_account(self):
        clip = _record(0, 10, 20, text="P1 reaches toward a shelf.", observation={
            "headline": "A person reaches toward a shelf.",
            "events": [{"t": "14:00:12", "what": "reaches toward a shelf"}],
        })
        people = [{"id": "P1", "look": "red jacket", "first_seen": "14:00:10",
                   "last_seen": "14:00:20"}]
        text = _narrative([clip], None, duration=600, people=people)
        assert "reaches toward a shelf" in text
        assert "did not complete" in text
        assert "upper bound on distinct people" in text
        assert "14:00:12: reaches toward a shelf" in text  # timeline from the clip itself

    def test_detector_only_never_reads_as_knowing_what_happened(self):
        text = _narrative([_record(0, 10, 20, vision=False, people=2)], None, duration=600)
        assert "nothing is known about what anyone did" in text
        assert "not a count of distinct people" in text

    def test_unknown_start_time_is_stated(self):
        text = _narrative([_record(0, 10, 20)], None, timebase=VIDEO_TIME, duration=600)
        assert "start time not known" in text
        assert "positions in the video" in text
        assert "cannot be matched against access logs" in text

    def test_says_where_the_clock_time_came_from(self):
        text = _narrative([_record(0, 10, 20)], None, duration=600,
                          clock_note="The start time was read from the camera's on-screen clock.")
        assert "Times are clock times." in text
        assert "on-screen clock" in text

    def test_no_activity_at_all(self):
        text = _narrative([], None, duration=600, overview="An empty corridor.")
        assert "No movement or people were detected" in text
        assert "An empty corridor." in text


# ── Layer 5: retrieval ────────────────────────────────────────────────────────


def _row(i, start, text, time_kind="clock", **meta):
    end = START + timedelta(seconds=start + 30)
    base = CLOCK if time_kind == "clock" else VIDEO_TIME
    return SimpleNamespace(
        id=f"clip{i}", source="cam", timestamp=START + timedelta(seconds=start),
        description=f"[{base.span(start, start + 30)}] Camera cam: {text}",
        embedding=None, confidence_score=0.85, type="video_frame",
        metadata_={"is_video_clip": True, "clip_index": i, "video_id": "v1",
                   "end_time": end.isoformat(), "vision_reviewed": True,
                   "start_s": float(start), "end_s": float(start + 30),
                   "t_start": base.label(start), "t_end": base.label(start + 30),
                   "time_kind": time_kind, **meta},
    )


class TestRetrieval:
    def _clips(self, time_kind="clock"):
        return [
            _row(0, 0, "A person in a red jacket walks to the shelf.", time_kind, people=["P1"]),
            _row(1, 600, "The person in the red jacket picks up a yellow box.", time_kind,
                 people=["P1"]),
            _row(2, 1200, "A delivery driver wheels in a trolley of crates.", time_kind,
                 people=["P2"]),
            _row(3, 3600, "The shop is closed and the lights go off.", time_kind),
        ]

    def test_parses_clock_times(self):
        assert cc.question_time_ranges("what happened at 14:10?") == [(51000 - 30, 51000 + 89)]
        assert cc.question_time_ranges("at 2:10 pm") == [(51000 - 30, 51000 + 89)]
        assert cc.question_time_ranges("around 3pm") == [(54000, 54000 + 3599)]
        assert cc.question_time_ranges("2:05 people walked in") == [(7500 - 30, 7500 + 89)]

    def test_keywords_find_the_moment(self):
        hits = cc.rank_clips("who picked up the yellow box?", self._clips(), top_k=1)
        assert hits[0].id == "clip1"

    def test_clock_time_finds_the_moment(self):
        hits = cc.rank_clips("what happened at 14:20?", self._clips(), top_k=1)
        assert hits[0].id == "clip2"

    def test_end_of_recording(self):
        hits = cc.rank_clips("what happened at the end?", self._clips(), top_k=1)
        assert hits[0].id == "clip3"

    def test_a_person_label_finds_their_clips(self):
        hits = cc.rank_clips("what did P2 do?", self._clips(), top_k=1)
        assert hits[0].id == "clip2"

    def test_neighbours_give_before_and_after(self):
        clips = self._clips()
        around = cc.with_neighbours([clips[1]], clips)
        assert [(r.id, label) for r, label in around] == [
            ("clip0", "before"), ("clip1", "match"), ("clip2", "after"),
        ]

    def test_question_context_is_bounded(self, monkeypatch):
        monkeypatch.setattr(cc, "_question_embedding", lambda q: None)
        clips = [_row(i, i * 60, "movement " * 200) for i in range(300)]
        summary = SimpleNamespace(
            id="s", source="cam", timestamp=START, description="overall " * 3000,
            embedding=None, confidence_score=0.9, type="video_frame",
            metadata_={"is_video_summary": True, "video_id": "v1"},
        )
        text = cc.video_context_for_question(clips + [summary], "what happened?",
                                             char_budget=14000)
        assert len(text) <= 14500
        assert "(match)" in text
        assert "Index of all activity" in text
