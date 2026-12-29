"""Tests for what the vision model is shown and how its reply is used:
contact sheets, zoom, the structured observation, and the full pipeline
with a stand-in for the vision model."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from detective_ai import llm
from detective_ai.ingestion import video_pipeline as vp
from detective_ai.ingestion import video_scan as vs
from detective_ai.ingestion import video_understanding as vu

START = datetime(2026, 11, 9, 14, 0, 0)


def _frame(w=640, h=480, value=60):
    return np.full((h, w, 3), value, np.uint8)


# ── Contact sheets ────────────────────────────────────────────────────────────


class TestSheet:
    def test_sheet_is_exactly_the_size_the_model_looks_at(self):
        tiles = [vu.Tile(f"14:00:{i:02d}", _frame()) for i in range(16)]
        sheet = vu.build_sheet(tiles)
        assert sorted(sheet.shape[:2]) == [vu.SHEET_SHORT, vu.SHEET_LONG]

    def test_sheet_shape_does_not_depend_on_how_many_frames(self):
        for count in (1, 5, 12, 20):
            sheet = vu.build_sheet([vu.Tile("t", _frame()) for _ in range(count)])
            assert sorted(sheet.shape[:2]) == [vu.SHEET_SHORT, vu.SHEET_LONG]

    def test_sixteen_standard_frames_fit_at_about_300_pixels(self):
        plan = vu.plan_sheet(16, 4 / 3)
        assert plan.cols * plan.rows >= 16
        assert plan.cell_w >= 290 and plan.cell_h >= 220
        assert plan.cols * plan.cell_w <= plan.width
        assert plan.rows * plan.cell_h <= plan.height

    def test_fewer_frames_are_shown_larger(self):
        assert vu.plan_sheet(6, 4 / 3).cell_w > vu.plan_sheet(16, 4 / 3).cell_w

    def test_tall_frames_get_a_tall_sheet(self):
        plan = vu.plan_sheet(16, 9 / 16)
        assert plan.height > plan.width

    def test_capacity_counts_the_spare_cells(self):
        plan = vu.plan_sheet(16, 1.0)
        assert plan.capacity >= 16
        assert plan.capacity == (plan.width // plan.cell_w) * (plan.height // plan.cell_h)

    def test_frames_differ_from_the_blank_sheet(self):
        sheet = vu.build_sheet([vu.Tile("14:00:00", _frame(value=200))])
        assert sheet.max() > 150  # the frame was drawn
        assert sheet[0, 0].max() < 50 or sheet.mean() < 200  # on a dark sheet

    def test_full_view_tile_gets_the_zoom_outline(self):
        plain = vu.build_sheet([vu.Tile("a FULL VIEW", _frame(), full_view=True),
                                vu.Tile("b", _frame(320, 240))])
        outlined = vu.build_sheet([vu.Tile("a FULL VIEW", _frame(), full_view=True),
                                   vu.Tile("b", _frame(320, 240))],
                                  zoom_rect=(100, 100, 420, 340))
        yellow = (outlined[:, :, 2] > 200) & (outlined[:, :, 1] > 200) & (outlined[:, :, 0] < 80)
        assert yellow.sum() > 50
        assert not np.array_equal(plain, outlined)

    def test_montage_grid_shape(self):
        tiles = [(float(i), np.full((180, 320, 3), 40, np.uint8)) for i in range(4)]
        assert vu.build_montage(tiles, cols=3, cell_width=200).shape[1] == 600


class TestZoom:
    def test_a_small_region_is_zoomed(self):
        rect = vu.choose_zoom((0.1, 0.4, 0.4, 0.8), 640, 480, 16)
        assert rect is not None
        left, top, right, bottom = rect
        assert left <= 64 and right >= 256 and top <= 192 and bottom >= 384

    def test_a_region_that_is_most_of_the_frame_is_not(self):
        assert vu.choose_zoom((0.05, 0.05, 0.95, 0.95), 640, 480, 16) is None

    def test_no_region_no_zoom(self):
        assert vu.choose_zoom(None, 640, 480, 16) is None

    def test_a_zoom_that_would_not_enlarge_anything_is_skipped(self):
        # A tall thin crop of a wide frame packs badly: only used if it
        # really makes the subject bigger.
        rect = vu.choose_zoom((0.0, 0.0, 0.62, 1.0), 640, 480, 16)
        assert rect is None

    def test_extreme_shapes_are_widened(self):
        left, top, right, bottom = vu.fit_roi((0.48, 0.1, 0.52, 0.9), 640, 480)
        assert (right - left) / (bottom - top) >= 0.59


# ── The model's reply ─────────────────────────────────────────────────────────


class TestObservation:
    def test_normalises_a_well_formed_reply(self):
        obs = vu.normalise_observation({
            "headline": "A person walks to the gate.",
            "setting": "courtyard",
            "people": [{"id": "p1", "match": "new", "look": "white top", "does": "walks"}],
            "vehicles": [{"look": "red car", "does": "passes"}],
            "objects": ["a box is put down"],
            "events": [{"t": "14:00:07", "what": "enters"}],
            "background": "none", "end_state": "at the gate", "unclear": "",
        })
        assert obs["people"][0]["id"] == "P1"
        assert obs["background"] == ""  # "none" means nothing to report
        assert obs["events"] == [{"t": "14:00:07", "what": "enters"}]

    def test_tolerates_a_sloppy_reply(self):
        obs = vu.normalise_observation({
            "headline": "Someone  passes.\n",
            "people": ["a man in blue", {"look": "", "does": ""}, 5],
            "vehicles": "none",
            "objects": "a bag is carried",
            "events": [{"time": "14:00:01", "event": "passes"}, "nonsense"],
        })
        assert obs["headline"] == "Someone passes."
        assert obs["people"] == [{"id": "", "match": "", "look": "a man in blue", "does": ""}]
        assert obs["objects"] == ["a bag is carried"]
        assert obs["events"] == [{"t": "14:00:01", "what": "passes"}]

    def test_garbage_gives_an_empty_observation(self):
        obs = vu.normalise_observation("not a dict")
        assert obs["headline"] == "" and obs["people"] == []

    def test_renders_one_readable_paragraph(self):
        text = vu.render_observation({
            "headline": "A person walks to the gate",
            "people": [{"id": "P1", "match": "probably same", "look": "white top",
                        "does": "walks to the gate at 14:00:07"}],
            "vehicles": [{"look": "red car", "does": "passes outside"}],
            "objects": ["P1 puts a box down"],
            "background": "", "end_state": "P1 is at the gate", "unclear": "the box label",
        })
        assert text.startswith("A person walks to the gate.")
        assert "P1 (white top) [probably the same person as before]: walks to the gate" in text
        assert "Vehicle (red car): passes outside." in text
        assert "At the end: P1 is at the gate." in text
        assert "Unclear: the box label." in text
        assert "\n" not in text


class TestDescribeClip:
    def _reply(self, monkeypatch, data, text=""):
        calls = []

        def fake(prompt, image, **kwargs):
            calls.append(prompt)
            return llm.LLMResult(data, "vision-model", text or json.dumps(data or {}))

        monkeypatch.setattr(llm, "chat_vision_json", fake)
        return calls

    def test_prompt_carries_people_and_previous_clip(self, monkeypatch):
        calls = self._reply(monkeypatch, {"headline": "x", "people": []})
        vu.describe_clip(np.zeros((896, 1344, 3), np.uint8), 16, "14:00:00-14:00:20", "20s",
                         people_so_far="P1: red jacket (last seen 13:59:40)",
                         previous="(13:59:30-13:59:40) P1 walked in.", zoomed=True,
                         has_before=True)
        prompt = calls[0]
        assert "P1: red jacket" in prompt and "P1 walked in." in prompt
        assert "FULL VIEW" in prompt and "landmark" in prompt
        assert "16 frames" in prompt

    def test_first_clip_says_nobody_has_been_seen(self, monkeypatch):
        calls = self._reply(monkeypatch, {"headline": "x"})
        vu.describe_clip(np.zeros((896, 1344, 3), np.uint8), 4, "a-b", "4s")
        assert "Nobody has been described earlier" in calls[0]

    def test_a_reply_that_is_not_json_is_kept_as_words(self, monkeypatch):
        self._reply(monkeypatch, None, text="A man walks past the gate.")
        obs = vu.describe_clip(np.zeros((896, 1344, 3), np.uint8), 4, "a-b", "4s")
        assert obs["headline"] == "A man walks past the gate."

    def test_an_empty_reply_is_no_description(self, monkeypatch):
        self._reply(monkeypatch, {"headline": "", "people": []})
        assert vu.describe_clip(np.zeros((896, 1344, 3), np.uint8), 4, "a-b", "4s") is None


class TestDailyQuotaDetection:
    class _Resp:
        def __init__(self, text):
            self.text = text
            self.headers = {}

    def test_per_day_limit_detected(self):
        r = self._Resp('{"error":{"message":"Rate limit reached ... on tokens per day (TPD): Limit 200000"}}')
        assert vu._is_daily_limit(r) is True

    def test_per_minute_limit_not_treated_as_daily(self):
        r = self._Resp('{"error":{"message":"Rate limit reached ... on input tokens per minute (ITPM): Limit 7000"}}')
        assert vu._is_daily_limit(r) is False


# ── The on-screen clock ───────────────────────────────────────────────────────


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
def short_video(tmp_path):
    """40 s: an object crosses at 10-16 s and again at 30-33 s."""
    def draw(frame, t):
        if 10 <= t < 16:
            x = int(20 + (t - 10) * 40)
            cv2.rectangle(frame, (x, 90), (x + 40, 200), (30, 30, 200), -1)
        if 30 <= t < 33:
            x = int(240 - (t - 30) * 50)
            cv2.rectangle(frame, (x, 70), (x + 30, 190), (200, 200, 30), -1)

    return _write_video(tmp_path / "short.avi", 40, 10, draw)


class TestClockReading:
    # Where the scan found the clock: the top-right corner.
    CORNER = (0.9, 0.02, 0.98, 0.06)

    def _reading(self, monkeypatch, video, reply, osd_box=None):
        self.asked = []

        def vision(prompt, image, **kw):
            self.asked.append(prompt)
            return llm.LLMResult(reply, "vision-model", "{}")

        monkeypatch.setattr(vu, "is_available", lambda: True)
        monkeypatch.setattr(llm, "chat_vision_json", vision)
        return vp.read_onscreen_clock(video, 40.0, osd_box)

    def _six(self, *seconds, day="2026-11-09 14:00:"):
        """A reply for the six frames, taken at 0.6, 8.2, 15.8, 23.3, 30.9
        and 38.5 s: the second shown on each (None = unreadable)."""
        return {"text": f"{day}{seconds[0]:02d}", "camera_label": "CAM2", "times": {
            name: (None if s is None else f"{day}{s:02d}") for name, s in zip("ABCDEF", seconds)
        }}

    def test_consistent_times_give_the_start_time(self, monkeypatch, short_video):
        # Where the clock is on the picture is not known: three frames, at
        # 0.6 s, 19.6 s and 38.5 s, each shown as its top and bottom edge.
        reading = self._reading(monkeypatch, short_video, {
            "a_text": "2026-11-09 14:00:00", "a": "2026-11-09 14:00:00",
            "b": "2026-11-09 14:00:20", "c": "2026-11-09 14:00:38", "camera_label": "CAM2",
        })
        assert reading.start_time == START
        assert reading.camera_label == "CAM2"
        assert "on-screen clock" in reading.note and "3 of the 3 frames" in reading.note
        assert "3 frames of the same recording" in self.asked[0]

    def test_six_frames_are_read_when_the_clock_has_been_located(
        self, monkeypatch, short_video
    ):
        reading = self._reading(monkeypatch, short_video,
                                self._six(0, 8, 15, 23, 30, 38), self.CORNER)
        assert reading.start_time == START
        assert "6 of the 6 frames" in reading.note
        assert "6 frames of the same recording" in self.asked[0]
        assert "marked 'name'" in self.asked[0]  # the opposite edge, for the camera's name

    def test_one_misread_frame_is_outvoted(self, monkeypatch, short_video):
        # The third frame's seconds are misread: 45 for 15.
        reading = self._reading(monkeypatch, short_video,
                                self._six(0, 8, 45, 23, 30, 38), self.CORNER)
        assert reading.start_time == START
        assert "5 of the 6 frames" in reading.note
        assert "less certain" not in reading.note  # the frames either side vouch for it

    def test_a_frame_that_could_not_be_read_is_left_out(self, monkeypatch, short_video):
        reading = self._reading(monkeypatch, short_video,
                                self._six(0, None, 15, 23, None, 38), self.CORNER)
        assert reading.start_time == START and "4 of the 4 frames" in reading.note

    def test_a_first_frame_that_disagrees_is_said_to_leave_the_start_less_certain(
        self, monkeypatch, short_video
    ):
        # The clock was 5 s ahead on the first frame only: a misread, or a
        # playback that had not started. Nothing before it can say which.
        reading = self._reading(monkeypatch, short_video,
                                self._six(5, 8, 15, 23, 30, 38), self.CORNER)
        assert reading.start_time == START
        assert "The first frame read differently" in reading.note
        assert "first 8s of the recording are less certain" in reading.note

    def test_two_frames_out_of_step_mean_the_clock_is_not_trusted(
        self, monkeypatch, short_video
    ):
        # As a phone recording of a DVR playback does: the clock stands
        # still at the start, then lags again at the end.
        reading = self._reading(monkeypatch, short_video,
                                self._six(7, 9, 15, 23, 30, 35), self.CORNER)
        assert reading.start_time is None
        assert "does not advance in step" in reading.note
        assert "it shows 2026-11-09 14:00:07 at 00:00:00 into the video and 14:00:35 at " \
               "00:00:38" in reading.note
        assert "28s of clock in 37s of video" in reading.note
        assert "named by their position in the video" in reading.note

    def test_two_of_three_is_not_enough(self, monkeypatch, short_video):
        # With only three frames, one that disagrees cannot be told from a
        # clock that is out of step for a third of the recording.
        reading = self._reading(monkeypatch, short_video, {
            "a_text": "14:00:00", "a": "2026-11-09 14:08:00",
            "b": "2026-11-09 14:00:20", "c": "2026-11-09 14:00:38",
        })
        assert reading.start_time is None

    def test_a_clock_out_of_step_with_the_video_is_not_used(self, monkeypatch, short_video):
        # A screen recording of a playback: 30 s of clock in 38 s of video.
        reading = self._reading(monkeypatch, short_video, {
            "a_text": "07:56:23", "a": "2026-11-11 07:56:23",
            "b": "2026-11-11 07:56:38", "c": "2026-11-11 07:56:53",
        })
        assert reading.start_time is None
        assert "does not advance in step" in reading.note

    def test_the_six_cuts_fit_in_one_image_the_model_reads_at_full_size(
        self, monkeypatch, short_video
    ):
        sheets = []
        monkeypatch.setattr(vu, "encode_jpeg", lambda image, quality=85: sheets.append(image))
        monkeypatch.setattr(vu, "is_available", lambda: True)
        vp.read_onscreen_clock(short_video, 40.0, self.CORNER)
        height, width = sheets[0].shape[:2]
        assert width <= vu.SHEET_LONG and height <= vu.SHEET_SHORT

    def test_no_clock_on_screen(self, monkeypatch, short_video):
        reading = self._reading(monkeypatch, short_video,
                                {"a": None, "b": None, "c": None, "camera_label": ""})
        assert reading.start_time is None and reading.note == ""

    def test_without_a_vision_model_nothing_is_read(self, monkeypatch, short_video):
        monkeypatch.setattr(vu, "is_available", lambda: False)
        assert vp.read_onscreen_clock(short_video, 40.0).start_time is None


# ── The whole pipeline, with a stand-in vision model ──────────────────────────


@pytest.fixture
def scratch_db(tmp_path):
    from detective_ai.storage.database import db

    db.__init__(f"sqlite:///{(tmp_path / 'pipeline.db').as_posix()}")
    db.init_db()
    return db


@pytest.fixture
def fake_models(monkeypatch):
    """A vision model that 'sees' one person per clip, and a text model
    that reconciles them. Records what it was asked."""
    asked = {"vision": [], "text": []}

    def vision(prompt, image, **kwargs):
        asked["vision"].append(prompt)
        if "strips" in prompt:  # the clock question
            return llm.LLMResult({"a": None, "b": None, "c": None, "camera_label": "CAM7"},
                                 "vision-model", "{}")
        seen_before = "P1:" in prompt
        return llm.LLMResult({
            "headline": "A person in a red jacket crosses the room.",
            "setting": "an empty room",
            "people": [{"id": "P1" if seen_before else "", "match": "same" if seen_before else "new",
                        "look": "red jacket, dark trousers", "does": "walks from left to right"}],
            "events": [{"t": "00:00:11", "what": "enters from the left"}],
            "end_state": "the room is empty",
        }, "vision-model", "{}")

    def text(system, user, **kwargs):
        asked["text"].append(user)
        return {"distinct_people": 1, "summary": "One person crosses the room twice.",
                "setting": "an empty room", "people_reasoning": "same clothing both times",
                "timeline": [{"time": "00:00:11", "event": "P1 enters"}]}

    monkeypatch.setattr(llm, "chat_vision_json", vision)
    monkeypatch.setattr(vu, "chat_json", text)
    monkeypatch.setattr(vu, "is_available", lambda: True)
    monkeypatch.setattr(vp, "_embed", lambda texts: None)
    return asked


def _stored(db, case_id):
    from detective_ai.storage.case_context import CaseEvidence

    with db.session() as session:
        evidence = CaseEvidence.load(session, case_id)
        return evidence.overview(), evidence.digest(), evidence.sightings()


class TestPipeline:
    def test_a_video_becomes_linked_evidence(self, scratch_db, fake_models, short_video):
        vp.ensure_case("case-1", "Test", "")
        result = vp.process_video_file(short_video, "", None, case_id="case-1",
                                       keep="reference")
        assert result["clips"] >= 1
        assert result["clips_described_by_vision"] == result["clips"]
        assert result["camera_id"] == "CAM7"  # read from the picture
        assert result["time_kind"] == "video"  # no clock could be read
        assert result["distinct_people"] == 1
        assert result["people_labelled"] == 1  # the same person both times

        overview, digest, sightings = _stored(scratch_db, "case-1")
        video = overview["videos"][0]
        assert video["summary"] == "One person crosses the room twice."
        assert video["people"][0]["id"] == "P1"
        assert video["has_footage"]
        assert [c["described"] for c in video["clips"]] == [True] * len(video["clips"])
        assert all(c["tiles"] for c in video["clips"])
        assert "V1-C1" in digest and "red jacket" in digest
        assert {s["entity"] for s in sightings} == {"V1/P1"}

    def test_the_second_clip_is_told_who_was_seen_in_the_first(
        self, scratch_db, fake_models, short_video
    ):
        vp.ensure_case("case-2", "Test", "")
        result = vp.process_video_file(short_video, "cam", None, case_id="case-2")
        clip_prompts = [p for p in fake_models["vision"] if "strips" not in p]
        if result["clips"] >= 2:
            assert "Nobody has been described earlier" in clip_prompts[0]
            assert "P1: red jacket" in clip_prompts[1]
            assert "Just before this clip" in clip_prompts[1]

    def test_a_given_start_time_is_used_and_the_clock_is_not_read(
        self, scratch_db, fake_models, short_video
    ):
        vp.ensure_case("case-3", "Test", "")
        result = vp.process_video_file(short_video, "Gate", START, case_id="case-3")
        assert result["time_kind"] == "clock"
        assert result["start_time"] == START.isoformat()
        assert result["clock_source"] == "given at upload"
        assert result["clock_note"] == "The recording's start time was given when it was uploaded."
        assert not any("strips" in p for p in fake_models["vision"])
        overview, _, _ = _stored(scratch_db, "case-3")
        assert overview["videos"][0]["clock_note"] == result["clock_note"]
        first = overview["videos"][0]["clips"][0]
        assert first["t_start"].startswith("14:00:")

    def test_quota_running_out_leaves_detector_descriptions(
        self, scratch_db, fake_models, short_video, monkeypatch
    ):
        def spent(prompt, image, **kwargs):
            raise llm.DailyQuotaError("spent")

        monkeypatch.setattr(llm, "chat_vision_json", spent)
        vp.ensure_case("case-4", "Test", "")
        result = vp.process_video_file(short_video, "cam", START, case_id="case-4")
        assert result["clips_described_by_vision"] == 0
        assert result["analysis_mode"] == "detection_only"
        assert "daily quota ran out" in result["note"]
        overview, digest, _ = _stored(scratch_db, "case-4")
        assert not any(c["described"] for c in overview["videos"][0]["clips"])
        assert "detector only" in digest.lower() or "not reviewed" in digest.lower()

    def test_without_a_vision_model_the_scan_still_produces_evidence(
        self, scratch_db, short_video, monkeypatch
    ):
        monkeypatch.setattr(vu, "is_available", lambda: False)
        monkeypatch.setattr(vp, "_embed", lambda texts: None)
        vp.ensure_case("case-5", "Test", "")
        result = vp.process_video_file(short_video, "cam", None, case_id="case-5")
        assert result["clips"] >= 1 and result["clips_described_by_vision"] == 0
        assert "not available" in result["note"]

    def test_an_uploaded_file_is_moved_into_the_video_folder(
        self, scratch_db, fake_models, short_video, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("VIDEO_DIR", str(tmp_path / "kept"))
        vp.ensure_case("case-6", "Test", "")
        result = vp.process_video_file(short_video, "cam", None, case_id="case-6",
                                       keep="move")
        kept = list((tmp_path / "kept").glob("*"))
        assert len(kept) == 1 and kept[0].stem == result["video_id"]
        assert not short_video.exists()

    def test_timebase_labels_follow_the_given_start(self):
        timebase = vs.Timebase.for_video(START, 60)
        assert timebase.label(15) == (START + timedelta(seconds=15)).strftime("%H:%M:%S")
