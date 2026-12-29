"""Tests for the configuration and for what an installed copy contains."""

from __future__ import annotations

import tomllib
from pathlib import Path

from detective_ai import config
from detective_ai.config import Settings

ROOT = Path(__file__).resolve().parents[2]


class TestSettings:
    def test_a_blank_model_variable_falls_back_to_the_default(self, monkeypatch):
        # A deployment file that passes a variable through sets it to "".
        for name in ("AGENT_MODEL", "CRITIC_MODEL", "VERIFIER_MODEL", "VISION_MODEL",
                     "VIDEO_SUMMARY_MODEL", "GROQ_MODEL", "QA_MODEL"):
            monkeypatch.setenv(name, "  ")
        settings = Settings()
        assert settings.agent_model == "openai/gpt-oss-120b"
        assert settings.critic_model and settings.verifier_model and settings.vision_model
        assert settings.video_summary_model and settings.groq_model
        assert settings.qa_model == settings.agent_model

    def test_each_role_can_be_given_its_own_model(self, monkeypatch):
        monkeypatch.setenv("AGENT_MODEL", "some/agent")
        monkeypatch.setenv("CRITIC_MODEL", "some/critic")
        monkeypatch.delenv("QA_MODEL", raising=False)
        settings = Settings()
        assert (settings.agent_model, settings.critic_model) == ("some/agent", "some/critic")
        assert settings.qa_model == "some/agent"  # questions follow the agent model
        monkeypatch.setenv("QA_MODEL", "some/qa")
        assert Settings().qa_model == "some/qa"

    def test_the_critic_is_a_different_model_from_the_investigator_by_default(
        self, monkeypatch
    ):
        monkeypatch.delenv("AGENT_MODEL", raising=False)
        monkeypatch.delenv("CRITIC_MODEL", raising=False)
        settings = Settings()
        assert settings.critic_model != settings.agent_model

    def test_everything_the_app_writes_goes_under_the_data_directory(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.delenv("VIDEO_DIR", raising=False)
        monkeypatch.delenv("DATA_DIR", raising=False)
        settings = Settings()
        assert settings.data_dir == settings.project_root / "data"
        assert settings.video_dir == settings.project_root / "data" / "videos"

        monkeypatch.setenv("DATA_DIR", str(tmp_path / "volume"))
        assert settings.data_dir == tmp_path / "volume"
        assert settings.video_dir == tmp_path / "volume" / "videos"
        monkeypatch.setenv("VIDEO_DIR", str(tmp_path / "footage"))
        assert settings.video_dir == tmp_path / "footage"

    def test_the_sqlite_fallback_is_created_in_the_data_directory(
        self, monkeypatch, tmp_path
    ):
        from detective_ai.storage.database import DatabaseManager

        monkeypatch.setenv("DATA_DIR", str(tmp_path / "volume"))
        manager = DatabaseManager(f"sqlite:///{(tmp_path / 'x.db').as_posix()}")
        manager._switch_to_sqlite_fallback()
        assert manager.url == f"sqlite:///{(tmp_path / 'volume' / 'detective_ai.db').as_posix()}"
        assert (tmp_path / "volume").is_dir()
        manager._engine.dispose()

    def test_env_helper(self, monkeypatch):
        monkeypatch.delenv("DETECTIVE_TEST_VALUE", raising=False)
        assert config._env("DETECTIVE_TEST_VALUE", "fallback") == "fallback"
        monkeypatch.setenv("DETECTIVE_TEST_VALUE", " given ")
        assert config._env("DETECTIVE_TEST_VALUE", "fallback") == "given"


class TestDocumentedSettings:
    """`.env.example` is the list of what can be configured: it must name
    exactly the variables the configuration reads."""

    def test_the_template_and_the_configuration_agree(self):
        import re

        source = (ROOT / "src" / "detective_ai" / "config.py").read_text(encoding="utf-8")
        read = set(re.findall(r'(?:os\.getenv|_env)\(\s*"([A-Z0-9_]+)"', source))
        template = (ROOT / ".env.example").read_text(encoding="utf-8")
        documented = set(re.findall(r"^#?\s?([A-Z][A-Z0-9_]+)=", template, re.M))
        assert documented - read == set(), "documented, but nothing reads them"
        assert read - documented == set(), "read, but not documented"


class TestPackaging:
    """An installed copy (a container image, `pip install .`) only has what
    the package declares: the prompts and the detector model must be in it."""

    def _package_data(self) -> list[str]:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        return project["tool"]["setuptools"]["package-data"]["detective_ai"]

    def test_every_file_the_code_reads_at_run_time_is_packaged(self):
        package = ROOT / "src" / "detective_ai"
        packaged = {
            path.relative_to(package).as_posix()
            for pattern in self._package_data() for path in package.glob(pattern)
        }
        needed = {
            path.relative_to(package).as_posix()
            for path in package.rglob("*")
            if path.is_file() and path.suffix not in (".py", ".pyc")
            and "__pycache__" not in path.parts
        }
        assert needed, "expected prompts and a detector model in the package"
        assert needed <= packaged, f"not packaged: {sorted(needed - packaged)}"

    def test_the_prompts_every_agent_loads_exist(self):
        from detective_ai import qa
        from detective_ai.agents.common import load_prompt

        for name in ("shared", "investigator", "rebuttal", "critic", "reporter", "verifier"):
            assert load_prompt(name).strip(), name
        assert qa._load_prompt().strip()

    def test_the_versions_agree(self):
        from detective_ai.api.app import app

        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert project["project"]["version"] == app.version
