"""The project selects the model. Only a private, independently managed file holds keys."""
import io
import os
import sys
from contextlib import chdir, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from apps.cli import main
from apps.shared import ConfigError, Settings

_PROJECT = '[llm]\nprovider = "team"\nmodel = "demo"\n'
_PRIVATE = """\
[providers.other]
api = "openai-chat-completions"
api_base = "https://other.invalid/v1"
api_key = "unrelated"

[providers.team]
api = "openai-chat-completions"
api_base = "https://team.invalid/v1"
api_key = "private-test-key"
"""


class ProjectConfigTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(root))
        self.config = root / "agent.toml"
        self.private = root / "accounts.toml"
        self.config.write_text(_PROJECT, encoding="utf-8-sig")
        self.private.write_text(_PRIVATE, encoding="utf-8")
        self.env = {"AGENT_PROVIDERS_FILE": str(self.private), "AGENT_MAX_STEPS": "3"}

    def test_current_directory_config_uses_runtime_profiles_without_harness_settings(self):
        home = self.config.parent / "home"
        private = home / ".config" / "ai-agent-runtime-next" / "providers.toml"
        private.parent.mkdir(parents=True)
        self.private.rename(private)
        with patch.dict(os.environ, {"HOME": str(home), "USERPROFILE": str(home)}, clear=True):
            config = Settings.load()
            self.assertNotIn("LLM_API_KEY", os.environ)
        self.assertEqual((config.provider, config.model), ("team", "demo"))
        self.assertEqual(config.api_base, "https://team.invalid/v1")
        self.assertEqual(config.api_key, "private-test-key")
        self.assertNotIn("private-test-key", repr(config))
        self.assertNotIn("team.invalid", repr(config))

    def test_explicit_file_then_config_env_then_complete_llm_env_then_cwd_then_echo(self):
        alternate = self.config.with_name("alternate.toml")
        alternate.write_text(_PROJECT.replace('"team"', '"other"'), encoding="utf-8")
        env = dict(self.env, AGENT_CONFIG=str(alternate), LLM_MODEL="env", LLM_API_KEY="env-key",
                   LLM_API_BASE="https://env.invalid")
        self.assertEqual(Settings.load(self.config, env=env).api_key, "private-test-key")
        self.assertEqual(Settings.load(env=env).api_key, "unrelated")
        del env["AGENT_CONFIG"]
        settings = Settings.load(env=env)
        self.assertEqual(settings, Settings.from_env(env))
        self.assertEqual(settings.api_key, "env-key")
        self.assertEqual(settings.api_base, "https://env.invalid")
        self.assertEqual(Settings.load(env=self.env).max_steps, 3)
        self.config.unlink()
        self.assertEqual(Settings.load(env=self.env), Settings(max_steps=3))
        with self.assertRaises(ConfigError):
            Settings.load(self.config, env=env)

    def test_no_cross_source_key_or_endpoint_combinations(self):
        for key, value in (
            ("LLM_API_BASE", "https://external.invalid"), ("LLM_API_KEY", "wrong-key"),
            ("LLM_MODEL", "other-model"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Settings.load(env={**self.env, key: value})
        for extra in ('api_base="https://other.invalid"', 'api_key="key"', 'api="responses"'):
            self.config.write_text(_PROJECT + extra, encoding="utf-8")
            with self.subTest(extra=extra), self.assertRaises(ConfigError):
                Settings.load(env=self.env)

    def test_offline_never_opens_model_files_or_reads_incomplete_llm_credentials(self):
        env = dict(self.env, AGENT_CONFIG="missing.toml", LLM_API_KEY="unused")
        with patch.object(Path, "read_text", side_effect=AssertionError("unexpected read")):
            selected = Settings.load(self.config, env=env, offline=True)
            self.assertEqual(selected, Settings(max_steps=3))
            self.assertEqual(Settings.load(env=env, offline=True), Settings(max_steps=3))
            self.assertEqual(Settings.from_env({}), Settings())

    def test_invalid_profiles_never_fall_back_to_echo_or_expose_secret_values(self):
        for profile in (
            _PRIVATE.replace("team]", "absent]"), _PRIVATE.replace("openai-chat-completions", "x"),
            _PRIVATE.replace("https://team", "http://team"),
            _PRIVATE.replace("private-test-key", ""), _PRIVATE.replace("api_key", "apiKey"),
            _PRIVATE.replace('"private-test-key"', '"private-test-key'),
            _PRIVATE.replace("team.invalid", "team.invalid:private-test-key"),
        ):
            self.private.write_text(profile, encoding="utf-8")
            with self.assertRaises(ConfigError) as error:
                Settings.load(env=self.env)
            self.assertNotIn("private-test-key", str(error.exception))
            self.assertNotIn("team.invalid", str(error.exception))
        self.private.unlink()
        with self.assertRaisesRegex(ConfigError, "providers.toml"):
            Settings.load(env=self.env)

    def test_cli_reports_bad_explicit_config_before_starting_a_host(self):
        output = io.StringIO()
        with (
            patch.dict(os.environ, self.env, clear=True),
            patch.object(sys, "argv", ["agent-chat", "--config", "missing.toml", "question"]),
            patch("apps.cli.terminal.open_host") as open_host,
            redirect_stderr(output), self.assertRaises(SystemExit) as exit_status,
        ):
            main()
        self.assertEqual(exit_status.exception.code, 2)
        open_host.assert_not_called()
        self.assertIn("cannot read agent config", output.getvalue())
        self.assertNotIn("private-test-key", output.getvalue())
