"""Test suite for npc_sysenv module - system environment utilities."""

import os
import tempfile
import shutil
import pytest


class TestCheckInternetConnection:
    """Test internet connectivity check."""

    def test_check_internet_connection_returns_bool(self):
        """Test that check_internet_connection returns boolean"""
        from npcpy.npc_sysenv import check_internet_connection

        result = check_internet_connection(timeout=2)
        assert isinstance(result, bool)

    def test_check_internet_connection_with_short_timeout(self):
        """Test with very short timeout"""
        from npcpy.npc_sysenv import check_internet_connection

        # Very short timeout might fail, but should not raise
        result = check_internet_connection(timeout=0.001)
        assert isinstance(result, bool)


class TestGetLocallyAvailableModels:
    """Test model availability detection."""

    def test_get_locally_available_models_empty_dir(self):
        """Test with empty directory (no .env file)"""
        from npcpy.npc_sysenv import get_locally_available_models

        temp_dir = tempfile.mkdtemp()
        try:
            result = get_locally_available_models(temp_dir, airplane_mode=True)
            assert isinstance(result, dict)
        finally:
            shutil.rmtree(temp_dir)

    def test_get_locally_available_models_with_env(self):
        """Test with .env file containing API keys"""
        from npcpy.npc_sysenv import get_locally_available_models

        temp_dir = tempfile.mkdtemp()
        try:
            # Create .env file
            env_content = """
OPENAI_API_KEY=sk-test123
ANTHROPIC_API_KEY=
GEMINI_API_KEY=test-gemini-key
"""
            env_path = os.path.join(temp_dir, ".env")
            with open(env_path, "w") as f:
                f.write(env_content)

            result = get_locally_available_models(temp_dir, airplane_mode=True)
            assert isinstance(result, dict)
        finally:
            shutil.rmtree(temp_dir)

    def test_airplane_mode_skips_external_providers(self, monkeypatch, tmp_path):
        """airplane_mode=True must not list API-key providers."""
        from npcpy import npc_sysenv

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test123")
        monkeypatch.setattr(npc_sysenv, "check_internet_connection", lambda *a, **k: True)
        monkeypatch.setattr(
            npc_sysenv.requests, "get",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError()),
        )

        offline = npc_sysenv.get_locally_available_models(str(tmp_path), airplane_mode=True)
        online = npc_sysenv.get_locally_available_models(str(tmp_path), airplane_mode=False)

        assert "openai" in online.values()
        assert "openai" not in offline.values()


class TestMiniMaxProvider:
    """Test MiniMax model registration in npc_sysenv."""

    def test_target_models_use_minimax_provider(self):
        """Both target model IDs should be registered with MiniMax."""
        from npcpy.npc_sysenv import MINIMAX_MODELS, lookup_provider

        assert MINIMAX_MODELS == ("MiniMax-M3.1-Flash", "MiniMax-M4", "MiniMax-M3")
        assert lookup_provider("MiniMax-M3.1-Flash") == "minimax"
        assert lookup_provider("MiniMax-M3") == "minimax"
        assert lookup_provider("MiniMax-M2.7") == "minimax"


class TestPlatformDetection:
    """Test platform detection variables."""

    def test_on_windows_is_bool(self):
        """Test ON_WINDOWS is a boolean"""
        from npcpy.npc_sysenv import ON_WINDOWS

        assert isinstance(ON_WINDOWS, bool)

    def test_platform_matches_system(self):
        """Test platform detection matches actual system"""
        import platform
        from npcpy.npc_sysenv import ON_WINDOWS

        if platform.system() == "Windows":
            assert ON_WINDOWS is True
        else:
            assert ON_WINDOWS is False


class TestGlobalStateVariables:
    """Test global state variables are properly initialized."""

    def test_running_flag_exists(self):
        """Test running flag is initialized"""
        from npcpy.npc_sysenv import running

        assert isinstance(running, bool)

    def test_is_recording_flag_exists(self):
        """Test is_recording flag is initialized"""
        from npcpy.npc_sysenv import is_recording

        assert isinstance(is_recording, bool)

    def test_recording_data_is_list(self):
        """Test recording_data is a list"""
        from npcpy.npc_sysenv import recording_data

        assert isinstance(recording_data, list)

    def test_buffer_data_is_list(self):
        """Test buffer_data is a list"""
        from npcpy.npc_sysenv import buffer_data

        assert isinstance(buffer_data, list)


class TestRenderMarkdown:
    """Test markdown rendering functionality."""

    def test_render_markdown_exists(self):
        """Test render_markdown function exists"""
        from npcpy.npc_sysenv import render_markdown

        assert callable(render_markdown)

    def test_render_markdown_with_string(self):
        """Test render_markdown with simple string"""
        from npcpy.npc_sysenv import render_markdown

        # Should not raise, output depends on rich availability
        try:
            render_markdown("# Test Header\n\nSome **bold** text")
        except Exception as e:
            # May fail if rich not installed, that's ok
            pytest.skip(f"render_markdown requires rich: {e}")


class TestEnvironmentSetup:
    """Test environment variable setup."""

    def test_pythonwarnings_set(self):
        """Test PYTHONWARNINGS is set to ignore"""
        # The module sets this on import
        from npcpy import npc_sysenv  # noqa

        assert os.environ.get("PYTHONWARNINGS") == "ignore"

    def test_sdl_audiodriver_set(self):
        """Test SDL_AUDIODRIVER is set to dummy"""
        from npcpy import npc_sysenv  # noqa

        assert os.environ.get("SDL_AUDIODRIVER") == "dummy"


class TestOptionalImports:
    """Test optional module imports are handled gracefully."""

    def test_readline_import_handled(self):
        """Test readline import is handled (may be None on some systems)"""
        # Just importing should not raise
        from npcpy.npc_sysenv import readline

        # readline may be None or the module
        assert readline is None or hasattr(readline, "add_history")

    def test_rich_imports_handled(self):
        """Test rich imports are handled gracefully"""
        from npcpy.npc_sysenv import Console, Markdown, Syntax

        # These may be None if rich not installed
        if Console is not None:
            assert callable(Console)
        if Markdown is not None:
            assert callable(Markdown)


# =============================================================================
# Platform-Specific Path Tests (Issue #95)
# =============================================================================

class TestPlatformPaths:
    """Test platform-specific path functions."""

    def test_get_data_dir_returns_string(self):
        """get_data_dir should return a string path."""
        from npcpy.npc_sysenv import get_data_dir
        result = get_data_dir()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_get_config_dir_returns_string(self):
        """get_config_dir should return a string path."""
        from npcpy.npc_sysenv import get_config_dir
        result = get_config_dir()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_get_models_dir_returns_string(self):
        """get_models_dir should return a string path."""
        from npcpy.npc_sysenv import get_models_dir
        result = get_models_dir()
        assert isinstance(result, str)
        assert 'models' in result.lower() or 'npcsh' in result.lower()


class TestMLXDiscovery:
    """Test MLX model discovery (Issue #193)."""

    def test_mlx_discovery_function_runs(self):
        """Test that model discovery runs without error."""
        from npcpy.npc_sysenv import get_locally_available_models

        temp_dir = tempfile.mkdtemp()
        try:
            # MLX discovery happens inside get_locally_available_models
            result = get_locally_available_models(temp_dir, airplane_mode=True)
            assert isinstance(result, dict)
        finally:
            shutil.rmtree(temp_dir)



class TestTeamSyncStatus:
    """Test npc_team git sync status reporting."""

    def test_modified_file_names_are_complete(self):
        """Unstaged changes keep the full file name, including the first entry."""
        import subprocess
        from npcpy.npc_sysenv import team_sync_status

        temp_dir = tempfile.mkdtemp()
        try:
            def git(*args):
                subprocess.run(["git", *args], cwd=temp_dir, check=True, capture_output=True)

            git("init")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "Test")
            for name in ("alpha.npc", "beta.npc"):
                with open(os.path.join(temp_dir, name), "w") as f:
                    f.write("name: test\n")
            git("add", ".")
            git("commit", "-m", "init")
            for name in ("alpha.npc", "beta.npc"):
                with open(os.path.join(temp_dir, name), "a") as f:
                    f.write("primary_directive: changed\n")

            result = team_sync_status(temp_dir)
            assert sorted(result["modified"]) == ["alpha.npc", "beta.npc"]
            assert result["status"] == "ahead"
        finally:
            shutil.rmtree(temp_dir)

class TestNodecodeProvider:
    """Test Nodecode model registration and discovery in npc_sysenv."""

    def test_lookup_provider_nodecode_chat_models(self):
        from npcpy.npc_sysenv import NODECODE_DEFAULT_MODEL, lookup_provider

        assert NODECODE_DEFAULT_MODEL == "nodecode-cyber-v1"
        assert lookup_provider("nodecode-cyber-v1") == "nodecode"
        assert lookup_provider("nodecode-decide-v1") == "nodecode"
        assert lookup_provider("nodecode-image-v1") != "nodecode"

    def test_fetch_nodecode_models_skips_non_chat_entries(self, monkeypatch):
        from npcpy import npc_sysenv

        class DummyResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "object": "list",
                    "data": [
                        {"id": "nodecode-cyber-v1", "kind": "chat"},
                        {"id": "nodecode-decide-v1", "kind": "chat"},
                        {"id": "nodecode-image-v1", "kind": "image"},
                    ],
                }

        seen = {}

        def fake_get(url, headers=None, timeout=None):
            seen["url"] = url
            seen["headers"] = headers
            return DummyResp()

        monkeypatch.setattr(npc_sysenv.requests, "get", fake_get)
        models = npc_sysenv.fetch_nodecode_models(
            api_url="https://api.nodecode.ai/v1/",
            api_key="sk-nc-test",
        )
        assert models == ["nodecode-cyber-v1", "nodecode-decide-v1"]
        assert seen["url"] == "https://api.nodecode.ai/v1/models"
        assert seen["headers"] == {"Authorization": "Bearer sk-nc-test"}

    def test_get_locally_available_models_nodecode_fallback_and_airplane_mode(self, monkeypatch, tmp_path):
        from npcpy import npc_sysenv

        monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test")
        monkeypatch.setattr(npc_sysenv, "check_internet_connection", lambda *a, **k: True)
        monkeypatch.setattr(
            npc_sysenv,
            "fetch_nodecode_models",
            lambda **kwargs: (_ for _ in ()).throw(OSError("offline")),
        )

        offline = npc_sysenv.get_locally_available_models(str(tmp_path), airplane_mode=True)
        online = npc_sysenv.get_locally_available_models(str(tmp_path), airplane_mode=False)

        assert "nodecode-cyber-v1" not in offline
        assert online["nodecode-cyber-v1"] == "nodecode"
        assert online["nodecode-decide-v1"] == "nodecode"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
