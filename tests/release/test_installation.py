"""Release checks that do not require the installed models, CUDA or a desktop."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from app import config
from app.chat import pmm
from scripts import doctor, install_assets


def checksum(contents):
    return {"sha256": sha256(contents).hexdigest(), "size": len(contents)}


class Configuration(TestCase):
    def test_model_and_voice_can_change_in_settings(self):
        original = config.SETTINGS_PATH.read_text()
        current = config.load_settings()
        with TemporaryDirectory() as directory:
            changed = Path(directory) / "settings.toml"
            changed.write_text(original.replace(current["ollama"]["model"], "phi4-mini:3.8b-q4_K_M", 1)
                               .replace(current["voice"]["voice"], "af_heart", 1))
            loaded = config.load_settings(changed)
            self.assertEqual(loaded["ollama"]["model"], "phi4-mini:3.8b-q4_K_M")
            self.assertEqual(loaded["voice"]["voice"], "af_heart")

    def test_error_names_mistyped_field(self):
        with TemporaryDirectory() as directory:
            changed = Path(directory) / "settings.toml"
            changed.write_text(config.SETTINGS_PATH.read_text().replace(
                "sampling_steps = 10", 'sampling_steps = "ten"'))
            with self.assertRaisesRegex(ValueError, r"\[animation\]\.sampling_steps"):
                config.load_settings(changed)

    def test_gemini_optional_settings_are_validated(self):
        with TemporaryDirectory() as directory:
            changed = Path(directory) / "settings.toml"
            source = config.SETTINGS_PATH.read_text()
            changed.write_text(source.replace('# top_p = 0.95', 'top_p = 1.1'))
            with self.assertRaisesRegex(ValueError, r"\[gemini\]\.top_p"):
                config.load_settings(changed)


class Assets(TestCase):
    def test_complete_verified_partial_is_promoted_without_network(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "weight"
            partial = target.with_suffix(".part")
            partial.write_bytes(b"complete")
            with patch.object(install_assets.subprocess, "run") as run:
                install_assets.download(target, checksum(b"complete"))
                run.assert_not_called()
            self.assertEqual(target.read_bytes(), b"complete")
            self.assertFalse(partial.exists())
            self.assertFalse(install_assets.matches(target, checksum(b"corrupt!")))

    def test_archive_install_checks_members_and_executable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "audio-v0.9.7.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                data = b"server"
                member = tarfile.TarInfo("./audiocpp_server")
                member.size = len(data)
                stream.addfile(member, BytesIO(data))
            lock = {**checksum(archive.read_bytes()),
                    "files": [{"path": "audiocpp_server", **checksum(data)}]}
            output = root / "runtime"
            with patch.multiple(install_assets, CACHE=root, AUDIO_DIR=output):
                install_assets.install_audio(lock)
                server = output / "audiocpp_server"
                self.assertEqual(server.read_bytes(), data)
                self.assertTrue(server.stat().st_mode & 0o100)
                server.chmod(0o644)
                install_assets.install_audio(lock)
                self.assertTrue(server.stat().st_mode & 0o100)
                lock["files"][0]["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                    install_assets.install_audio(lock)
                self.assertEqual(server.read_bytes(), data)


class Providers(TestCase):
    def test_model_check_names_unreachable_ollama_and_missing_model(self):
        with patch.object(doctor, "model_target", return_value=("http://localhost:11434", "example:1")):
            with patch.object(doctor, "urlopen", side_effect=OSError("offline")):
                with self.assertRaisesRegex(ValueError, "Start Ollama"):
                    doctor.model_ready()
            with patch.object(doctor, "urlopen", return_value=BytesIO(b'{"models": []}')):
                with self.assertRaisesRegex(ValueError, "ollama pull example:1"):
                    doctor.model_ready()

    def test_pmm_passes_input_and_uses_visible_reply(self):
        with TemporaryDirectory() as directory, patch.dict(pmm.os.environ, {
            "PMM_DB": str(Path(directory) / "ledger.db"),
            "PMM_MODEL": "openai:test-model",
            "PYTHONPATH": "/external/pmm",
        }, clear=True):
            provider = {"assistant": "Visible reply", "raw_assistant": "Reasoning",
                        "generation_status": "complete", "event_range": [1, 2]}
            with patch.object(pmm.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, json.dumps(provider), "",
            )) as run:
                self.assertEqual(pmm.managed_reply("User's own wording"), "Visible reply")
                self.assertEqual(run.call_args.kwargs["cwd"], config.ROOT)
                self.assertEqual(run.call_args.kwargs["input"], "User's own wording")
                self.assertNotIn("PYTHONPATH", run.call_args.kwargs["env"])
                self.assertIn("--spoken", run.call_args.args[0])
