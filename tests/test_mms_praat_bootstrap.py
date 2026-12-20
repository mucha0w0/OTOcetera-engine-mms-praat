"""MMS+Praat エンジン（engine/）の入口テスト。

torch・モデル・実 WAV が無い環境でも通る範囲だけを見る:
manifest の形、入口プロトコルの往復（偽の解析部）、ブートストラップの
展開（zip-slip 拒否・再利用・失敗時の後始末）と中継。
実モデルでの等価性は tests/test_mms_praat_equivalence.py が見る。
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import lzma
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "engine"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ENGINE_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bootstrap = _load("bootstrap")
engine = _load("engine")


def _run_serve(lines: list[dict]) -> tuple[int, list[dict]]:
    stdin = io.StringIO("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    stdout = io.StringIO()
    code = engine._serve(stdin=stdin, stdout=stdout)
    return code, [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]


class ManifestTest(unittest.TestCase):
    def test_manifest(self) -> None:
        manifest = json.loads((ENGINE_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["id"], "otocetera.mms.praat")
        self.assertEqual(manifest["title"], "MMS+Praat式エンジン")
        self.assertEqual(manifest["version"], "1.1.0")
        self.assertEqual(manifest["kind"], "engine")
        self.assertEqual(manifest["apiVersion"], 1)
        self.assertEqual(manifest["command"], ["{python}", "bootstrap.py"])
        self.assertNotIn("script", manifest)
        self.assertTrue((ENGINE_DIR / "bootstrap.py").is_file())
        self.assertTrue((ENGINE_DIR / "engine.py").is_file())


class ProtocolTest(unittest.TestCase):
    def test_hello_analyze_reject_result_shutdown(self) -> None:
        calls: list[tuple[str, float, list[dict]]] = []

        def fake_segment(path: str, duration: float, tokens: list[dict]) -> list[dict]:
            calls.append((path, duration, tokens))
            if path.endswith("bad.wav"):
                raise engine.Reject("音声を読み込めませんでした。")
            engine.progress(0.5, "分けています")
            return [{"start": 0.0, "end": duration, "label": "a", "token": "あ"}]

        with (
            mock.patch.object(engine, "_initialize", return_value=None),
            mock.patch.object(engine, "segment", side_effect=fake_segment),
        ):
            code, messages = _run_serve(
                [
                    {"type": "hello", "apiVersion": 1},
                    {"type": "analyze", "id": 1, "path": "bad.wav", "duration": 1.0, "tokens": []},
                    {
                        "type": "analyze",
                        "id": 2,
                        "path": "ok.wav",
                        "duration": 1.5,
                        "tokens": [{"kind": "V", "text": "あ", "consonant": None, "vowel": "a"}],
                    },
                    {"type": "shutdown"},
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(messages[0], {"type": "ready", "apiVersion": 1})
        self.assertEqual(messages[1]["type"], "error")
        self.assertEqual(messages[1]["kind"], "reject")
        self.assertEqual(messages[1]["id"], 1)
        # reject のあともプロセスは生きて次のファイルへ進む。
        self.assertEqual(messages[2]["type"], "progress")
        self.assertEqual(messages[2]["id"], 2)
        self.assertEqual(messages[3]["type"], "result")
        self.assertEqual(messages[3]["id"], 2)
        self.assertEqual(messages[3]["spans"][0]["label"], "a")
        self.assertEqual(len(calls), 2)

    def test_hello_initialize_failure_is_failed(self) -> None:
        with mock.patch.object(
            engine,
            "_initialize",
            side_effect=engine.Failed("モデルが見つかりません。エンジンを再導入してください。"),
        ):
            code, messages = _run_serve([{"type": "hello", "apiVersion": 1}])
        self.assertEqual(code, 1)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["type"], "error")
        self.assertEqual(messages[0]["kind"], "failed")
        self.assertIn("再導入", messages[0]["message"])

    def test_analyze_failed_stops(self) -> None:
        with (
            mock.patch.object(engine, "_initialize", return_value=None),
            mock.patch.object(engine, "segment", side_effect=engine.Failed("モデルが見つかりません。")),
        ):
            code, messages = _run_serve(
                [
                    {"type": "hello", "apiVersion": 1},
                    {"type": "analyze", "id": 1, "path": "a.wav", "duration": 1.0, "tokens": []},
                ]
            )
        self.assertEqual(code, 1)
        self.assertEqual(messages[-1]["kind"], "failed")

    def test_hello_wrong_api_version(self) -> None:
        code, messages = _run_serve([{"type": "hello", "apiVersion": 2}])
        self.assertEqual(code, 1)
        self.assertEqual(messages[0]["kind"], "failed")


def _make_zip(path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as handle:
        for name, data in entries.items():
            handle.writestr(name, data)


class PrepareRuntimeTest(unittest.TestCase):
    def test_extract_and_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_zip(root / "python.zip", {"python.exe": b"exe", "Lib/site-packages/x.py": b"x"})
            exe = bootstrap.prepare_runtime(root)
            # Windows では短いパス名（RUNNER~1 等）と長いパス名が混ざるため正規化して比べる。
            self.assertEqual(exe.resolve(), (root / "runtime" / "python.exe").resolve())
            self.assertEqual((root / "runtime" / "Lib" / "site-packages" / "x.py").read_bytes(), b"x")
            # 展開済みは再利用する（python.zip を消しても通る）。
            (root / "python.zip").unlink()
            self.assertEqual(bootstrap.prepare_runtime(root).resolve(), exe.resolve())
            # 一時フォルダやロックが残っていない。
            self.assertEqual([p.name for p in root.iterdir() if p.name.startswith(".runtime")], [])

    def test_missing_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(bootstrap.BootstrapError):
                bootstrap.prepare_runtime(Path(tmp))

    def test_lzma_archive_extracts(self) -> None:
        # python.zip は ZIP_LZMA で梱包される。zipfile 展開で読めること。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(
                root / "python.zip", "w", compression=zipfile.ZIP_LZMA
            ) as handle:
                handle.writestr("python.exe", b"exe")
                handle.writestr("Lib/site-packages/x.py", b"x" * 10000)
            exe = bootstrap.prepare_runtime(root)
            self.assertTrue(exe.is_file())
            self.assertEqual(
                (root / "runtime" / "Lib" / "site-packages" / "x.py").read_bytes(),
                b"x" * 10000,
            )

    def test_zip_slip_rejected(self) -> None:
        for name in ("../evil.txt", "a/../../evil.txt", "/abs.txt", "C:/evil.txt"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_zip(root / "python.zip", {"python.exe": b"exe", name: b"evil"})
                with self.assertRaises(bootstrap.BootstrapError):
                    bootstrap.prepare_runtime(root)
                self.assertFalse((root / "runtime").exists())
                self.assertFalse((root.parent / "evil.txt").exists())
                self.assertEqual([p.name for p in root.iterdir() if p.name.startswith(".runtime")], [])

    def test_symlink_entry_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / "python.zip", "w") as handle:
                handle.writestr("python.exe", b"exe")
                info = zipfile.ZipInfo("link")
                info.external_attr = 0o120777 << 16
                handle.writestr(info, "/etc/passwd")
            with self.assertRaises(bootstrap.BootstrapError):
                bootstrap.prepare_runtime(root)
            self.assertFalse((root / "runtime").exists())

    def test_broken_runtime_is_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runtime").mkdir()
            (root / "runtime" / "stale.txt").write_text("stale", encoding="utf-8")
            _make_zip(root / "python.zip", {"python.exe": b"exe"})
            exe = bootstrap.prepare_runtime(root)
            self.assertTrue(exe.is_file())
            self.assertFalse((root / "runtime" / "stale.txt").exists())

    def test_archive_without_exe_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_zip(root / "python.zip", {"readme.txt": b"x"})
            with self.assertRaises(bootstrap.BootstrapError):
                bootstrap.prepare_runtime(root)
            self.assertFalse((root / "runtime").exists())
            self.assertEqual([p.name for p in root.iterdir() if p.name.startswith(".runtime")], [])


def _make_model_archive(root: Path, payload: bytes) -> Path:
    checkpoints = root / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    archive = checkpoints / "model.pt.xz"
    archive.write_bytes(lzma.compress(payload, preset=6))
    return archive


class PrepareModelTest(unittest.TestCase):
    def _patched(self, payload: bytes):
        return (
            mock.patch.object(bootstrap, "_MODEL_SIZE", len(payload)),
            mock.patch.object(
                bootstrap, "_MODEL_SHA256", hashlib.sha256(payload).hexdigest()
            ),
        )

    def test_extract_and_reuse(self) -> None:
        payload = b"fake-model-weights" * 1000
        size_patch, sha_patch = self._patched(payload)
        with tempfile.TemporaryDirectory() as tmp, size_patch, sha_patch:
            root = Path(tmp)
            archive = _make_model_archive(root, payload)
            model = bootstrap.prepare_model(root)
            self.assertEqual(model.resolve(), (root / "hub" / "checkpoints" / "model.pt").resolve())
            self.assertEqual(model.read_bytes(), payload)
            self.assertEqual(
                hashlib.sha256(model.read_bytes()).hexdigest(),
                hashlib.sha256(payload).hexdigest(),
            )
            # 展開済みは再利用する（model.pt.xz を消しても通る）。
            archive.unlink()
            self.assertEqual(bootstrap.prepare_model(root).resolve(), model.resolve())
            # 一時ファイルやロックが残っていない。
            checkpoints = root / "hub" / "checkpoints"
            self.assertEqual([p.name for p in checkpoints.iterdir() if p.name.startswith(".model")], [])
            self.assertEqual([p.name for p in root.iterdir() if p.name.startswith(".runtime")], [])

    def test_wrong_size_model_is_replaced(self) -> None:
        payload = b"new-model" * 100
        size_patch, sha_patch = self._patched(payload)
        with tempfile.TemporaryDirectory() as tmp, size_patch, sha_patch:
            root = Path(tmp)
            _make_model_archive(root, payload)
            checkpoints = root / "hub" / "checkpoints"
            (checkpoints / "model.pt").write_bytes(b"old")
            model = bootstrap.prepare_model(root)
            self.assertEqual(model.read_bytes(), payload)

    def test_sha_mismatch_fails_cleanly(self) -> None:
        payload = b"fake-model-weights" * 100
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(bootstrap, "_MODEL_SIZE", len(payload)),
            mock.patch.object(bootstrap, "_MODEL_SHA256", "0" * 64),
        ):
            root = Path(tmp)
            _make_model_archive(root, payload)
            with self.assertRaises(bootstrap.BootstrapError):
                bootstrap.prepare_model(root)
            checkpoints = root / "hub" / "checkpoints"
            self.assertFalse((checkpoints / "model.pt").exists())
            self.assertEqual([p.name for p in checkpoints.iterdir() if p.name.startswith(".model")], [])

    def test_missing_archive_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(bootstrap.BootstrapError):
                bootstrap.prepare_model(Path(tmp))

    def test_broken_archive_fails_cleanly(self) -> None:
        payload = b"fake-model-weights" * 100
        size_patch, sha_patch = self._patched(payload)
        with tempfile.TemporaryDirectory() as tmp, size_patch, sha_patch:
            root = Path(tmp)
            checkpoints = root / "hub" / "checkpoints"
            checkpoints.mkdir(parents=True)
            (checkpoints / "model.pt.xz").write_bytes(b"not xz at all")
            with self.assertRaises(bootstrap.BootstrapError):
                bootstrap.prepare_model(root)
            self.assertFalse((checkpoints / "model.pt").exists())
            self.assertEqual([p.name for p in checkpoints.iterdir() if p.name.startswith(".model")], [])


class EofWatcherTest(unittest.TestCase):
    def test_exits_only_while_analyzing(self) -> None:
        exits: list[int] = []
        eof = threading.Event()
        engine._analyzing.clear()
        watcher = threading.Thread(target=engine._eof_watcher, args=(eof, exits.append))
        watcher.start()
        eof.set()
        watcher.join(timeout=5)
        self.assertEqual(exits, [])  # 解析中でない EOF は通常終了

        eof = threading.Event()
        engine._analyzing.set()
        try:
            watcher = threading.Thread(target=engine._eof_watcher, args=(eof, exits.append))
            watcher.start()
            eof.set()
            watcher.join(timeout=5)
        finally:
            engine._analyzing.clear()
        self.assertEqual(exits, [1])  # 解析中の EOF（bootstrap 死亡）は自ら終わる


class RelayTest(unittest.TestCase):
    def _spawn(self, code: str) -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def test_relay_round_trip_and_stdin_eof(self) -> None:
        proc = self._spawn(
            "import sys\n"
            "for line in sys.stdin:\n"
            "    sys.stdout.write('echo:' + line)\n"
            "    sys.stdout.flush()\n"
            "    sys.stderr.write('log\\n')\n"
            "    sys.stderr.flush()\n"
        )
        stdout = io.BytesIO()
        stderr = io.BytesIO()
        code = bootstrap.relay(proc, io.BytesIO(b"hello\nworld\n"), stdout, stderr)
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().replace(b"\r\n", b"\n"), b"echo:hello\necho:world\n")
        self.assertEqual(stderr.getvalue().replace(b"\r\n", b"\n"), b"log\nlog\n")

    def test_relay_child_exits_first(self) -> None:
        proc = self._spawn("import sys; sys.stdout.write('bye\\n'); sys.stdout.flush()")

        class BlockingStdin(io.RawIOBase):
            def readable(self) -> bool:
                return True

            def readline(self, size: int = -1) -> bytes:  # noqa: ARG002
                # 本体の stdin が開いたままの状態を模す。daemon スレッド
                # なのでテスト終了を妨げない。

                time.sleep(30)
                return b""

        stdout = io.BytesIO()
        code = bootstrap.relay(proc, BlockingStdin(), stdout, io.BytesIO())
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().replace(b"\r\n", b"\n"), b"bye\n")


class HeartbeatLogTest(unittest.TestCase):
    def test_heartbeat_emits_until_stopped(self) -> None:
        stop = threading.Event()
        lines: list[str] = []
        with mock.patch.object(bootstrap, "_log", side_effect=lines.append):
            thread = threading.Thread(target=bootstrap._heartbeat, args=(stop, 0.05))
            thread.start()
            time.sleep(0.22)
            stop.set()
            thread.join(timeout=5)
        self.assertGreaterEqual(len(lines), 2)
        count = len(lines)
        time.sleep(0.12)
        self.assertEqual(len(lines), count)  # 止めたら増えない

    def test_engine_log_appends_and_truncates_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = bootstrap._EngineLog(root)
            log.write("first\n")
            log.write_bytes(b"second\n")
            log.close()
            self.assertEqual((root / "engine.log").read_text(encoding="utf-8"), "first\nsecond\n")
            # 上限を超えていたら起動時に切り捨てる。
            with mock.patch.object(bootstrap, "_LOG_MAX_BYTES", 4):
                log = bootstrap._EngineLog(root)
                log.write("new\n")
                log.close()
            self.assertEqual((root / "engine.log").read_text(encoding="utf-8"), "new\n")

    def test_child_creationflags_suppress_error_dialogs(self) -> None:
        flags = bootstrap._child_creationflags()
        # Windows では隠れたコンソールでエラーダイアログを出さない。
        self.assertEqual(
            flags,
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_DEFAULT_ERROR_MODE", 0),
        )

    def test_child_env_pins_openblas_single_thread(self) -> None:
        # 本体経由で numpy import 中に止まる事例への対策。OpenBLAS は
        # 1スレッド固定、torch 推論に効く OMP_NUM_THREADS は触らない。
        with mock.patch.dict("os.environ", {"OPENBLAS_NUM_THREADS": "8", "OMP_NUM_THREADS": "4"}):
            env = bootstrap._child_env(ENGINE_DIR)
        self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")
        self.assertEqual(env["GOTO_NUM_THREADS"], "1")
        self.assertEqual(env["OPENBLAS_MAIN_FREE"], "1")
        self.assertEqual(env["GFORTRAN_UNBUFFERED_PRECONNECTED"], "1")
        self.assertEqual(env["OMP_NUM_THREADS"], "4")

    def test_stdin_devnull_swaps_and_restores_fd0(self) -> None:
        # 初期化中だけ fd 0 が devnull（読むと即 EOF）になり、
        # 終わったら元の fd へ戻ること。
        import os

        before = os.fstat(0)
        with engine._stdin_devnull(True):
            self.assertEqual(os.read(0, 1), b"")
        after = os.fstat(0)
        self.assertEqual((before.st_dev, before.st_ino), (after.st_dev, after.st_ino))

    def test_stdin_devnull_disabled_is_noop(self) -> None:
        with engine._stdin_devnull(False):
            pass

    def test_launch_conditions_logged(self) -> None:
        lines: list[str] = []
        with mock.patch.object(bootstrap, "_log", side_effect=lines.append):
            bootstrap._log_launch_conditions(ENGINE_DIR)
        joined = "\n".join(lines)
        self.assertIn("起動条件: python=", joined)
        self.assertIn("TORCH_HOME=", joined)

    def test_relay_first_stdout_and_stderr_tee(self) -> None:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.stderr.write('boot log\\n'); sys.stderr.flush();"
                    " sys.stdout.write('ready\\n'); sys.stdout.flush()"
                ),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        first = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            log = bootstrap._EngineLog(Path(tmp))
            code = bootstrap.relay(
                proc, io.BytesIO(b""), io.BytesIO(), io.BytesIO(), on_first_stdout=first.set, log=log
            )
            log.close()
            self.assertEqual(code, 0)
            self.assertTrue(first.is_set())  # ready 行でハートビートを止められる
            self.assertIn("boot log", (Path(tmp) / "engine.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
