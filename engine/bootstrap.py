"""MMS+Praat エンジン（otocetera.mms.praat）のブートストラップ。

本体の標準ランタイム（manifest の ``{python}``）で起動され、同梱の
``python.zip``（torch / torchaudio / Parselmouth 入り埋め込み Python）を
初回だけ ``runtime/`` へ展開し、同梱モデル
``hub/checkpoints/model.pt.xz`` も初回だけ ``model.pt`` へ展開してから、
その Python で ``engine.py`` を子プロセス起動し、stdin / stdout を
行単位で素通し中継する。モデルは無損失圧縮（xz）で梱包されており、
展開後の ``model.pt`` は配布元のファイルとビット一致する
（サイズと SHA256 で検証する）。

展開済みの ``runtime/python.exe`` は導入時の検証（zip 内に実在する
ファイルしか ``command`` 先頭に書けない）を通らないため、この起動役が
必要になる（ENGINE_API.md §4.2）。標準ライブラリだけで書いてあり、
numpy にも依存しない。プロトコルの解釈はしない（中継のみ）。
ログと進捗は stderr へ出す。stdout はプロトコル専用。stderr の内容は
エンジンフォルダ内の ``engine.log`` にも残す（本体の画面には理由が
出ない失敗でも、あとから追えるように）。

本体の ready 待ち（180秒）は stderr の行出力で延びる。展開・torch の
import・モデル読み込みのどこで時間がかかっても打ち切られないよう、
子の最初の stdout 行（ready / error）が来るまで、定期的に stderr へ
ハートビート行を出す。
"""

from __future__ import annotations

import datetime
import hashlib
import json
import lzma
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from collections.abc import Callable
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
_RUNTIME_NAME = "runtime"
_ARCHIVE_NAME = "python.zip"
_EXE_NAME = "python.exe"
# 同梱モデルは hub/checkpoints/model.pt.xz（raw xz）で梱包され、
# 初回起動時に model.pt へ展開される。展開後のサイズと SHA256 は
# 配布元 model.pt の固定値で、ビルドスクリプト
# （scripts/build_mms_praat_engine.ps1）の $ModelSha256 と揃えること。
# モデルを更新するときは両方を更新する。
_MODEL_ARCHIVE = Path("hub") / "checkpoints" / "model.pt.xz"
_MODEL_FILE = Path("hub") / "checkpoints" / "model.pt"
_MODEL_SIZE = 1_262_047_414
_MODEL_SHA256 = "20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680"
# 展開ロックがこの秒数更新されなければ、持ち主は死んだものとして奪う。
_LOCK_STALE_SECONDS = 120.0
_LOCK_WAIT_SECONDS = 900.0
# stdin が閉じたあと、子が自分で終わるのを待つ猶予。
_CHILD_EXIT_GRACE_SECONDS = 10.0
# 起動中（ready 前）のハートビート間隔。本体の ready 待ち 180 秒より
# 十分短くする。
_HEARTBEAT_SECONDS = 10.0
_LOG_NAME = "engine.log"
# ログがこれを超えていたら起動時に切り捨てる（無限に太らせない）。
_LOG_MAX_BYTES = 5 * 1024 * 1024
_STARTED = time.monotonic()


class BootstrapError(Exception):
    """ランタイム・モデルを用意できない（同梱物の欠落・破損など）。"""


class _EngineLog:
    """エンジンフォルダ内の engine.log への追記。失敗しても起動は止めない。"""

    def __init__(self, root: Path) -> None:
        self._handle = None
        self._lock = threading.Lock()
        try:
            path = root / _LOG_NAME
            if path.is_file() and path.stat().st_size > _LOG_MAX_BYTES:
                path.unlink()
            self._handle = path.open("a", encoding="utf-8", errors="replace")
        except OSError:
            self._handle = None

    def write(self, text: str) -> None:
        if self._handle is None:
            return
        with self._lock:
            try:
                self._handle.write(text)
                self._handle.flush()
            except (OSError, ValueError):
                pass

    def write_bytes(self, data: bytes) -> None:
        self.write(data.decode("utf-8", errors="replace"))

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except (OSError, ValueError):
                pass
            self._handle = None


_LOG: _EngineLog | None = None


def _stamp() -> str:
    now = datetime.datetime.now().strftime("%H:%M:%S")
    return f"{now} +{time.monotonic() - _STARTED:.0f}s"


def _log(message: str) -> None:
    line = f"[otocetera.mms.praat] {_stamp()} {message}"
    print(line, file=sys.stderr, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")


def _log_traceback() -> None:
    text = traceback.format_exc()
    sys.stderr.write(text)
    sys.stderr.flush()
    if _LOG is not None:
        _LOG.write(text)


# 起動条件の記録に残す環境変数。単体実行では動くのに本体経由でだけ
# 起動が止まる、といった切り分けに使う。値そのものが要るものだけに絞る。
_DIAGNOSTIC_ENV = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "PYTHONUTF8",
    "TORCH_HOME",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "KMP_AFFINITY",
    "KMP_DUPLICATE_LIB_OK",
)


def _log_launch_conditions(root: Path) -> None:
    """起動条件を engine.log へ残す（本体経由と単体実行の差を見るため）。"""
    env = ", ".join(f"{name}={os.environ.get(name, '(未設定)')}" for name in _DIAGNOSTIC_ENV)
    _log(f"起動条件: python={sys.executable} argv={sys.argv} cwd={os.getcwd()} root={root}")
    _log(f"起動条件: env {env} PATH長={len(os.environ.get('PATH', ''))}")
    _log(f"起動条件: {_process_conditions()}")


def _process_conditions() -> str:
    """affinity・優先度・コンソール有無（本体経由と単体の差の記録）。"""
    parts = [f"pid={os.getpid()}", f"ppid={os.getppid()}"]
    if os.name != "nt":
        return " ".join(parts)
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        process = kernel32.GetCurrentProcess()
        affinity = ctypes.c_size_t(0)
        system = ctypes.c_size_t(0)
        if kernel32.GetProcessAffinityMask(
            process, ctypes.byref(affinity), ctypes.byref(system)
        ):
            parts.append(f"affinity={affinity.value:#x}/{system.value:#x}")
        parts.append(f"priority={kernel32.GetPriorityClass(process):#x}")
        parts.append(f"console={'あり' if kernel32.GetConsoleWindow() else 'なし'}")
    except Exception:
        parts.append("affinity等=取得失敗")
    return " ".join(parts)


def _child_creationflags() -> int:
    """子プロセスの creationflags。

    CREATE_DEFAULT_ERROR_MODE は、DLL 読み込み失敗などのシステム
    エラーダイアログを出さないためのもの。隠れたコンソールで
    ダイアログが出ると、誰にも押せずプロセスが無言で止まって見える。
    """
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
        subprocess, "CREATE_DEFAULT_ERROR_MODE", 0
    )


def _heartbeat(stop: threading.Event, interval: float = _HEARTBEAT_SECONDS) -> None:
    """ready（子の最初の stdout 行）まで定期的に stderr へ1行出す。

    本体の ready 待ちは stderr 出力で延びるので、展開・import・モデル
    読み込みのどこが長引いても 180 秒で打ち切られなくなる。
    """
    while not stop.wait(interval):
        _log("エンジンを起動しています")


def _extract(
    archive: Path,
    dest: Path,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    """zip を dest へ展開する。dest の外へ出るエントリは拒否する。"""
    root = dest.resolve()
    with zipfile.ZipFile(archive) as handle:
        infos = [info for info in handle.infolist() if info.filename.replace("\\", "/").strip("/")]
        total = sum(info.file_size for info in infos)
        done = 0
        for info in infos:
            name = info.filename.replace("\\", "/")
            if name.endswith("/"):
                continue
            parts = [part for part in name.split("/") if part]
            if not parts or any(part in {".", ".."} for part in parts):
                raise BootstrapError(f"不正なパスを含む zip です: {info.filename}")
            # 絶対パス・ドライブレター（C:...）は parts に残るのでここで弾く。
            if name.startswith("/") or (len(parts[0]) >= 2 and parts[0][1] == ":"):
                raise BootstrapError(f"不正なパスを含む zip です: {info.filename}")
            # シンボリックリンクのエントリは展開先の外を指し得るので拒否する。
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise BootstrapError(f"リンクを含む zip です: {info.filename}")
            target = root.joinpath(*parts).resolve()
            if root != target and root not in target.parents:
                raise BootstrapError(f"展開先の外へ出るパスです: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            done += info.file_size
            if on_progress is not None:
                on_progress(done, total)


class _ExtractLock:
    """展開の排他。ロックフォルダの作成が原子的なことを使う。

    展開中は touch() で更新時刻を進め、途中終了した持ち主のロックは
    _LOCK_STALE_SECONDS 経過後に奪えるようにする。
    """

    def __init__(self, root: Path) -> None:
        self._path = root / ".runtime-extract.lock"
        self._held = False

    def acquire(self) -> None:
        deadline = time.monotonic() + _LOCK_WAIT_SECONDS
        while True:
            try:
                self._path.mkdir()
            except FileExistsError:
                try:
                    age = time.time() - self._path.stat().st_mtime
                except OSError:
                    continue
                if age > _LOCK_STALE_SECONDS:
                    shutil.rmtree(self._path, ignore_errors=True)
                    continue
                if time.monotonic() > deadline:
                    raise BootstrapError("ランタイムの展開待ちが長すぎます。") from None
                time.sleep(0.5)
            else:
                self._held = True
                return

    def touch(self) -> None:
        if self._held:
            try:
                os.utime(self._path)
            except OSError:
                pass

    def release(self) -> None:
        if self._held:
            self._held = False
            shutil.rmtree(self._path, ignore_errors=True)


def prepare_runtime(root: Path) -> Path:
    """python.zip を runtime/ へ展開し、python.exe を返す。

    展開済みなら再利用する。展開は一時フォルダへ行い、完成してから
    rename するので、途中終了で壊れた runtime/ が残らない。
    """
    root = root.resolve()
    runtime = root / _RUNTIME_NAME
    exe = runtime / _EXE_NAME
    if exe.is_file():
        return exe
    archive = root / _ARCHIVE_NAME
    if not archive.is_file():
        raise BootstrapError("同梱ランタイム（python.zip）が見つかりません。エンジンを再導入してください。")

    lock = _ExtractLock(root)
    lock.acquire()
    tmp: Path | None = None
    try:
        # ロック待ちのあいだに他プロセスが展開を終えているかもしれない。
        if exe.is_file():
            return exe
        tmp = Path(tempfile.mkdtemp(prefix=".runtime-tmp-", dir=root))
        last_report = 0.0

        def on_progress(done: int, total: int) -> None:
            nonlocal last_report
            lock.touch()
            now = time.monotonic()
            if total > 0 and (now - last_report >= 2.0 or done >= total):
                last_report = now
                _log(f"ランタイムを展開しています（{done * 100 // total}%）")

        _log("ランタイムを展開しています（初回のみ）")
        try:
            _extract(archive, tmp, on_progress)
        except BootstrapError:
            raise
        except Exception as error:
            raise BootstrapError(
                "同梱ランタイム（python.zip）を展開できませんでした。エンジンを再導入してください。"
            ) from error
        if not (tmp / _EXE_NAME).is_file():
            raise BootstrapError("同梱ランタイムの形が想定と違います。エンジンを再導入してください。")

        if runtime.exists():
            # python.exe の無い壊れた runtime/ が残っている場合。退避してから
            # 置き換え、失敗したら戻す。
            aside = Path(tempfile.mkdtemp(prefix=".runtime-old-", dir=root))
            aside.rmdir()
            os.replace(runtime, aside)
            try:
                os.replace(tmp, runtime)
            except OSError:
                os.replace(aside, runtime)
                raise
            tmp = None
            shutil.rmtree(aside, ignore_errors=True)
        else:
            os.replace(tmp, runtime)
            tmp = None
        _log("ランタイムの展開が終わりました")
        return exe
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        lock.release()


def prepare_model(root: Path) -> Path:
    """model.pt.xz を model.pt へ展開し、そのパスを返す。

    展開済み（正しいサイズの model.pt がある）なら再利用し、毎回の
    SHA256 計算はしない。展開は一時ファイルへ行い、サイズと
    SHA256 が固定値と一致してから rename するので、途中終了や
    破損で壊れた model.pt が残らない。
    """
    root = root.resolve()
    model = root / _MODEL_FILE
    if model.is_file() and model.stat().st_size == _MODEL_SIZE:
        return model
    archive = root / _MODEL_ARCHIVE
    if not archive.is_file():
        raise BootstrapError(
            "同梱モデル（hub/checkpoints/model.pt.xz）が見つかりません。"
            "エンジンを再導入してください。"
        )

    lock = _ExtractLock(root)
    lock.acquire()
    tmp: Path | None = None
    try:
        # ロック待ちのあいだに他プロセスが展開を終えているかもしれない。
        if model.is_file() and model.stat().st_size == _MODEL_SIZE:
            return model
        model.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=".model-tmp-", dir=model.parent, delete=False
        )
        tmp = Path(handle.name)
        digest = hashlib.sha256()
        done = 0
        last_report = 0.0
        _log("モデルを展開しています（初回のみ）")
        try:
            with handle, lzma.open(archive, "rb") as src:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    done += len(chunk)
                    if done > _MODEL_SIZE:
                        raise ValueError("expanded model is larger than expected")
                    handle.write(chunk)
                    digest.update(chunk)
                    lock.touch()
                    now = time.monotonic()
                    if now - last_report >= 2.0:
                        last_report = now
                        _log(f"モデルを展開しています（{done * 100 // _MODEL_SIZE}%）")
        except Exception as error:
            raise BootstrapError(
                "同梱モデル（model.pt.xz）を展開できませんでした。"
                "エンジンを再導入してください。"
            ) from error
        if done != _MODEL_SIZE or digest.hexdigest() != _MODEL_SHA256:
            raise BootstrapError(
                "同梱モデルの検証に失敗しました（サイズまたは SHA256 が"
                "想定と違います）。エンジンを再導入してください。"
            )
        os.replace(tmp, model)
        tmp = None
        _log("モデルの展開が終わりました")
        return model
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        lock.release()


def _child_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    # 本体は PYTHONPATH を渡さない。エンジンフォルダ内のモジュール
    # （precision 等のフラット配置）を同梱 Python から読めるよう、
    # ここでエンジンフォルダだけを指す。
    env["PYTHONPATH"] = str(root)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["TQDM_DISABLE"] = "1"
    # numpy 同梱 OpenBLAS のスレッドプール初期化が、本体経由
    # （コンソール無し・パイプ）でだけ import 中に止まる実機事例への対策。
    # OpenBLAS を1スレッドに固定し、affinity 割当も切る。numpy 側の
    # BLAS 演算はこのエンジンではほぼ使わないため性能影響は小さい。
    # OMP_NUM_THREADS は torch の推論並列にも効くので触らない。
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["GOTO_NUM_THREADS"] = "1"
    env["OPENBLAS_MAIN_FREE"] = "1"
    # libgfortran 初期化が開いたままの stdin パイプで止まる事例への
    # 保険。正は engine.py が初期化中だけ fd 0 を devnull へ
    # 切り替えること。
    env["GFORTRAN_UNBUFFERED_PRECONNECTED"] = "1"
    # モデルはエンジンフォルダ内の hub/checkpoints/model.pt を読む。
    env["TORCH_HOME"] = str(root)
    return env


def _pump(src, dst, close_dst: bool = False, tee: _EngineLog | None = None, on_first=None) -> None:
    """行単位で素通しする。close_dst のときは src の EOF で dst を閉じる。

    tee があれば中継した行をログにも残す。on_first は最初の行で1回呼ぶ。
    """
    first = True
    try:
        for line in src:
            if first:
                first = False
                if on_first is not None:
                    on_first()
            dst.write(line)
            dst.flush()
            if tee is not None:
                tee.write_bytes(line if isinstance(line, bytes) else line.encode("utf-8", "replace"))
    except (OSError, ValueError):
        pass
    finally:
        if close_dst:
            try:
                dst.close()
            except (OSError, ValueError):
                pass


def relay(proc: subprocess.Popen, stdin, stdout, stderr, on_first_stdout=None, log: _EngineLog | None = None) -> int:
    """子プロセスと stdin / stdout / stderr を中継し、終了コードを返す。

    - 本体が stdin を閉じたら子の stdin も閉じ、猶予内に終わらなければ
      子を終了させる（キャンセル・本体終了の伝播）。
    - 子が先に終わったら、本体の stdin が開いたままでもすぐ戻る。
    """
    stdin_done = threading.Event()

    def pump_stdin() -> None:
        _pump(stdin, proc.stdin, close_dst=True)
        stdin_done.set()

    out_threads = [
        threading.Thread(
            target=_pump, args=(proc.stdout, stdout), kwargs={"on_first": on_first_stdout}, daemon=True
        ),
        threading.Thread(target=_pump, args=(proc.stderr, stderr), kwargs={"tee": log}, daemon=True),
    ]
    threading.Thread(target=pump_stdin, daemon=True).start()
    for thread in out_threads:
        thread.start()

    def finish(code: int) -> int:
        # 子の最後の出力（result / error 行）を取りこぼさないよう、
        # stdout / stderr の中継が EOF まで終わるのを待つ。本体の
        # shutdown 待ち（5秒）に収まるよう、合計で打ち切る。
        deadline = time.monotonic() + 2.0
        for thread in out_threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return code

    while True:
        try:
            return finish(proc.wait(timeout=0.2))
        except subprocess.TimeoutExpired:
            pass
        if stdin_done.is_set():
            try:
                return finish(proc.wait(timeout=_CHILD_EXIT_GRACE_SECONDS))
            except subprocess.TimeoutExpired:
                _log("エンジンが終了しないため止めます")
                proc.terminate()
                try:
                    return finish(proc.wait(timeout=5))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    return finish(proc.wait())


def _fail(message: str) -> int:
    """起動失敗を failed として本体へ伝え、終了する。"""
    _log(message)
    payload = {"type": "error", "kind": "failed", "message": message}
    try:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except (OSError, ValueError):
        pass
    return 1


def main(root: Path = ENGINE_DIR) -> int:
    global _LOG
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    _LOG = _EngineLog(root)
    _log("エンジンを起動します")
    _log_launch_conditions(root)
    # ready（子の最初の stdout 行）が来るまでハートビートを出す。
    # 展開待ち・import・モデル読み込みの無音区間で ready 待ち 180 秒に
    # 引っかからないため。
    ready_seen = threading.Event()
    threading.Thread(target=_heartbeat, args=(ready_seen,), daemon=True).start()
    try:
        return _run(root, ready_seen)
    finally:
        ready_seen.set()
        if _LOG is not None:
            _LOG.close()
            _LOG = None


def _run(root: Path, ready_seen: threading.Event) -> int:
    try:
        exe = prepare_runtime(root)
        prepare_model(root)
    except BootstrapError as error:
        return _fail(str(error))
    except Exception:
        _log_traceback()
        return _fail("エンジンを起動できませんでした。エンジンを再導入してください。")

    try:
        proc = subprocess.Popen(
            [str(exe), "-X", "utf8", str(root / "engine.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(root),
            env=_child_env(root),
            creationflags=_child_creationflags(),
        )
    except OSError:
        _log_traceback()
        return _fail("エンジンを起動できませんでした。エンジンを再導入してください。")
    _log(f"エンジン本体を起動しました（モデル読み込み中、pid={proc.pid}）")

    # 本体に止められたとき、子（torch 側）だけ残らないようにする。
    # TerminateProcess のような強制終了は捕まえられないので、
    # その場合は stdin EOF の伝播（relay）が頼りになる。
    def stop_child(signum, _frame) -> None:
        if proc.poll() is None:
            proc.terminate()
        raise SystemExit(128 + signum)

    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, stop_child)
            except (OSError, ValueError):
                pass

    code = relay(
        proc,
        sys.stdin.buffer,
        sys.stdout.buffer,
        sys.stderr.buffer,
        on_first_stdout=ready_seen.set,
        log=_LOG,
    )
    _log(f"エンジンが終了しました（終了コード {code}）")
    return code


if __name__ == "__main__":
    sys.exit(main())
