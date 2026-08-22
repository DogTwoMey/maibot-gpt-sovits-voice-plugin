"""短期语音产物暂存、追踪和回收测试。"""

from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from itertools import count
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional

import json
import os

import pytest


@dataclass
class FakeClock:
    """可显式推进的 epoch 秒时钟。"""

    value: float = 1_700_000_000.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _sequential_ids() -> Callable[[], str]:
    """返回满足文件名约束的确定性产物 ID 工厂。"""

    sequence = count(1)
    return lambda: f"{next(sequence):032x}"


@pytest.fixture
def artifacts_module(plugin_module: ModuleType) -> ModuleType:
    """按 Runner 使用的临时包名导入产物模块。"""

    return import_module(f"{plugin_module.__name__}.voice_artifacts")


def _trace(artifacts_module: ModuleType, *, transport: str = "voiceurl", text_chars: int = 12) -> Any:
    """构造不携带原始回复文本的完整追踪上下文。"""

    return artifacts_module.ArtifactTrace(
        stream_id="qq-private-test-user",
        message_id="message-1",
        turn_id="turn-1",
        source="replyer",
        config_epoch=3,
        text_chars=text_chars,
        selected_profile="happy",
        resolved_profile="neutral",
        scene="speech",
        transport=transport,
        sox_enabled=True,
    )


def _store(
    artifacts_module: ModuleType,
    root_dir: Path,
    *,
    clock: FakeClock,
    retention_seconds: float = 60.0,
    max_artifacts: int = 20,
    max_total_bytes: int = 1_000_000,
    event_log_max_bytes: int = 100_000,
    napcat_protection_seconds: float = 10.0,
) -> Any:
    """以确定性时间和 ID 创建真实文件系统存储。"""

    return artifacts_module.VoiceArtifactStore(
        root_dir=root_dir,
        retention_seconds=retention_seconds,
        max_artifacts=max_artifacts,
        max_total_bytes=max_total_bytes,
        event_log_max_bytes=event_log_max_bytes,
        napcat_protection_seconds=napcat_protection_seconds,
        clock=clock,
        id_factory=_sequential_ids(),
    )


def _metadata(artifact: Any) -> Dict[str, Any]:
    """读取调用方可见的 sidecar 提交标记。"""

    return json.loads(artifact.metadata_path.read_text(encoding="utf-8"))


def _event_rows(root_dir: Path) -> List[Dict[str, Any]]:
    """读取当前及轮转后的全部完整 JSONL 事件。"""

    event_paths = sorted(root_dir.glob("events.jsonl*"))
    rows: List[Dict[str, Any]] = []
    for event_path in event_paths:
        for line in event_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def test_stage_commits_flat_wav_and_sidecar_with_matching_hash(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """暂存完成时只暴露一组完整同名文件，sidecar 与 WAV 身份一致。"""

    clock = FakeClock()
    store = _store(artifacts_module, tmp_path, clock=clock)
    wav_bytes = b"RIFF" + bytes(range(64))

    artifact = store.stage(wav_bytes, _trace(artifacts_module))
    metadata = _metadata(artifact)
    snapshot = store.maintain()

    expected_hash = sha256(wav_bytes).hexdigest()
    assert artifact.path == tmp_path / f"{artifact.id}.wav"
    assert artifact.metadata_path == tmp_path / f"{artifact.id}.json"
    assert artifact.path.read_bytes() == wav_bytes
    assert artifact.hash == expected_hash
    assert artifact.bytes == len(wav_bytes)
    assert artifact.file_uri == artifact.path.resolve().as_uri()
    assert artifact.path.stem == artifact.metadata_path.stem
    assert metadata["artifact_id"] == artifact.id
    assert metadata["send_outcome"] == "staged"
    assert metadata["audio"]["sha256"] == expected_hash
    assert metadata["audio"]["bytes"] == len(wav_bytes)
    assert snapshot.total_bytes == artifact.path.stat().st_size + artifact.metadata_path.stat().st_size
    staged_event = next(row for row in _event_rows(tmp_path) if row["event"] == "staged")
    assert staged_event["wav_path"] == str(artifact.path)
    assert staged_event["metadata_path"] == str(artifact.metadata_path)
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob("*.partial"))


def test_stage_rolls_back_wav_when_sidecar_commit_fails(
    artifacts_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON 提交标记无法原子发布时，本次 WAV 和 partial 均不得对外残留。"""

    clock = FakeClock()
    store = _store(artifacts_module, tmp_path, clock=clock)
    real_replace = artifacts_module.os.replace

    def fail_sidecar_replace(source: Any, destination: Any) -> None:
        if Path(destination).suffix == ".json":
            raise OSError("sidecar commit failed")
        real_replace(source, destination)

    monkeypatch.setattr(artifacts_module.os, "replace", fail_sidecar_replace)

    with pytest.raises(artifacts_module.VoiceArtifactError):
        store.stage(b"RIFF" + b"\x0c" * 64, _trace(artifacts_module))

    assert not list(tmp_path.glob("*.wav"))
    assert not list(tmp_path.glob("*.json"))
    assert not list(tmp_path.glob("*.partial"))


def test_sidecar_and_event_log_never_store_original_text(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """追踪信息只保存字符数和渲染上下文，不落回复、用户输入或决策原文。"""

    secret_text = "绝不能写入磁盘的原始回复-6f4b8f"
    clock = FakeClock()
    store = _store(artifacts_module, tmp_path, clock=clock)

    artifact = store.stage(
        b"RIFF" + b"\x01" * 64,
        _trace(artifacts_module, text_chars=len(secret_text)),
    )
    metadata = _metadata(artifact)
    serialized_trace = json.dumps(metadata["trace"], ensure_ascii=False, sort_keys=True)
    serialized_events = "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in _event_rows(tmp_path))

    assert metadata["trace"] == {
        "stream_id": "qq-private-test-user",
        "message_id": "message-1",
        "turn_id": "turn-1",
        "source": "replyer",
        "config_epoch": 3,
        "text_chars": len(secret_text),
        "selected_profile": "happy",
        "resolved_profile": "neutral",
        "scene": "speech",
        "transport": "voiceurl",
        "sox_enabled": True,
    }
    assert secret_text not in serialized_trace
    assert secret_text not in serialized_events
    assert secret_text not in artifact.path.name
    assert not {"text", "user_text", "decision_text", "reason"}.intersection(metadata["trace"])


@pytest.mark.parametrize(
    ("status", "error"),
    [
        ("sent", None),
        ("failed", "NapCat unavailable"),
        ("interrupted", "插件卸载时投递结果未知"),
        ("cancelled", None),
        ("skipped_stale", None),
    ],
)
def test_record_outcome_preserves_audio_identity_and_appends_trace_event(
    artifacts_module: ModuleType,
    tmp_path: Path,
    status: str,
    error: Optional[str],
) -> None:
    """发送终态只原子更新 sidecar 和事件，不改动已经合成的 WAV。"""

    clock = FakeClock()
    store = _store(artifacts_module, tmp_path, clock=clock)
    wav_bytes = b"RIFF" + b"\x02" * 80
    artifact = store.stage(wav_bytes, _trace(artifacts_module))
    initial_hash = artifact.hash
    clock.advance(2.0)

    store.record_outcome(artifact, status, error=error)
    metadata = _metadata(artifact)
    serialized_metadata = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
    matching_events = [row for row in _event_rows(tmp_path) if row.get("artifact_id") == artifact.id]

    assert metadata["send_outcome"] == status
    assert metadata["audio"]["sha256"] == initial_hash
    assert sha256(artifact.path.read_bytes()).hexdigest() == initial_hash
    assert any(status in json.dumps(row, ensure_ascii=False) for row in matching_events)
    if error is not None:
        assert error in serialized_metadata


def test_record_outcome_replace_failure_keeps_readable_staged_sidecar(
    artifacts_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """终态原子替换失败时不能留下半写 JSON，也不能伪造已记录的发送结果。"""

    clock = FakeClock()
    store = _store(artifacts_module, tmp_path, clock=clock)
    artifact = store.stage(b"RIFF" + b"\x0d" * 64, _trace(artifacts_module))
    real_replace = artifacts_module.os.replace
    failed_once = False

    def fail_first_sidecar_replace(source: Any, destination: Any) -> None:
        nonlocal failed_once
        if Path(destination) == artifact.metadata_path and not failed_once:
            failed_once = True
            raise OSError("outcome commit failed")
        real_replace(source, destination)

    monkeypatch.setattr(artifacts_module.os, "replace", fail_first_sidecar_replace)

    with pytest.raises(artifacts_module.VoiceArtifactError):
        store.record_outcome(artifact, "sent")

    metadata = _metadata(artifact)
    assert metadata["send_outcome"] == "staged"
    assert artifact.path.is_file()
    assert not list(tmp_path.glob("*.partial"))


def test_startup_recovery_marks_unfinished_staged_artifact_interrupted(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """新进程无法确认旧 staged 产物是否已送达，必须记录 interrupted 而非明确失败。"""

    clock = FakeClock()
    first_store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1_000.0,
        napcat_protection_seconds=30.0,
    )
    artifact = first_store.stage(b"RIFF" + b"\x2f" * 64, _trace(artifacts_module))

    recovered_store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1_000.0,
        napcat_protection_seconds=30.0,
    )
    recovered_store.maintain()

    metadata = _metadata(artifact)
    assert metadata["send_outcome"] == "interrupted"
    assert metadata["recovered"] is True
    assert metadata["error"] == "进程重启前未记录投递终态"


def test_record_outcome_event_failure_keeps_committed_sent_sidecar(
    artifacts_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QQ 结果 sidecar 已提交后，JSONL 故障不能把不可回滚的成功发送改回 staged。"""

    clock = FakeClock()
    store = _store(artifacts_module, tmp_path, clock=clock)
    artifact = store.stage(b"RIFF" + b"\x17" * 64, _trace(artifacts_module))

    def fail_event(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise OSError("event log unavailable")

    monkeypatch.setattr(store, "_emit_event", fail_event)

    committed = store.record_outcome(artifact, "sent")

    assert committed.outcome == "sent"
    assert _metadata(artifact)["send_outcome"] == "sent"
    assert artifact.path.is_file()


def test_record_outcome_does_not_extend_retention(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """保留期以首次暂存时间计算，晚到的发送结果不能让文件无限续期。"""

    clock = FakeClock()
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=10.0,
        napcat_protection_seconds=0.0,
    )
    artifact = store.stage(b"RIFF" + b"\x03" * 64, _trace(artifacts_module))
    clock.advance(9.0)
    store.record_outcome(artifact, "sent")
    clock.advance(2.0)

    snapshot = store.maintain()

    assert snapshot.count == 0
    assert not artifact.path.exists()
    assert not artifact.metadata_path.exists()


def test_maintain_allows_protected_overflow_until_reader_window_closes(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """voiceurl 文件受保护时允许短暂超配额，窗口结束后再淘汰最旧 pair。"""

    clock = FakeClock()
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1_000.0,
        max_artifacts=1,
        napcat_protection_seconds=10.0,
    )
    first = store.stage(b"RIFF" + b"\x04" * 64, _trace(artifacts_module))
    store.record_outcome(first, "sent")
    clock.advance(1.0)

    second = store.stage(b"RIFF" + b"\x05" * 64, _trace(artifacts_module))
    store.record_outcome(second, "sent")
    protected_snapshot = store.maintain()
    clock.advance(10.0)
    trimmed_snapshot = store.maintain()

    assert protected_snapshot.count == 2
    assert protected_snapshot.protected_count == 2
    assert not first.path.exists()
    assert second.path.exists()
    assert trimmed_snapshot.count == 1
    assert {artifact.id for artifact in trimmed_snapshot.artifacts} == {second.id}


def test_maintain_never_evicts_staged_artifacts_still_owned_by_the_sender(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """发送尚未写入终态时，即使 retention 和配额已过也必须保留活动 WAV。"""

    clock = FakeClock()
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1.0,
        max_artifacts=1,
        napcat_protection_seconds=0.0,
    )
    first = store.stage(
        b"RIFF" + b"\x15" * 64,
        _trace(artifacts_module, transport="base64"),
    )
    clock.advance(2.0)
    second = store.stage(
        b"RIFF" + b"\x16" * 64,
        _trace(artifacts_module, transport="base64"),
    )

    snapshot = store.maintain()

    assert snapshot.count == 2
    assert snapshot.protected_count == 2
    assert first.path.is_file()
    assert second.path.is_file()


def test_maintain_enforces_max_artifacts_by_oldest_creation_time(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """数量超限时删除最旧的已完成 pair，而不是最近更新过状态的 pair。"""

    clock = FakeClock()
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1_000.0,
        max_artifacts=2,
        napcat_protection_seconds=0.0,
    )
    first = store.stage(b"RIFF" + b"\x06" * 64, _trace(artifacts_module))
    clock.advance(1.0)
    second = store.stage(b"RIFF" + b"\x07" * 64, _trace(artifacts_module))
    clock.advance(1.0)
    store.record_outcome(first, "sent")
    third = store.stage(b"RIFF" + b"\x08" * 64, _trace(artifacts_module))

    snapshot = store.maintain()

    assert snapshot.count == 2
    assert {artifact.id for artifact in snapshot.artifacts} == {second.id, third.id}
    assert not first.path.exists()
    assert not first.metadata_path.exists()


def test_maintain_skips_locked_oldest_and_evicts_other_candidates(
    artifacts_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows 锁住最旧 WAV 时继续回收其他候选，避免单文件造成配额头阻塞。"""

    clock = FakeClock()
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1_000.0,
        max_artifacts=10,
        napcat_protection_seconds=0.0,
    )
    artifacts = []
    for marker in (b"\x18", b"\x19", b"\x1a"):
        artifact = store.stage(b"RIFF" + marker * 64, _trace(artifacts_module, transport="base64"))
        store.record_outcome(artifact, "sent")
        artifacts.append(artifact)
        clock.advance(1.0)
    store.reconfigure(max_artifacts=1)
    real_delete = store._delete_record

    def keep_locked_oldest(record: Any, event: str) -> bool:
        if record.artifact.id == artifacts[0].id:
            return False
        return real_delete(record, event)

    monkeypatch.setattr(store, "_delete_record", keep_locked_oldest)

    snapshot = store.maintain()

    assert snapshot.count == 1
    assert snapshot.artifacts[0].id == artifacts[0].id
    assert artifacts[0].path.is_file()
    assert not artifacts[1].path.exists()
    assert not artifacts[2].path.exists()


def test_stage_rejects_new_artifact_when_all_evictable_files_are_locked(
    artifacts_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """配额只能因保护 lease 暂时超限；实际可删文件全部删除失败时拒绝继续增长。"""

    clock = FakeClock()
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1_000.0,
        max_artifacts=1,
        napcat_protection_seconds=0.0,
    )
    first = store.stage(b"RIFF" + b"\x1b" * 64, _trace(artifacts_module, transport="base64"))
    store.record_outcome(first, "sent")
    monkeypatch.setattr(store, "_delete_record", lambda record, event: False)

    with pytest.raises(artifacts_module.VoiceArtifactCapacityError, match="无法删除足够"):
        store.stage(b"RIFF" + b"\x1c" * 64, _trace(artifacts_module, transport="base64"))

    assert store.snapshot().count == 1
    assert first.path.is_file()


def test_maintain_enforces_total_pair_bytes_by_oldest_creation_time(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """WAV 与 sidecar 总量超限时持续淘汰最旧 pair，事件日志不计入该预算。"""

    clock = FakeClock()
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1_000.0,
        max_artifacts=10,
        max_total_bytes=25_000,
        napcat_protection_seconds=0.0,
    )
    first = store.stage(b"RIFF" + b"\x09" * 20_000, _trace(artifacts_module))
    store.record_outcome(first, "sent")
    clock.advance(1.0)
    second = store.stage(b"RIFF" + b"\x0a" * 20_000, _trace(artifacts_module))

    snapshot = store.maintain()

    assert snapshot.count == 1
    assert {artifact.id for artifact in snapshot.artifacts} == {second.id}
    assert snapshot.total_bytes <= 25_000
    assert not first.path.exists()
    assert not first.metadata_path.exists()


def test_maintain_cleans_expired_pairs_and_startup_orphans_but_preserves_unrelated_files(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """重启恢复会清理过期 pair、临时文件和孤儿半包，但不碰非产物文件。"""

    clock = FakeClock()
    first_store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=10.0,
        napcat_protection_seconds=5.0,
    )
    expired = first_store.stage(b"RIFF" + b"\x0b" * 64, _trace(artifacts_module))
    orphan_wav = tmp_path / f"{'f' * 32}.wav"
    orphan_json = tmp_path / f"{'e' * 32}.json"
    abandoned_temp = tmp_path / f"{'d' * 32}.wav.partial"
    orphan_wav.write_bytes(b"RIFF-orphan")
    orphan_json.write_text("{}", encoding="utf-8")
    abandoned_temp.write_bytes(b"partial")
    for abandoned_path in (orphan_wav, orphan_json, abandoned_temp):
        os.utime(abandoned_path, (clock.value, clock.value))
    unrelated = tmp_path / "keep.txt"
    unrelated.write_text("用户文件", encoding="utf-8")
    clock.advance(31.0)

    recovered_store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=10.0,
        napcat_protection_seconds=5.0,
    )
    snapshot = recovered_store.maintain()

    assert snapshot.count == 0
    assert not expired.path.exists()
    assert not expired.metadata_path.exists()
    assert not orphan_wav.exists()
    assert not orphan_json.exists()
    assert not abandoned_temp.exists()
    assert unrelated.read_text(encoding="utf-8") == "用户文件"


def test_event_log_rotates_on_complete_json_lines_and_keeps_newest_event(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """事件日志达到上限后轮转为 .1，主文件和归档均不能留下截断 JSON。"""

    clock = FakeClock()
    max_log_bytes = 4_096
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        retention_seconds=1_000.0,
        max_artifacts=100,
        max_total_bytes=10_000_000,
        event_log_max_bytes=max_log_bytes,
        napcat_protection_seconds=0.0,
    )
    newest = None
    for index in range(20):
        newest = store.stage(
            b"RIFF" + bytes([index]) * 64,
            _trace(artifacts_module, text_chars=index + 1),
        )
        store.record_outcome(newest, "sent")
        clock.advance(1.0)
    assert newest is not None

    store.maintain()
    event_paths = sorted(tmp_path.glob("events.jsonl*"))
    rows = _event_rows(tmp_path)
    primary_lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()

    assert event_paths
    assert (tmp_path / "events.jsonl.1").is_file()
    assert all(event_path.stat().st_size <= max_log_bytes for event_path in event_paths)
    assert all(json.loads(line) for line in primary_lines if line.strip())
    assert any(row.get("artifact_id") == newest.id and "sent" in json.dumps(row) for row in rows)


def test_maintain_trims_existing_archive_after_event_log_limit_is_lowered(
    artifacts_module: ModuleType,
    tmp_path: Path,
) -> None:
    """热更新降低日志上限时，即使主日志很小，也要同步裁剪旧 `.1` 归档。"""

    clock = FakeClock()
    store = _store(
        artifacts_module,
        tmp_path,
        clock=clock,
        event_log_max_bytes=4_096,
    )
    tmp_path.mkdir(parents=True, exist_ok=True)
    archive_path = tmp_path / "events.jsonl.1"
    archive_path.write_text(
        "".join(json.dumps({"event": "old", "index": index, "padding": "x" * 80}) + "\n" for index in range(30)),
        encoding="utf-8",
    )
    (tmp_path / "events.jsonl").write_text('{"event":"new"}\n', encoding="utf-8")
    assert archive_path.stat().st_size > 512

    store.reconfigure(event_log_max_bytes=512)
    store.maintain()

    assert archive_path.stat().st_size <= 512
    assert all(json.loads(line) for line in archive_path.read_text(encoding="utf-8").splitlines())
