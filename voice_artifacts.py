"""轻量短期 WAV 产物暂存与 TTL 配额清理（无全文件重写的事务日志膨胀）。"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple, Union

import json
import logging
import threading
import time
import uuid


SendOutcome = Literal["sent", "failed", "interrupted", "cancelled", "skipped_stale"]
_STAGED_OUTCOME = "staged"
_FINAL_OUTCOMES: Set[str] = {"sent", "failed", "interrupted", "cancelled", "skipped_stale"}
_LOGGER = logging.getLogger(__name__)


class VoiceArtifactError(RuntimeError):
    """产物暂存或清理失败。"""


class VoiceArtifactCapacityError(VoiceArtifactError):
    """受保护产物占满配额。"""


class VoiceArtifactNotFoundError(VoiceArtifactError):
    """目标产物不存在。"""


class VoiceArtifactStateError(VoiceArtifactError):
    """发送结果不合法或终态冲突。"""


@dataclass(frozen=True, slots=True)
class ArtifactTrace:
    """不含聊天正文的合成追踪摘要。"""

    stream_id: str
    message_id: str
    turn_id: str
    source: str
    config_epoch: int
    text_chars: int
    selected_profile: str
    resolved_profile: str
    scene: str
    transport: Literal["voiceurl", "base64"]
    sox_enabled: bool
    rendering: Optional[Dict[str, Any]] = None


@dataclass(frozen=True, slots=True)
class VoiceArtifact:
    """已落盘的短期 WAV 产物记录。"""

    id: str
    path: Path
    metadata_path: Path
    hash: str
    bytes: int
    created_at: float
    expires_at: float
    outcome: str
    file_uri: str


@dataclass(frozen=True, slots=True)
class ArtifactSnapshot:
    """暂存目录配额与状态快照。"""

    root_dir: Path
    artifacts: Tuple[VoiceArtifact, ...]
    total_bytes: int
    protected_count: int
    orphan_count: int
    partial_count: int
    oldest_created_at: Optional[float]
    next_expiry_at: Optional[float]
    retention_seconds: float
    max_artifacts: int
    max_total_bytes: int
    event_log_max_bytes: int
    napcat_protection_seconds: float

    @property
    def count(self) -> int:
        return len(self.artifacts)


def _uuid_hex() -> str:
    return uuid.uuid4().hex


class VoiceArtifactStore:
    """线程安全的短期 WAV 缓存仓，负责原子写入、终态记录与配额淘汰。"""

    def __init__(
        self,
        root_dir: Union[str, Path],
        retention_seconds: float = 900.0,
        max_artifacts: int = 100,
        max_total_bytes: int = 536_870_912,
        event_log_max_bytes: int = 2_097_152,
        napcat_protection_seconds: float = 180.0,
        clock: Callable[[], float] = time.time,
        id_factory: Callable[[], str] = _uuid_hex,
        logger: Optional[Any] = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.retention_seconds = max(0.0, float(retention_seconds))
        self.max_artifacts = max(1, int(max_artifacts))
        self.max_total_bytes = max(1024, int(max_total_bytes))
        self.event_log_max_bytes = max(4096, int(event_log_max_bytes))
        self.napcat_protection_seconds = max(0.0, float(napcat_protection_seconds))
        self._clock = clock
        self._id_factory = id_factory
        self._logger = logger or _LOGGER
        self._lock = threading.RLock()

    def reconfigure(
        self,
        *,
        retention_seconds: float,
        max_artifacts: int,
        max_total_bytes: int,
        event_log_max_bytes: int = 2_097_152,
        napcat_protection_seconds: float = 180.0,
    ) -> None:
        with self._lock:
            self.retention_seconds = max(0.0, float(retention_seconds))
            self.max_artifacts = max(1, int(max_artifacts))
            self.max_total_bytes = max(1024, int(max_total_bytes))
            self.event_log_max_bytes = max(4096, int(event_log_max_bytes))
            self.napcat_protection_seconds = max(0.0, float(napcat_protection_seconds))
            self._maintain_locked(self._clock())

    def stage(self, wav_bytes: bytes, trace: ArtifactTrace) -> VoiceArtifact:
        """原子写入 WAV 与 JSON 元数据，并在超配额时淘汰最旧的可回收产物。"""
        if not wav_bytes:
            raise VoiceArtifactError("wav_bytes 不能为空")
        if len(wav_bytes) > self.max_total_bytes:
            raise VoiceArtifactCapacityError("单条 WAV 超过产物仓总配额上限")

        audio_hash = sha256(wav_bytes).hexdigest()
        with self._lock:
            now = self._clock()
            self.root_dir.mkdir(parents=True, exist_ok=True)
            self._maintain_locked(now, incoming_bytes=len(wav_bytes))

            artifact_id = self._id_factory()
            wav_path = self.root_dir / f"{artifact_id}.wav"
            meta_path = self.root_dir / f"{artifact_id}.json"
            tmp_wav = self.root_dir / f".{artifact_id}.wav.tmp"
            tmp_meta = self.root_dir / f".{artifact_id}.json.tmp"
            expires_at = now + self.retention_seconds
            meta = {
                "id": artifact_id,
                "sha256": audio_hash,
                "bytes": len(wav_bytes),
                "created_at": now,
                "expires_at": expires_at,
                "protected_until": now + max(60.0, self.napcat_protection_seconds),
                "outcome": _STAGED_OUTCOME,
                "error": "",
                "trace": asdict(trace),
            }
            try:
                tmp_wav.write_bytes(wav_bytes)
                tmp_wav.replace(wav_path)
                tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                tmp_meta.replace(meta_path)
            except OSError as exc:
                for p in (tmp_wav, tmp_meta, wav_path, meta_path):
                    p.unlink(missing_ok=True)
                raise VoiceArtifactError(f"写入语音暂存产物失败: {exc}") from exc

            return VoiceArtifact(
                id=artifact_id,
                path=wav_path,
                metadata_path=meta_path,
                hash=audio_hash,
                bytes=len(wav_bytes),
                created_at=now,
                expires_at=expires_at,
                outcome=_STAGED_OUTCOME,
                file_uri=wav_path.as_uri(),
            )

    def record_outcome(self, artifact: Union[VoiceArtifact, str], outcome: str, error: str = "") -> VoiceArtifact:
        """更新产物的投递终态；同一终态幂等，不同终态报错。"""
        if outcome not in _FINAL_OUTCOMES:
            raise VoiceArtifactStateError(f"未知产物终态: {outcome!r}")
        artifact_id = artifact.id if isinstance(artifact, VoiceArtifact) else str(artifact).strip()
        meta_path = self.root_dir / f"{artifact_id}.json"
        wav_path = self.root_dir / f"{artifact_id}.wav"
        with self._lock:
            if not meta_path.is_file() or not wav_path.is_file():
                raise VoiceArtifactNotFoundError(f"语音产物不存在: {artifact_id}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            current = meta.get("outcome", _STAGED_OUTCOME)
            if current in _FINAL_OUTCOMES and current != outcome:
                raise VoiceArtifactStateError(f"产物终态冲突: {artifact_id} 已是 {current}，不能改为 {outcome}")
            now = self._clock()
            meta["outcome"] = outcome
            meta["error"] = error[:300]
            transport = (meta.get("trace") or {}).get("transport", "base64")
            meta["protected_until"] = (
                now + self.napcat_protection_seconds if outcome == "sent" and transport == "voiceurl" else now
            )
            tmp_meta = self.root_dir / f".{artifact_id}.json.tmp"
            tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            tmp_meta.replace(meta_path)
            return VoiceArtifact(
                id=artifact_id,
                path=wav_path,
                metadata_path=meta_path,
                hash=str(meta["sha256"]),
                bytes=int(meta["bytes"]),
                created_at=float(meta["created_at"]),
                expires_at=float(meta["expires_at"]),
                outcome=outcome,
                file_uri=wav_path.as_uri(),
            )

    def maintain(self) -> ArtifactSnapshot:
        with self._lock:
            self.root_dir.mkdir(parents=True, exist_ok=True)
            self._maintain_locked(self._clock())
            return self._snapshot_locked(self._clock())

    def snapshot(self) -> ArtifactSnapshot:
        with self._lock:
            self.root_dir.mkdir(parents=True, exist_ok=True)
            return self._snapshot_locked(self._clock())

    def _scan_locked(self) -> Tuple[List[Tuple[VoiceArtifact, float, int]], List[Path]]:
        entries: List[Tuple[VoiceArtifact, float, int]] = []
        garbage: List[Path] = []
        if not self.root_dir.is_dir():
            return entries, garbage
        for item in self.root_dir.iterdir():
            if item.name.startswith(".") or item.name.endswith(".tmp") or item.name.startswith("events.jsonl"):
                garbage.append(item)
                continue
            if item.suffix == ".wav" and not item.with_suffix(".json").is_file():
                garbage.append(item)
                continue
            if item.suffix != ".json":
                continue
            wav_path = item.with_suffix(".wav")
            if not wav_path.is_file():
                garbage.append(item)
                continue
            try:
                meta = json.loads(item.read_text(encoding="utf-8"))
                art = VoiceArtifact(
                    id=str(meta["id"]),
                    path=wav_path,
                    metadata_path=item,
                    hash=str(meta["sha256"]),
                    bytes=int(meta["bytes"]),
                    created_at=float(meta["created_at"]),
                    expires_at=float(meta["expires_at"]),
                    outcome=str(meta.get("outcome") or _STAGED_OUTCOME),
                    file_uri=wav_path.as_uri(),
                )
                disk_bytes = wav_path.stat().st_size + item.stat().st_size
                entries.append((art, float(meta.get("protected_until") or 0.0), disk_bytes))
            except (OSError, ValueError, KeyError, TypeError):
                garbage.extend([item, wav_path])
        entries.sort(key=lambda row: (row[0].created_at, row[0].id))
        return entries, garbage

    def _maintain_locked(self, now: float, incoming_bytes: int = 0) -> None:
        entries, garbage = self._scan_locked()
        for path in garbage:
            path.unlink(missing_ok=True)

        surviving: List[Tuple[VoiceArtifact, float, int]] = []
        for art, protected_until, disk_bytes in entries:
            if now >= art.expires_at and now >= protected_until:
                art.metadata_path.unlink(missing_ok=True)
                art.path.unlink(missing_ok=True)
            else:
                surviving.append((art, protected_until, disk_bytes))

        total_bytes = sum(row[2] for row in surviving)
        needed_slots = 1 if incoming_bytes > 0 else 0
        idx = 0
        while idx < len(surviving) and (
            len(surviving) + needed_slots > self.max_artifacts
            or total_bytes + incoming_bytes > self.max_total_bytes
        ):
            art, protected_until, disk_bytes = surviving[idx]
            if now < protected_until:
                idx += 1
                continue
            art.metadata_path.unlink(missing_ok=True)
            art.path.unlink(missing_ok=True)
            total_bytes -= disk_bytes
            surviving.pop(idx)

        if incoming_bytes > 0 and (
            len(surviving) + 1 > self.max_artifacts or total_bytes + incoming_bytes > self.max_total_bytes
        ):
            raise VoiceArtifactCapacityError("受保护中的语音产物已占满暂存配额，请稍后重试")

    def _snapshot_locked(self, now: float) -> ArtifactSnapshot:
        entries, garbage = self._scan_locked()
        artifacts = tuple(row[0] for row in entries)
        return ArtifactSnapshot(
            root_dir=self.root_dir,
            artifacts=artifacts,
            total_bytes=sum(row[2] for row in entries),
            protected_count=sum(now < row[1] for row in entries),
            orphan_count=len(garbage),
            partial_count=0,
            oldest_created_at=artifacts[0].created_at if artifacts else None,
            next_expiry_at=min((a.expires_at for a in artifacts), default=None),
            retention_seconds=self.retention_seconds,
            max_artifacts=self.max_artifacts,
            max_total_bytes=self.max_total_bytes,
            event_log_max_bytes=self.event_log_max_bytes,
            napcat_protection_seconds=self.napcat_protection_seconds,
        )
