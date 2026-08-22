"""短期保存最终 WAV、发送结果和不含正文的追踪元数据。"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple, Union

import json
import logging
import math
import os
import re
import threading
import time
import uuid


SendOutcome = Literal["sent", "failed", "interrupted", "cancelled", "skipped_stale"]

_STAGED_OUTCOME = "staged"
_FINAL_OUTCOMES: Set[str] = {"sent", "failed", "interrupted", "cancelled", "skipped_stale"}
_KNOWN_OUTCOMES = _FINAL_OUTCOMES | {_STAGED_OUTCOME}
_ARTIFACT_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_LOGGER = logging.getLogger(__name__)


class VoiceArtifactError(RuntimeError):
    """产物暂存、追踪或清理失败。"""


class VoiceArtifactCapacityError(VoiceArtifactError):
    """受保护产物占满配额，无法安全接纳新 WAV。"""


class VoiceArtifactNotFoundError(VoiceArtifactError):
    """目标产物不存在或提交标记不完整。"""


class VoiceArtifactStateError(VoiceArtifactError):
    """发送结果不合法，或产物已经进入不同终态。"""


@dataclass(frozen=True, slots=True)
class ArtifactTrace:
    """与一次合成相关、但不包含用户或回复正文的追踪字段。"""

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


@dataclass(frozen=True, slots=True)
class VoiceArtifact:
    """一个已经以 JSON 提交标记发布的 WAV 产物。"""

    id: str
    path: Path
    metadata_path: Path
    hash: str
    bytes: int
    created_at: float
    expires_at: float
    outcome: str
    file_uri: str

    @property
    def artifact_id(self) -> str:
        """提供日志字段同名别名，避免调用方自行转换。"""

        return self.id

    @property
    def sha256(self) -> str:
        """提供语义明确的哈希别名。"""

        return self.hash


@dataclass(frozen=True, slots=True)
class ArtifactSnapshot:
    """当前可追踪产物和配额占用的只读快照。"""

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
        """已提交产物数量。"""

        return len(self.artifacts)

    @property
    def artifact_count(self) -> int:
        """供状态展示使用的显式数量别名。"""

        return self.count


@dataclass(frozen=True, slots=True)
class _StoredArtifact:
    artifact: VoiceArtifact
    metadata: Dict[str, object]
    created_at: float
    protected_until: float
    outcome: str
    storage_bytes: int


def _uuid_hex() -> str:
    return uuid.uuid4().hex


class VoiceArtifactStore:
    """在单一文件 seam 后收口原子暂存、事件日志、恢复与有界清理。"""

    def __init__(
        self,
        root_dir: Union[str, Path],
        retention_seconds: float = 900,
        max_artifacts: int = 100,
        max_total_bytes: int = 536_870_912,
        event_log_max_bytes: int = 2_097_152,
        napcat_protection_seconds: float = 180,
        clock: Callable[[], float] = time.time,
        id_factory: Callable[[], str] = _uuid_hex,
        logger: Optional[Any] = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.events_path = self.root_dir / "events.jsonl"
        self.retention_seconds = self._validate_non_negative_float(retention_seconds, "retention_seconds")
        self.max_artifacts = self._validate_positive_int(max_artifacts, "max_artifacts")
        self.max_total_bytes = self._validate_positive_int(max_total_bytes, "max_total_bytes")
        self.event_log_max_bytes = self._validate_event_log_limit(event_log_max_bytes)
        self.napcat_protection_seconds = self._validate_non_negative_float(
            napcat_protection_seconds,
            "napcat_protection_seconds",
        )
        if not callable(clock):
            raise TypeError("clock 必须可调用")
        if not callable(id_factory):
            raise TypeError("id_factory 必须可调用")
        self._clock = clock
        self._id_factory = id_factory
        self._logger = logger or _LOGGER
        self._known_staged_ids: Set[str] = set()
        self._lock = threading.RLock()

    def stage(self, wav_bytes: bytes, trace: ArtifactTrace) -> VoiceArtifact:
        """先发布 WAV，再以 JSON 作为提交标记；任何失败都回滚本次文件。"""

        if not isinstance(wav_bytes, bytes) or not wav_bytes:
            raise VoiceArtifactError("wav_bytes 必须是非空 bytes")
        self._validate_trace(trace)
        audio_hash = sha256(wav_bytes).hexdigest()

        with self._lock:
            now = self._now()
            self._ensure_root()
            self._maintain_locked(now)
            artifact_id = self._allocate_id()
            wav_path = self.root_dir / f"{artifact_id}.wav"
            metadata_path = self.root_dir / f"{artifact_id}.json"
            protected_until = now + self.napcat_protection_seconds if trace.transport == "voiceurl" else now
            expires_at = max(now + self.retention_seconds, protected_until)
            metadata = self._new_metadata(
                artifact_id,
                wav_path,
                audio_hash,
                len(wav_bytes),
                expires_at,
                protected_until,
                now,
                trace,
            )
            metadata_bytes = len(self._serialize_metadata(metadata))
            self._ensure_capacity_locked(len(wav_bytes) + metadata_bytes, now)
            self._known_staged_ids.add(artifact_id)

            try:
                self._atomic_write_bytes(wav_path, wav_bytes)
                self._atomic_write_json(metadata_path, metadata)
                artifact = self._artifact_from_metadata(metadata, wav_path, metadata_path)
                self._emit_event(metadata, "staged")
                return artifact
            except Exception as exc:
                self._known_staged_ids.discard(artifact_id)
                self._rollback_paths(wav_path, metadata_path)
                self._log_store_error("stage_failed", artifact_id, exc)
                if isinstance(exc, VoiceArtifactError):
                    raise
                raise VoiceArtifactError(f"WAV 产物暂存失败: artifact_id={artifact_id}") from exc

    def record_outcome(
        self,
        artifact: Union[VoiceArtifact, str],
        outcome: SendOutcome,
        error: Optional[str] = None,
    ) -> VoiceArtifact:
        """原子记录唯一终态；重复写相同终态幂等，不允许改写不同终态。"""

        if outcome not in _FINAL_OUTCOMES:
            raise VoiceArtifactStateError(f"不支持的发送结果: {outcome!r}")
        artifact_id = artifact.id if isinstance(artifact, VoiceArtifact) else str(artifact)
        self._validate_artifact_id(artifact_id)
        normalized_error = self._normalize_error(error)
        if outcome not in {"failed", "interrupted"}:
            normalized_error = None

        with self._lock:
            metadata_path = self.root_dir / f"{artifact_id}.json"
            wav_path = self.root_dir / f"{artifact_id}.wav"
            metadata = self._read_metadata(metadata_path, wav_path)
            current_outcome = str(metadata["send_outcome"])
            if current_outcome == outcome:
                self._known_staged_ids.discard(artifact_id)
                return self._artifact_from_metadata(metadata, wav_path, metadata_path)
            if current_outcome != _STAGED_OUTCOME:
                raise VoiceArtifactStateError(
                    f"产物已进入终态，不能从 {current_outcome!r} 改为 {outcome!r}: artifact_id={artifact_id}"
                )

            now = self._now()
            trace = self._trace_dict(metadata)
            protected_until = float(metadata["protected_until"])
            if trace["transport"] == "voiceurl":
                protected_until = max(protected_until, now + self.napcat_protection_seconds)
            expires_at = max(float(metadata["expires_at"]), protected_until)
            updated = dict(metadata)
            updated.update(
                {
                    "send_outcome": outcome,
                    "updated_at": now,
                    "completed_at": now,
                    "protected_until": protected_until,
                    "expires_at": expires_at,
                    "error": normalized_error,
                }
            )

            try:
                self._atomic_write_json(metadata_path, updated)
            except Exception as exc:
                # 原子替换失败时旧 staged sidecar 仍完整，不能伪造已记录终态。
                self._known_staged_ids.discard(artifact_id)
                self._log_store_error("outcome_failed", artifact_id, exc)
                if isinstance(exc, VoiceArtifactError):
                    raise
                raise VoiceArtifactError(f"发送结果记录失败: artifact_id={artifact_id}") from exc

            self._known_staged_ids.discard(artifact_id)
            # QQ 投递已经发生，sidecar 是事实来源；事件日志失败不能回滚外部副作用。
            self._emit_event_best_effort(updated, "send_outcome")
            return self._artifact_from_metadata(updated, wav_path, metadata_path)

    def maintain(self) -> ArtifactSnapshot:
        """接管中断状态，清理过期/超配额产物，并保守处理近期孤儿。"""

        with self._lock:
            now = self._now()
            self._ensure_root()
            self._maintain_locked(now)
            return self._snapshot_locked(now)

    def snapshot(self) -> ArtifactSnapshot:
        """不触发删除，只读取当前已经提交且结构完整的产物。"""

        with self._lock:
            now = self._now()
            if not self.root_dir.is_dir():
                return ArtifactSnapshot(
                    root_dir=self.root_dir,
                    artifacts=(),
                    total_bytes=0,
                    protected_count=0,
                    orphan_count=0,
                    partial_count=0,
                    oldest_created_at=None,
                    next_expiry_at=None,
                    retention_seconds=self.retention_seconds,
                    max_artifacts=self.max_artifacts,
                    max_total_bytes=self.max_total_bytes,
                    event_log_max_bytes=self.event_log_max_bytes,
                    napcat_protection_seconds=self.napcat_protection_seconds,
                )
            return self._snapshot_locked(now)

    def reconfigure(
        self,
        *,
        retention_seconds: Optional[float] = None,
        max_artifacts: Optional[int] = None,
        max_total_bytes: Optional[int] = None,
        event_log_max_bytes: Optional[int] = None,
        napcat_protection_seconds: Optional[float] = None,
    ) -> ArtifactSnapshot:
        """只原子替换运行参数；实际清理由最新配置代次的周期维护执行。"""

        with self._lock:
            if retention_seconds is not None:
                self.retention_seconds = self._validate_non_negative_float(retention_seconds, "retention_seconds")
            if max_artifacts is not None:
                self.max_artifacts = self._validate_positive_int(max_artifacts, "max_artifacts")
            if max_total_bytes is not None:
                self.max_total_bytes = self._validate_positive_int(max_total_bytes, "max_total_bytes")
            if event_log_max_bytes is not None:
                self.event_log_max_bytes = self._validate_event_log_limit(event_log_max_bytes)
            if napcat_protection_seconds is not None:
                self.napcat_protection_seconds = self._validate_non_negative_float(
                    napcat_protection_seconds,
                    "napcat_protection_seconds",
                )
            now = self._now()
            self._ensure_root()
            return self._snapshot_locked(now)

    def _maintain_locked(self, now: float) -> None:
        self._trim_event_log()
        self._cleanup_hidden_and_orphaned_files(now)
        records = self._load_records()

        # staged 且不属于本进程活动 lease 的产物来自上次中断；无法判断平台是否已收到。
        recovered: List[_StoredArtifact] = []
        for record in records:
            if (
                record.outcome != _STAGED_OUTCOME
                or record.artifact.id in self._known_staged_ids
                or (record.artifact.expires_at <= now and record.protected_until <= now)
            ):
                recovered.append(record)
                continue
            updated = dict(record.metadata)
            updated.update(
                {
                    "send_outcome": "interrupted",
                    "updated_at": now,
                    "completed_at": now,
                    "error": "进程重启前未记录投递终态",
                    "recovered": True,
                }
            )
            try:
                self._atomic_write_json(record.artifact.metadata_path, updated)
                self._emit_event_best_effort(updated, "recovered")
                recovered.append(
                    self._stored_from_metadata(updated, record.artifact.path, record.artifact.metadata_path)
                )
            except Exception as exc:
                self._log_store_error("recovery_failed", record.artifact.id, exc)
                recovered.append(record)

        records = recovered
        remaining: List[_StoredArtifact] = []
        for record in records:
            if (
                record.artifact.id not in self._known_staged_ids
                and record.artifact.expires_at <= now
                and record.protected_until <= now
            ):
                if not self._delete_record(record, "expired"):
                    remaining.append(record)
            else:
                remaining.append(record)

        self._evict_to_limits(remaining, now, incoming_count=0, incoming_bytes=0)

    def _ensure_capacity_locked(self, incoming_bytes: int, now: float) -> None:
        if incoming_bytes > self.max_total_bytes:
            raise VoiceArtifactCapacityError(
                f"单条 WAV 与 sidecar 超过产物总字节上限: bytes={incoming_bytes} limit={self.max_total_bytes}"
            )
        records = self._load_records()
        self._evict_to_limits(records, now, incoming_count=1, incoming_bytes=incoming_bytes)

    def _evict_to_limits(
        self,
        records: List[_StoredArtifact],
        now: float,
        *,
        incoming_count: int,
        incoming_bytes: int,
    ) -> None:
        active_records = list(records)
        failed_ids: Set[str] = set()
        while (
            len(active_records) + incoming_count > self.max_artifacts
            or sum(record.storage_bytes for record in active_records) + incoming_bytes > self.max_total_bytes
        ):
            candidates = [
                record
                for record in active_records
                if record.artifact.id not in self._known_staged_ids
                and record.protected_until <= now
                and record.artifact.id not in failed_ids
            ]
            if not candidates:
                if failed_ids and incoming_count:
                    raise VoiceArtifactCapacityError(
                        f"无法删除足够的旧产物以接纳新 WAV: failed_artifacts={','.join(sorted(failed_ids))}"
                    )
                self._log_quota_deferred(active_records)
                return
            candidate = min(candidates, key=lambda item: (item.created_at, item.artifact.id))
            if not self._delete_record(candidate, "quota"):
                failed_ids.add(candidate.artifact.id)
                continue
            active_records.remove(candidate)

    def _delete_record(self, record: _StoredArtifact, event: str) -> bool:
        wav_path = record.artifact.path
        metadata_path = record.artifact.metadata_path
        wav_hidden = wav_path.with_name(f"{wav_path.name}.delete.partial")
        metadata_hidden = metadata_path.with_name(f"{metadata_path.name}.delete.partial")
        try:
            os.replace(metadata_path, metadata_hidden)
            try:
                os.replace(wav_path, wav_hidden)
            except Exception:
                os.replace(metadata_hidden, metadata_path)
                raise
            wav_hidden.unlink(missing_ok=True)
            metadata_hidden.unlink(missing_ok=True)
            self._emit_event_best_effort(record.metadata, event)
            return True
        except OSError as exc:
            self._log_store_error("cleanup_failed", record.artifact.id, exc)
            return False

    def _snapshot_locked(self, now: float) -> ArtifactSnapshot:
        records = self._load_records()
        records.sort(key=lambda item: (item.created_at, item.artifact.id))
        artifacts = tuple(record.artifact for record in records)
        protected_count = sum(
            1 for record in records if record.artifact.id in self._known_staged_ids or record.protected_until > now
        )
        orphan_count, partial_count = self._orphan_and_partial_counts()
        oldest_created_at = records[0].created_at if records else None
        future_expiries = [record.artifact.expires_at for record in records if record.artifact.expires_at > now]
        next_expiry_at = min(future_expiries) if future_expiries else None
        return ArtifactSnapshot(
            root_dir=self.root_dir,
            artifacts=artifacts,
            total_bytes=sum(record.storage_bytes for record in records),
            protected_count=protected_count,
            orphan_count=orphan_count,
            partial_count=partial_count,
            oldest_created_at=oldest_created_at,
            next_expiry_at=next_expiry_at,
            retention_seconds=self.retention_seconds,
            max_artifacts=self.max_artifacts,
            max_total_bytes=self.max_total_bytes,
            event_log_max_bytes=self.event_log_max_bytes,
            napcat_protection_seconds=self.napcat_protection_seconds,
        )

    def _cleanup_hidden_and_orphaned_files(self, now: float) -> None:
        grace_seconds = max(30.0, self.napcat_protection_seconds)
        temporary_paths = list(self.root_dir.glob("*.partial")) + list(self.root_dir.glob("*.tmp"))
        for partial_path in temporary_paths:
            if self._path_age(partial_path, now) < grace_seconds:
                continue
            try:
                partial_path.unlink(missing_ok=True)
            except OSError as exc:
                self._log_store_error("partial_cleanup_failed", partial_path.name, exc)

        wav_paths = {path.stem: path for path in self.root_dir.glob("*.wav")}
        metadata_paths = {path.stem: path for path in self.root_dir.glob("*.json")}
        all_ids = set(wav_paths) | set(metadata_paths)
        for artifact_id in all_ids:
            wav_path = wav_paths.get(artifact_id)
            metadata_path = metadata_paths.get(artifact_id)
            valid_pair = False
            if wav_path is not None and metadata_path is not None:
                try:
                    self._read_metadata(metadata_path, wav_path)
                    valid_pair = True
                except VoiceArtifactError:
                    valid_pair = False
            if valid_pair:
                continue
            existing_paths = [path for path in (wav_path, metadata_path) if path is not None]
            if not existing_paths or min(self._path_age(path, now) for path in existing_paths) < grace_seconds:
                continue
            for path in existing_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    self._log_store_error("orphan_cleanup_failed", artifact_id, exc)

    def _orphan_and_partial_counts(self) -> Tuple[int, int]:
        partial_count = sum(1 for _ in self.root_dir.glob("*.partial")) + sum(1 for _ in self.root_dir.glob("*.tmp"))
        wav_ids = {path.stem for path in self.root_dir.glob("*.wav")}
        metadata_ids = {path.stem for path in self.root_dir.glob("*.json")}
        valid_ids: Set[str] = set()
        for artifact_id in wav_ids & metadata_ids:
            try:
                self._read_metadata(self.root_dir / f"{artifact_id}.json", self.root_dir / f"{artifact_id}.wav")
                valid_ids.add(artifact_id)
            except VoiceArtifactError:
                continue
        return len((wav_ids | metadata_ids) - valid_ids), partial_count

    def _load_records(self) -> List[_StoredArtifact]:
        if not self.root_dir.is_dir():
            return []
        records: List[_StoredArtifact] = []
        for metadata_path in self.root_dir.glob("*.json"):
            artifact_id = metadata_path.stem
            wav_path = self.root_dir / f"{artifact_id}.wav"
            if not wav_path.is_file():
                continue
            try:
                metadata = self._read_metadata(metadata_path, wav_path)
                records.append(self._stored_from_metadata(metadata, wav_path, metadata_path))
            except VoiceArtifactError:
                continue
        return records

    def _read_metadata(self, metadata_path: Path, wav_path: Path) -> Dict[str, object]:
        if not metadata_path.is_file() or not wav_path.is_file():
            raise VoiceArtifactNotFoundError(f"产物文件不完整: {metadata_path.stem}")
        try:
            raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise VoiceArtifactError(f"产物元数据不可读: {metadata_path.name}") from exc
        if not isinstance(raw, dict):
            raise VoiceArtifactError(f"产物元数据顶层必须是对象: {metadata_path.name}")
        metadata: Dict[str, object] = raw
        artifact_id = metadata.get("artifact_id")
        self._validate_artifact_id(artifact_id)
        if artifact_id != metadata_path.stem or wav_path.stem != artifact_id:
            raise VoiceArtifactError(f"产物 ID 与文件名不一致: {metadata_path.name}")
        if metadata.get("schema_version") != 1:
            raise VoiceArtifactError(f"不支持的产物元数据版本: {metadata_path.name}")
        audio = metadata.get("audio")
        if not isinstance(audio, dict):
            raise VoiceArtifactError(f"缺少 audio 元数据: {metadata_path.name}")
        if audio.get("file") != wav_path.name:
            raise VoiceArtifactError(f"WAV 文件名与元数据不一致: {metadata_path.name}")
        audio_hash = audio.get("sha256")
        if not isinstance(audio_hash, str) or _SHA256.fullmatch(audio_hash) is None:
            raise VoiceArtifactError(f"WAV SHA-256 非法: {metadata_path.name}")
        audio_bytes = audio.get("bytes")
        if isinstance(audio_bytes, bool) or not isinstance(audio_bytes, int) or audio_bytes <= 0:
            raise VoiceArtifactError(f"WAV 字节数非法: {metadata_path.name}")
        try:
            actual_bytes = wav_path.stat().st_size
        except OSError as exc:
            raise VoiceArtifactError(f"无法读取 WAV 状态: {wav_path.name}") from exc
        if actual_bytes != audio_bytes:
            raise VoiceArtifactError(f"WAV 字节数与元数据不一致: {wav_path.name}")
        for key in ("created_at", "updated_at", "expires_at", "protected_until"):
            self._metadata_time(metadata, key)
        outcome = metadata.get("send_outcome")
        if outcome not in _KNOWN_OUTCOMES:
            raise VoiceArtifactError(f"发送结果非法: {metadata_path.name}")
        error = metadata.get("error")
        if error is not None and not isinstance(error, str):
            raise VoiceArtifactError(f"发送错误字段非法: {metadata_path.name}")
        completed_at = metadata.get("completed_at")
        if completed_at is not None:
            self._metadata_time(metadata, "completed_at")
        if not isinstance(metadata.get("recovered"), bool):
            raise VoiceArtifactError(f"恢复标记非法: {metadata_path.name}")
        self._trace_dict(metadata)
        return metadata

    def _stored_from_metadata(
        self,
        metadata: Dict[str, object],
        wav_path: Path,
        metadata_path: Path,
    ) -> _StoredArtifact:
        try:
            storage_bytes = wav_path.stat().st_size + metadata_path.stat().st_size
        except OSError as exc:
            raise VoiceArtifactError(f"无法统计产物占用: artifact_id={metadata.get('artifact_id')}") from exc
        return _StoredArtifact(
            artifact=self._artifact_from_metadata(metadata, wav_path, metadata_path),
            metadata=metadata,
            created_at=self._metadata_time(metadata, "created_at"),
            protected_until=self._metadata_time(metadata, "protected_until"),
            outcome=str(metadata["send_outcome"]),
            storage_bytes=storage_bytes,
        )

    def _artifact_from_metadata(
        self,
        metadata: Dict[str, object],
        wav_path: Path,
        metadata_path: Path,
    ) -> VoiceArtifact:
        audio = metadata["audio"]
        if not isinstance(audio, dict):
            raise VoiceArtifactError("内部 audio 元数据类型错误")
        return VoiceArtifact(
            id=str(metadata["artifact_id"]),
            path=wav_path.resolve(),
            metadata_path=metadata_path.resolve(),
            hash=str(audio["sha256"]),
            bytes=int(audio["bytes"]),
            created_at=self._metadata_time(metadata, "created_at"),
            expires_at=self._metadata_time(metadata, "expires_at"),
            outcome=str(metadata["send_outcome"]),
            file_uri=wav_path.resolve().as_uri(),
        )

    def _new_metadata(
        self,
        artifact_id: str,
        wav_path: Path,
        audio_hash: str,
        audio_bytes: int,
        expires_at: float,
        protected_until: float,
        now: float,
        trace: ArtifactTrace,
    ) -> Dict[str, object]:
        return {
            "schema_version": 1,
            "artifact_id": artifact_id,
            "created_at": now,
            "updated_at": now,
            "expires_at": expires_at,
            "protected_until": protected_until,
            "send_outcome": _STAGED_OUTCOME,
            "completed_at": None,
            "error": None,
            "recovered": False,
            "audio": {
                "file": wav_path.name,
                "sha256": audio_hash,
                "bytes": audio_bytes,
            },
            "trace": asdict(trace),
        }

    def _emit_event(self, metadata: Dict[str, object], event: str) -> None:
        trace = self._trace_dict(metadata)
        audio = metadata["audio"]
        if not isinstance(audio, dict):
            raise VoiceArtifactError("内部 audio 元数据类型错误")
        artifact_id = str(metadata["artifact_id"])
        payload = {
            "timestamp": self._now(),
            "event": event,
            "artifact_id": artifact_id,
            "wav_path": str((self.root_dir / f"{artifact_id}.wav").resolve()),
            "metadata_path": str((self.root_dir / f"{artifact_id}.json").resolve()),
            "audio_sha256": audio["sha256"],
            "profile": trace["resolved_profile"],
            "selected_profile": trace["selected_profile"],
            "scene": trace["scene"],
            "transport": trace["transport"],
            "sox_enabled": trace["sox_enabled"],
            "send_outcome": metadata["send_outcome"],
            "expires_at": metadata["expires_at"],
            "bytes": audio["bytes"],
            "error": metadata.get("error"),
            "stream_id": trace["stream_id"],
            "message_id": trace["message_id"],
            "turn_id": trace["turn_id"],
            "source": trace["source"],
            "config_epoch": trace["config_epoch"],
            "text_chars": trace["text_chars"],
        }
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        encoded_line = (line + "\n").encode("utf-8")
        if len(encoded_line) > self.event_log_max_bytes:
            raise VoiceArtifactError("单条结构化事件超过 event_log_max_bytes")
        self._append_event_line(encoded_line)
        try:
            self._logger.info("voice_artifact %s", line)
        except Exception:
            # 文件 JSONL 已是持久事实；宿主日志实现异常不能反向破坏产物事务。
            pass

    def _emit_event_best_effort(self, metadata: Dict[str, object], event: str) -> None:
        try:
            self._emit_event(metadata, event)
        except Exception as exc:
            self._log_store_error("event_log_failed", str(metadata.get("artifact_id", "unknown")), exc)

    def _append_event_line(self, encoded_line: bytes) -> None:
        existing_lines: List[bytes] = []
        if self.events_path.is_file():
            try:
                existing_lines = self._valid_event_lines(self.events_path.read_bytes())
            except OSError as exc:
                raise VoiceArtifactError("无法读取结构化产物事件日志") from exc
        current_payload = b"".join(existing_lines)
        if len(current_payload) + len(encoded_line) <= self.event_log_max_bytes:
            self._atomic_write_bytes(self.events_path, current_payload + encoded_line)
            return

        # 主日志达到上限时保留一份完整归档，再原子发布仅含新事件的主日志。
        archive_path = self.root_dir / "events.jsonl.1"
        if current_payload:
            self._atomic_write_bytes(archive_path, current_payload)
        self._atomic_write_bytes(self.events_path, encoded_line)

    def _trim_event_log(self) -> None:
        archive_path = self.root_dir / "events.jsonl.1"
        try:
            if archive_path.is_file():
                archive_payload = archive_path.read_bytes()
                if len(archive_payload) > self.event_log_max_bytes:
                    self._atomic_write_bytes(archive_path, self._bounded_event_tail(archive_payload))
            if not self.events_path.is_file():
                return
            payload = self.events_path.read_bytes()
            if len(payload) <= self.event_log_max_bytes:
                return
            lines = self._valid_event_lines(payload)
            newest: List[bytes] = []
            newest_bytes = 0
            while lines and newest_bytes + len(lines[-1]) <= self.event_log_max_bytes:
                line = lines.pop()
                newest.insert(0, line)
                newest_bytes += len(line)
            archive = self._bounded_event_tail(b"".join(lines))
            if archive:
                self._atomic_write_bytes(archive_path, archive)
            self._atomic_write_bytes(self.events_path, b"".join(newest))
        except OSError as exc:
            raise VoiceArtifactError("无法裁剪结构化产物事件日志") from exc

    def _bounded_event_tail(self, payload: bytes) -> bytes:
        """仅保留不超过当前上限的最新完整 JSON 事件行。"""

        lines = self._valid_event_lines(payload)
        newest: List[bytes] = []
        newest_bytes = 0
        while lines and newest_bytes + len(lines[-1]) <= self.event_log_max_bytes:
            line = lines.pop()
            newest.insert(0, line)
            newest_bytes += len(line)
        return b"".join(newest)

    @staticmethod
    def _valid_event_lines(payload: bytes) -> List[bytes]:
        valid_lines: List[bytes] = []
        for raw_line in payload.splitlines():
            if not raw_line:
                continue
            try:
                parsed = json.loads(raw_line)
            except (UnicodeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict):
                valid_lines.append(raw_line + b"\n")
        return valid_lines

    def _atomic_write_json(self, path: Path, payload: Dict[str, object]) -> None:
        self._atomic_write_bytes(path, self._serialize_metadata(payload))

    @staticmethod
    def _serialize_metadata(payload: Dict[str, object]) -> bytes:
        return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")

    @staticmethod
    def _atomic_write_bytes(path: Path, payload: bytes) -> None:
        partial_path = path.with_name(f"{path.name}.partial")
        try:
            with partial_path.open("wb") as output_file:
                output_file.write(payload)
                output_file.flush()
                os.fsync(output_file.fileno())
            os.replace(partial_path, path)
        except Exception:
            partial_path.unlink(missing_ok=True)
            raise

    def _rollback_paths(self, wav_path: Path, metadata_path: Path) -> None:
        for path in (
            metadata_path,
            wav_path,
            metadata_path.with_name(f"{metadata_path.name}.partial"),
            wav_path.with_name(f"{wav_path.name}.partial"),
        ):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                self._log_store_error("rollback_cleanup_failed", path.name, exc)

    def _allocate_id(self) -> str:
        for _ in range(8):
            raw_id = self._id_factory()
            artifact_id = raw_id.hex if isinstance(raw_id, uuid.UUID) else str(raw_id)
            self._validate_artifact_id(artifact_id)
            if not any(self.root_dir.glob(f"{artifact_id}.*")):
                return artifact_id
        raise VoiceArtifactError("id_factory 连续生成重复的 artifact_id")

    def _ensure_root(self) -> None:
        try:
            self.root_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise VoiceArtifactError(f"无法创建产物目录: {self.root_dir}") from exc
        if not self.root_dir.is_dir():
            raise VoiceArtifactError(f"产物路径不是目录: {self.root_dir}")

    def _now(self) -> float:
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise VoiceArtifactError("clock 必须返回有限数值")
        return float(value)

    @staticmethod
    def _metadata_time(metadata: Dict[str, object], key: str) -> float:
        value = metadata.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise VoiceArtifactError(f"元数据时间字段非法: {key}")
        return float(value)

    @staticmethod
    def _trace_dict(metadata: Dict[str, object]) -> Dict[str, object]:
        trace = metadata.get("trace")
        if not isinstance(trace, dict):
            raise VoiceArtifactError("缺少 trace 元数据")
        required = {
            "stream_id",
            "message_id",
            "turn_id",
            "source",
            "config_epoch",
            "text_chars",
            "selected_profile",
            "resolved_profile",
            "scene",
            "transport",
            "sox_enabled",
        }
        if set(trace) != required:
            raise VoiceArtifactError("trace 元数据字段不完整")
        if trace.get("transport") not in {"voiceurl", "base64"}:
            raise VoiceArtifactError("trace transport 非法")
        return trace

    @staticmethod
    def _validate_trace(trace: ArtifactTrace) -> None:
        if not isinstance(trace, ArtifactTrace):
            raise TypeError("trace 必须是 ArtifactTrace")
        string_limits = {
            "stream_id": 512,
            "message_id": 512,
            "turn_id": 512,
            "source": 128,
            "selected_profile": 128,
            "resolved_profile": 128,
            "scene": 64,
        }
        for field_name, max_length in string_limits.items():
            value = getattr(trace, field_name)
            if not isinstance(value, str) or not value.strip() or len(value) > max_length:
                raise VoiceArtifactError(f"trace.{field_name} 必须是 1..{max_length} 字符的字符串")
        if trace.transport not in {"voiceurl", "base64"}:
            raise VoiceArtifactError("trace.transport 必须是 voiceurl 或 base64")
        if isinstance(trace.config_epoch, bool) or not isinstance(trace.config_epoch, int) or trace.config_epoch < 0:
            raise VoiceArtifactError("trace.config_epoch 必须是非负整数")
        if isinstance(trace.text_chars, bool) or not isinstance(trace.text_chars, int) or trace.text_chars < 0:
            raise VoiceArtifactError("trace.text_chars 必须是非负整数")
        if not isinstance(trace.sox_enabled, bool):
            raise VoiceArtifactError("trace.sox_enabled 必须是布尔值")

    @staticmethod
    def _validate_artifact_id(value: object) -> None:
        if not isinstance(value, str) or _ARTIFACT_ID.fullmatch(value) is None:
            raise VoiceArtifactError(f"artifact_id 非法: {value!r}")

    @staticmethod
    def _normalize_error(error: Optional[str]) -> Optional[str]:
        if error is None:
            return None
        if not isinstance(error, str):
            raise TypeError("error 必须是字符串或 None")
        normalized = " ".join(error.splitlines()).strip()
        if not normalized:
            return None
        return normalized[:512]

    @staticmethod
    def _validate_non_negative_float(value: object, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise TypeError(f"{name} 必须是有限数值")
        normalized = float(value)
        if normalized < 0:
            raise ValueError(f"{name} 不能为负数")
        return normalized

    @staticmethod
    def _validate_positive_int(value: object, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} 必须是整数")
        if value <= 0:
            raise ValueError(f"{name} 必须大于 0")
        return value

    @staticmethod
    def _validate_event_log_limit(value: object) -> int:
        normalized = VoiceArtifactStore._validate_positive_int(value, "event_log_max_bytes")
        if normalized < 512:
            raise ValueError("event_log_max_bytes 不能小于 512")
        return normalized

    @staticmethod
    def _path_age(path: Path, now: float) -> float:
        try:
            return max(0.0, now - path.stat().st_mtime)
        except OSError:
            return 0.0

    def _log_store_error(self, event: str, artifact_id: str, exc: BaseException) -> None:
        payload = {
            "event": event,
            "artifact_id": artifact_id,
            "error_type": type(exc).__name__,
        }
        try:
            self._logger.error("voice_artifact_store %s", json.dumps(payload, separators=(",", ":"), sort_keys=True))
        except Exception:
            pass

    def _log_quota_deferred(self, records: List[_StoredArtifact]) -> None:
        payload = {
            "event": "quota_cleanup_deferred",
            "count": len(records),
            "total_bytes": sum(record.storage_bytes for record in records),
            "max_artifacts": self.max_artifacts,
            "max_total_bytes": self.max_total_bytes,
        }
        try:
            self._logger.warning("voice_artifact_store %s", json.dumps(payload, separators=(",", ":"), sort_keys=True))
        except Exception:
            pass
