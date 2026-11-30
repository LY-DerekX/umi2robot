"""Bounded-memory MCAP inspection and dynamic Protobuf decoding.

Messages stay in storage order: sorting an unindexed file can buffer it entirely,
and sorting compressed packets can break decoder order. Log/header timestamps
alone do not prove exposure time or physical synchronization.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import Any, Iterator


@dataclass
class Message:
    topic: str
    log_time_ns: int
    header_time_ns: int | None
    msg: Any
    publish_time_ns: int = 0
    sequence: int = 0
    channel_id: int = 0
    schema_name: str = ""


def field(obj, path: str, default=None):
    """Explicit dotted field lookup. Unset message fields are missing, not zero."""
    try:
        for part in path.split("."):
            if isinstance(obj, dict):
                obj = obj[part]
            elif part.isdigit():
                obj = obj[int(part)]
            else:
                desc = getattr(obj, "DESCRIPTOR", None)
                fd = desc.fields_by_name.get(part) if desc else None
                if fd is not None and fd.message_type is not None and not fd.is_repeated:
                    if not obj.HasField(part):
                        return default
                obj = getattr(obj, part)
        return obj
    except (AttributeError, KeyError, IndexError, TypeError):
        return default


def timestamp_ns(value, unit: str | None = None) -> int:
    """Convert declared units using integer arithmetic; never infer epoch units."""
    import numbers
    from decimal import Decimal
    sec, nsec = field(value, "seconds"), field(value, "nanos")
    if sec is not None and nsec is not None:
        result = int(sec) * 1_000_000_000 + int(nsec)
    else:
        factors = {"ns": 1, "us": 1000, "ms": 1_000_000, "s": 1_000_000_000}
        if unit not in factors:
            raise ValueError("Numeric timestamp requires an explicit ns/us/ms/s unit")
        if isinstance(value, bool) or value is None:
            raise ValueError("Missing or boolean timestamp")
        exact = Decimal(int(value)) if isinstance(value, numbers.Integral) else Decimal(str(value))
        exact *= factors[unit]
        if not exact.is_finite() or (unit == "ns" and exact != exact.to_integral_value()):
            raise ValueError("Timestamp is not a finite integral number of nanoseconds")
        # Float-second dataset clocks require quantization at the ns boundary.
        # Epoch ns integers never pass through floating-point arithmetic.
        result = int(exact.to_integral_value())
    if not -(1 << 63) <= result < 1 << 63:
        raise ValueError("Timestamp does not fit signed int64 nanoseconds")
    return result


def iter_messages(path: str, topics: list[str] | None = None,
                  start_ns: int | None = None, end_ns: int | None = None) -> Iterator[Message]:
    """Storage-order decoded records, filtered by [start_ns,end_ns) log time."""
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    if start_ns is not None and end_ns is not None and end_ns < start_ns:
        raise ValueError("end_ns precedes start_ns")
    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for schema, channel, msg, decoded in reader.iter_decoded_messages(
                topics=topics, start_time=start_ns, end_time=end_ns, log_time_order=False):
            header = field(decoded, "header.timestamp")
            known_header = timestamp_ns(header) if field(header, "seconds") is not None else None
            yield Message(channel.topic, int(msg.log_time), known_header, decoded,
                          int(msg.publish_time), msg.sequence, channel.id, schema.name if schema else "")


def _brief(msg) -> dict:
    """Small diagnostic sample excluding image bytes and repeated arrays."""
    out = {}
    for fd, value in msg.ListFields():
        if fd.type == fd.TYPE_BYTES:
            out[fd.name] = {"bytes": len(value)}
        elif fd.is_repeated:
            out[fd.name] = {"items": len(value)}
        elif fd.message_type is not None:
            out[fd.name] = _brief(value)
        else:
            out[fd.name] = value
    return out


def summarize(path: str, sample_messages: int = 128) -> dict:
    """Read the index plus bounded samples; rates are recording-wide estimates.

Missing index information stays unknown rather than triggering a full-file scan.
    """
    import os
    from mcap.reader import make_reader
    from google.protobuf.descriptor_pb2 import FileDescriptorSet
    report = {"path": os.path.abspath(path), "size_bytes": os.path.getsize(path),
              "topics": {}, "schemas": {}, "metadata": {}, "samples": {},
              "timestamp_semantics_verified": False}
    with open(path, "rb") as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        report["indexed"] = summary is not None
        if summary is not None:
            st = summary.statistics
            if st:
                report.update(message_count=st.message_count, start_ns=st.message_start_time,
                              end_ns=st.message_end_time, duration_s=(st.message_end_time-st.message_start_time)/1e9)
            for sid, schema in summary.schemas.items():
                desc = {"name": schema.name, "encoding": schema.encoding}
                if schema.encoding == "protobuf":
                    fds = FileDescriptorSet.FromString(schema.data)
                    desc["message_fields"] = {f"{fd.package}.{m.name}".lstrip("."):
                        [{"name": x.name, "type": x.type_name or x.type, "number": x.number} for x in m.field]
                        for fd in fds.file for m in fd.message_type}
                report["schemas"][str(sid)] = desc
            for cid, channel in summary.channels.items():
                count = st.channel_message_counts.get(cid, 0) if st else None
                duration = report.get("duration_s", 0)
                report["topics"][channel.topic] = {"channel_id": cid, "schema_id": channel.schema_id,
                    "encoding": channel.message_encoding, "metadata": dict(channel.metadata), "count": count,
                    "rate_over_recording_hz": count / duration if count is not None and duration > 0 else None}
            if summary.metadata_indexes:
                for meta in reader.iter_metadata():
                    report["metadata"][meta.name] = dict(meta.metadata)
    if sample_messages < 0:
        raise ValueError("sample_messages must be nonnegative")
    for msg in islice(iter_messages(path), sample_messages):
        report["samples"].setdefault(msg.topic, {"log_time_ns": msg.log_time_ns,
            "publish_time_ns": msg.publish_time_ns, "value": _brief(msg.msg)})
    report["sample_limit"] = sample_messages
    return report
