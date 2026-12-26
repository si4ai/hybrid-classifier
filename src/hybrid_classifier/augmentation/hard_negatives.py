"""targeted hard-negative, paraphrase, and boundary-case generator with train-only safety.

generates synthetic examples targeted at weak classes, confusion pairs, and gray-zone
escalations. reuses the OpenAI-compatible outbound HTTP adapter interface from
hybrid_classifier.judges and provides deterministic dry-run and callable providers for
offline previews and unit tests.

safety invariant: every generated example carries strict provenance metadata
(source, generator_model, target_class, confused_with, verified=False,
split_policy="train_only") and is strictly forbidden from entering eval, heldout, or
test splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import socket
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable
import urllib.error
import urllib.request

from hybrid_classifier.config.schema import JudgeConfig
from hybrid_classifier.judges.base import PostSendError, PreSendError
from hybrid_classifier.judges.openai_compatible import OpenAICompatibleJudge
from hybrid_classifier.loop.curate import CuratedSplit, LabeledRow, SplitLeakError, content_fingerprint
from hybrid_classifier.models import Item

VALID_AUGMENTATION_KINDS: tuple[str, ...] = (
    "hard_negative",
    "paraphrase",
    "boundary",
)

SYNTHETIC_SOURCE = "synthetic_hard_negative"

SYNTHETIC_SOURCES: frozenset[str] = frozenset(
    {
        "synthetic_hard_negative",
        "synthetic_paraphrase",
        "synthetic_boundary",
    }
)


class SyntheticInEvalError(SplitLeakError):
    """raised when a synthetic row is found in an eval, heldout, or test split."""


@dataclass(frozen=True)
class SyntheticExample:
    """one generated synthetic training row with mandatory provenance metadata."""

    id: str
    text: str
    labels: tuple[str, ...]
    group: str
    source: str = SYNTHETIC_SOURCE
    generator_model: str = ""
    target_class: str = ""
    confused_with: str = ""
    kind: str = "hard_negative"
    verified: bool = False
    rationale: str = ""

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("synthetic example text must be non-empty")
        if self.kind not in VALID_AUGMENTATION_KINDS:
            raise ValueError(
                f"unknown augmentation kind {self.kind!r}; "
                f"valid options: {list(VALID_AUGMENTATION_KINDS)}"
            )
        if self.source not in SYNTHETIC_SOURCES:
            raise ValueError(
                f"synthetic example source {self.source!r} must be one of "
                f"{sorted(SYNTHETIC_SOURCES)}"
            )

    def metadata(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "generator_model": self.generator_model,
            "target_class": self.target_class,
            "confused_with": self.confused_with,
            "kind": self.kind,
            "verified": bool(self.verified),
            "rationale": self.rationale,
            "split_policy": "train_only",
            "synthetic": True,
        }

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "labels": list(self.labels),
            "group": self.group,
            "metadata": self.metadata(),
        }

    def to_labeled_row(self) -> LabeledRow:
        return LabeledRow(
            item=Item(id=self.id, text=self.text, metadata=self.metadata()),
            labels=self.labels,
            group=self.group,
        )


def is_synthetic_record(record: dict[str, Any]) -> bool:
    """return True when a raw JSONL record carries synthetic provenance."""

    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    src = str(meta.get("source", record.get("source", "")) or "")
    if src in SYNTHETIC_SOURCES:
        return True
    if bool(meta.get("synthetic", False)) or bool(record.get("synthetic", False)):
        return True
    if str(meta.get("split_policy", record.get("split_policy", "")) or "") == "train_only":
        return True
    return False


def is_synthetic_row(row: LabeledRow) -> bool:
    """return True when a LabeledRow carries synthetic provenance."""

    meta = row.item.metadata if isinstance(row.item.metadata, dict) else {}
    src = str(meta.get("source", "") or "")
    if src in SYNTHETIC_SOURCES:
        return True
    if bool(meta.get("synthetic", False)):
        return True
    if str(meta.get("split_policy", "") or "") == "train_only":
        return True
    return False


def assert_no_synthetic_in_eval(
    rows: Sequence[LabeledRow | Mapping[str, Any]],
    *,
    split_name: str = "eval",
) -> None:
    """hard invariant: synthetic rows must never appear in eval, heldout, or test splits."""

    offenders: list[str] = []
    for row in rows:
        if isinstance(row, LabeledRow):
            if is_synthetic_row(row):
                offenders.append(row.item.id)
        elif isinstance(row, Mapping):
            if is_synthetic_record(dict(row)):
                offenders.append(str(row.get("id", "")))
    if offenders:
        raise SyntheticInEvalError(
            f"synthetic rows are forbidden in {split_name!r} split "
            f"(train-only invariant violated by {len(offenders)} row(s): "
            f"{offenders[:5]})"
        )


def merge_synthetic_into_train(
    train_rows: Sequence[LabeledRow],
    synthetic_rows: Sequence[LabeledRow],
    *,
    eval_rows: Sequence[LabeledRow] = (),
    test_rows: Sequence[LabeledRow] = (),
) -> list[LabeledRow]:
    """append synthetic rows strictly to train after enforcing eval/test safety invariants.

    checks that eval_rows and test_rows contain zero synthetic rows, and drops any
    synthetic candidate whose id or content hash collides with train, eval, or test.
    """

    assert_no_synthetic_in_eval(eval_rows, split_name="eval")
    assert_no_synthetic_in_eval(test_rows, split_name="test")

    blocked_ids = {r.item.id for r in train_rows} | {r.item.id for r in eval_rows} | {r.item.id for r in test_rows}
    blocked_fps = (
        {content_fingerprint(r) for r in train_rows}
        | {content_fingerprint(r) for r in eval_rows}
        | {content_fingerprint(r) for r in test_rows}
    )

    merged = list(train_rows)
    for row in synthetic_rows:
        fp = content_fingerprint(row)
        if row.item.id in blocked_ids or fp in blocked_fps:
            continue
        blocked_ids.add(row.item.id)
        blocked_fps.add(fp)
        merged.append(row)
    return merged


def build_augmented_split(
    split: CuratedSplit,
    synthetic_rows: Sequence[LabeledRow],
) -> CuratedSplit:
    """return a new CuratedSplit with synthetic rows added exclusively to train."""

    assert_no_synthetic_in_eval(split.heldout, split_name="heldout")
    augmented_train = merge_synthetic_into_train(
        split.train,
        synthetic_rows,
        eval_rows=split.heldout,
    )
    return CuratedSplit(
        classifier=split.classifier,
        train=tuple(augmented_train),
        heldout=split.heldout,
        dropped_duplicates=split.dropped_duplicates,
        split_method=f"{split.split_method}+synthetic_train",
    )


@dataclass(frozen=True)
class AugmentationTarget:
    """describes which weak classes, confusion pairs, or gray-zone examples to target."""

    classifier: str
    valid_labels: tuple[str, ...]
    weak_classes: tuple[str, ...] = ()
    confusion_pairs: tuple[tuple[str, str], ...] = ()
    gray_zone_examples: tuple[dict[str, Any], ...] = ()
    kinds: tuple[str, ...] = ("hard_negative",)
    count_per_target: int = 3
    seed: int = 0

    def validate(self) -> None:
        if not self.classifier:
            raise ValueError("classifier must be non-empty")
        if self.count_per_target <= 0:
            raise ValueError("count_per_target must be positive")
        for kind in self.kinds:
            if kind not in VALID_AUGMENTATION_KINDS:
                raise ValueError(
                    f"unknown augmentation kind {kind!r}; "
                    f"valid options: {list(VALID_AUGMENTATION_KINDS)}"
                )
        if not (self.weak_classes or self.confusion_pairs or self.gray_zone_examples):
            raise ValueError(
                "at least one of weak_classes, confusion_pairs, or gray_zone_examples is required"
            )


@dataclass(frozen=True)
class AugmentationRequest:
    """one focused generation prompt request for a single target and kind."""

    classifier: str
    valid_labels: tuple[str, ...]
    target_class: str
    confused_with: str
    kind: str
    count: int
    seed_texts: tuple[str, ...] = ()
    seed: int = 0


def build_hard_negative_prompt(request: AugmentationRequest) -> str:
    """build a compact JSON generation prompt for hard negatives, paraphrases, or boundaries."""

    lines = [
        "Return a JSON object with key 'examples' containing a list of objects.",
        "Each object must have keys: text (string), labels (list of strings), rationale (string).",
        f"Classifier: {request.classifier}",
        f"valid labels: {list(request.valid_labels)}",
        f"generation kind: {request.kind}",
        f"Target class: {request.target_class}",
        f"requested count: {request.count}",
    ]
    if request.confused_with:
        lines.append(f"confused with: {request.confused_with}")
    if request.kind == "hard_negative":
        lines.append(
            "generate realistic hard negative examples that superficially resemble "
            f"{request.confused_with or 'another class'} but truly belong to "
            f"{request.target_class!r} (or exclude {request.confused_with!r})."
        )
    elif request.kind == "paraphrase":
        lines.append(
            f"generate diverse paraphrases that clearly belong to {request.target_class!r} "
            "using different vocabulary and structure."
        )
    else:
        lines.append(
            f"generate near-miss boundary cases between {request.target_class!r} and "
            f"{request.confused_with or 'neighboring classes'} with clear ground-truth labels."
        )
    if request.seed_texts:
        lines.append("Seed examples:")
        for idx, txt in enumerate(request.seed_texts[:5], start=1):
            lines.append(f"{idx}. {txt[:240]}")
    return "\n".join(lines)


@runtime_checkable
class AugmentationProvider(Protocol):
    """provider interface returning raw candidate dicts for one AugmentationRequest."""

    model_name: str

    def generate(self, request: AugmentationRequest) -> list[dict[str, Any]]: ...


class DryRunAugmenter:
    """deterministic offline provider for --dry-run and CI verification."""

    def __init__(self, model_name: str = "dry-run") -> None:
        self.model_name = model_name

    def generate(self, request: AugmentationRequest) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        target = request.target_class or (request.valid_labels[0] if request.valid_labels else "unknown")
        confused = request.confused_with or "other"
        seed_hint = request.seed_texts[0][:80] if request.seed_texts else ""
        for idx in range(1, request.count + 1):
            if request.kind == "hard_negative":
                text = (
                    f"[dry-run hard_negative #{idx} seed={request.seed}] "
                    f"example resembling {confused} cues while strictly belonging to {target}"
                )
                rationale = f"hard negative contrasting {target} against {confused}"
                labels = [target] if target in request.valid_labels else []
            elif request.kind == "paraphrase":
                text = (
                    f"[dry-run paraphrase #{idx} seed={request.seed}] "
                    f"alternate phrasing for {target} class"
                )
                rationale = f"paraphrase strengthening weak class {target}"
                labels = [target] if target in request.valid_labels else []
            else:
                text = (
                    f"[dry-run boundary #{idx} seed={request.seed}] "
                    f"near-miss boundary case between {target} and {confused}"
                )
                rationale = f"boundary probe between {target} and {confused}"
                labels = [target] if target in request.valid_labels else []
            if seed_hint:
                text = f"{text} (ref: {seed_hint})"
            out.append({"text": text, "labels": labels, "rationale": rationale})
        return out


class CallableAugmenter:
    """mockable provider wrapping a python callable for unit tests."""

    def __init__(
        self,
        fn: Callable[[str, AugmentationRequest], Sequence[dict[str, Any]]],
        *,
        model_name: str = "mock-llm",
    ) -> None:
        self._fn = fn
        self.model_name = model_name

    def generate(self, request: AugmentationRequest) -> list[dict[str, Any]]:
        prompt = build_hard_negative_prompt(request)
        return [dict(item) for item in self._fn(prompt, request)]


class OpenAICompatibleAugmenter:
    """reuses the OpenAI-compatible HTTP chat-completions interface from judges."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 30.0,
        max_tokens: int | None = None,
        transport: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> None:
        if not endpoint:
            raise ValueError("endpoint must be non-empty")
        if not model:
            raise ValueError("model must be non-empty")
        self.endpoint = endpoint
        self.model_name = model
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self._transport = transport

    @classmethod
    def from_judge_config(
        cls,
        judge_cfg: JudgeConfig,
        *,
        transport: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> "OpenAICompatibleAugmenter":
        if not judge_cfg.endpoint or not judge_cfg.model:
            raise ValueError(
                "judge config requires non-empty endpoint and model for live augmentation; "
                "pass --dry-run to preview offline without an LLM endpoint"
            )
        return cls(
            endpoint=judge_cfg.endpoint,
            model=judge_cfg.model,
            api_key_env=judge_cfg.api_key_env,
            timeout_s=judge_cfg.timeout_s,
            max_tokens=judge_cfg.max_tokens,
            transport=transport,
        )

    @classmethod
    def from_judge(cls, judge: OpenAICompatibleJudge) -> "OpenAICompatibleAugmenter":
        return cls(
            endpoint=judge.endpoint,
            model=judge.model,
            api_key_env=judge.api_key_env,
            timeout_s=judge.timeout_s,
            max_tokens=judge.max_tokens,
            transport=judge._transport,
        )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            if self._transport is not None:
                raw_bytes = self._transport(req, self.timeout_s)
            else:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                raise PostSendError("http_4xx", f"HTTP {exc.code}", actual_tokens=0) from exc
            raise PostSendError("http_5xx", f"HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise PostSendError("timeout_post_send", str(exc)) from exc
            raise PreSendError("connect_error", str(exc)) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise PostSendError("timeout_post_send", str(exc)) from exc
        except ConnectionError as exc:
            raise PreSendError("connect_error", str(exc)) from exc

        try:
            return json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise PostSendError("malformed_response", f"invalid JSON response: {exc}") from exc

    def generate(self, request: AugmentationRequest) -> list[dict[str, Any]]:
        prompt = build_hard_negative_prompt(request)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.4,
            "messages": [
                {
                    "role": "system",
                    "content": "You generate targeted synthetic training examples as strict JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = int(self.max_tokens)

        resp = self._post(payload)
        try:
            content = resp["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except Exception as exc:
            raise PostSendError(
                "malformed_response",
                f"malformed augmentation payload: {exc}",
            ) from exc

        if isinstance(parsed, dict) and isinstance(parsed.get("examples"), list):
            return [dict(item) for item in parsed["examples"] if isinstance(item, dict)]
        if isinstance(parsed, list):
            return [dict(item) for item in parsed if isinstance(item, dict)]
        raise PostSendError("malformed_response", "expected JSON list or object with 'examples'")


@dataclass(frozen=True)
class AugmentationReport:
    """summary of one synthetic hard-negative generation run."""

    classifier: str
    generator_model: str
    dry_run: bool
    examples: tuple[SyntheticExample, ...]
    skipped_duplicates: int = 0
    skipped_invalid: int = 0
    requests_sent: int = 0
    target_counts: dict[str, int] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "classifier": self.classifier,
            "generator_model": self.generator_model,
            "dry_run": self.dry_run,
            "generated": len(self.examples),
            "skipped_duplicates": self.skipped_duplicates,
            "skipped_invalid": self.skipped_invalid,
            "requests_sent": self.requests_sent,
            "target_counts": dict(self.target_counts),
            "split_policy": "train_only",
            "verified": False,
        }


class HardNegativeGenerator:
    """generates targeted hard negatives, paraphrases, and boundary cases for train splits."""

    def __init__(self, provider: AugmentationProvider) -> None:
        self.provider = provider

    def _build_requests(
        self,
        target: AugmentationTarget,
        seed_rows: Sequence[LabeledRow],
    ) -> list[AugmentationRequest]:
        by_label: dict[str, list[str]] = {}
        for row in seed_rows:
            for lbl in row.labels:
                by_label.setdefault(lbl, []).append(row.item.text)

        requests: list[AugmentationRequest] = []
        for target_cls, confused in target.confusion_pairs:
            seeds = tuple(by_label.get(target_cls, [])[:3])
            for kind in target.kinds:
                requests.append(
                    AugmentationRequest(
                        classifier=target.classifier,
                        valid_labels=target.valid_labels,
                        target_class=target_cls,
                        confused_with=confused,
                        kind=kind,
                        count=target.count_per_target,
                        seed_texts=seeds,
                        seed=target.seed,
                    )
                )

        for weak_cls in target.weak_classes:
            seeds = tuple(by_label.get(weak_cls, [])[:3])
            for kind in target.kinds:
                requests.append(
                    AugmentationRequest(
                        classifier=target.classifier,
                        valid_labels=target.valid_labels,
                        target_class=weak_cls,
                        confused_with="",
                        kind=kind,
                        count=target.count_per_target,
                        seed_texts=seeds,
                        seed=target.seed,
                    )
                )

        if target.gray_zone_examples:
            gray_texts = tuple(
                str(ex.get("text", "")).strip()
                for ex in target.gray_zone_examples
                if str(ex.get("text", "")).strip()
            )
            if gray_texts:
                default_cls = target.weak_classes[0] if target.weak_classes else (
                    target.valid_labels[0] if target.valid_labels else ""
                )
                for kind in target.kinds:
                    requests.append(
                        AugmentationRequest(
                            classifier=target.classifier,
                            valid_labels=target.valid_labels,
                            target_class=default_cls,
                            confused_with="gray_zone",
                            kind=kind,
                            count=target.count_per_target,
                            seed_texts=gray_texts[:5],
                            seed=target.seed,
                        )
                    )
        return requests

    def generate(
        self,
        target: AugmentationTarget,
        *,
        seed_rows: Sequence[LabeledRow] = (),
        blocked_rows: Sequence[LabeledRow] = (),
        dry_run: bool = False,
    ) -> AugmentationReport:
        """generate train-only synthetic examples with strict provenance and dedup."""

        target.validate()
        assert_no_synthetic_in_eval(blocked_rows, split_name="eval")

        provider: AugmentationProvider = (
            DryRunAugmenter() if dry_run else self.provider
        )
        requests = self._build_requests(target, seed_rows)

        seen_shas = {
            hashlib.sha256(r.item.text.encode("utf-8")).hexdigest()
            for r in (*seed_rows, *blocked_rows)
            if r.item.text.strip()
        }
        valid_set = set(target.valid_labels)
        examples: list[SyntheticExample] = []
        skipped_dups = 0
        skipped_invalid = 0
        target_counts: dict[str, int] = {}

        for req in requests:
            raw_items = provider.generate(req)
            for item in raw_items:
                text = str(item.get("text", "")).strip()
                if not text:
                    skipped_invalid += 1
                    continue
                sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if sha in seen_shas:
                    skipped_dups += 1
                    continue
                seen_shas.add(sha)

                raw_labels = item.get("labels")
                if isinstance(raw_labels, list):
                    labels = tuple(
                        str(lbl)
                        for lbl in raw_labels
                        if not valid_set or str(lbl) in valid_set
                    )
                else:
                    labels = (req.target_class,) if (req.target_class and (not valid_set or req.target_class in valid_set)) else ()

                ex_id = f"syn-{req.kind}-{sha[:12]}"
                group = f"synthetic:{req.target_class or 'gray'}:{req.confused_with or 'none'}"
                ex = SyntheticExample(
                    id=ex_id,
                    text=text,
                    labels=labels,
                    group=group,
                    source=SYNTHETIC_SOURCE,
                    generator_model=provider.model_name,
                    target_class=req.target_class,
                    confused_with=req.confused_with,
                    kind=req.kind,
                    # always False at generation time until judge or human verified.
                    verified=False,
                    rationale=str(item.get("rationale", "")),
                )
                examples.append(ex)
                key = f"{req.target_class}:{req.confused_with}" if req.confused_with else req.target_class
                target_counts[key] = target_counts.get(key, 0) + 1

        return AugmentationReport(
            classifier=target.classifier,
            generator_model=provider.model_name,
            dry_run=dry_run,
            examples=tuple(examples),
            skipped_duplicates=skipped_dups,
            skipped_invalid=skipped_invalid,
            requests_sent=len(requests),
            target_counts=target_counts,
        )


DataAugmenter = HardNegativeGenerator


def load_gray_zone_examples(path: str | Path) -> list[dict[str, Any]]:
    """load gray-zone / escalation JSONL records as augmentation seed dicts."""

    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if isinstance(rec, dict):
                out.append(rec)
    return out


def write_synthetic_jsonl(
    path: str | Path,
    examples: Iterable[SyntheticExample],
) -> int:
    """write synthetic examples as JSONL with full provenance metadata."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_record(), sort_keys=True) + "\n")
            count += 1
    return count
