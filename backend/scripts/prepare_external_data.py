#!/usr/bin/env python3
"""Download and prepare public English text datasets for the multi-label
threat / manipulation / abuse classifier.

The script writes three UTF-8 CSVs with the exact columns ``text,label,source``
(``label`` is 0 or 1):

    backend/data/external/threat.csv
    backend/data/external/manipulation.csv
    backend/data/external/abuse.csv

Downloaded archives are cached in ``backend/data/external/raw_downloads/`` and
extracted next to them; the whole ``backend/data/external/`` directory is
git-ignored, so no dataset is committed.

Datasets, licenses and source URLs
----------------------------------
1. THREAT - ThreatCore
   URL:   https://raw.githubusercontent.com/DavideBruni/ThreatCore/
          f7c1ce674e790f08bbd668d43a03fea9f47f2f1a/ThreatCore_data.csv
   Repo:  https://github.com/DavideBruni/ThreatCore
   License: Apache-2.0
   Columns used: ``Text`` (preserved verbatim), ``Class``.
   Mapping: ``explicit`` / ``implicit`` -> 1, ``non threat`` -> 0.
   Caveat: the corpus is a re-annotation of several public datasets and
   augments underrepresented classes with LLM-generated examples that were
   manually validated (the ``Origin`` column marks them ``Generated``). The
   synthetic share is reported by the script and the source name is kept as
   ``threatcore`` so the provenance is not hidden.

2. MANIPULATION - SemEval-2020 Task 11 (PTC corpus v2), propaganda techniques
   URL:   https://zenodo.org/records/3952415/files/datasets-v2.tgz?download=1
   Paper: https://aclanthology.org/2020.semeval-1.186/
   License: CC BY 4.0 (Zenodo DOI 10.5281/zenodo.3952415); attribution to the
   PTC authors is required. Only derived, sentence-level binary labels are
   written here.
   Construction: the archive ships 371 fully annotated training articles
   (one sentence per line) plus character-offset span annotations (subtask 1,
   and subtask 2 technique spans which cover the same sentences). A sentence
   is a positive (label 1) if it overlaps at least one annotated propaganda
   span, and a negative (label 0) if it overlaps none. The corpus annotates
   *all* propaganda spans per article, so unannotated sentences are genuine
   negatives by construction rather than arbitrary text. The title line is
   skipped and span text is never invented. The articles were scraped with
   newspaper3k, so they contain website chrome; lines shorter than four
   tokens, fragmentary lines, poll options and obvious site boilerplate
   (privacy/terms, subscribe, "posted with permission", etc.) are removed
   before labelling. This keeps negatives sentence-like instead of teaching
   the classifier HTML/boilerplate artefacts.
   Leakage control: articles are split deterministically into a 80/20
   train/holdout partition (SHA-256 of the article id with a fixed seed).
   Only training articles go into ``manipulation.csv``; the held-out
   articles are written to ``backend/data/external/holdout/manipulation.csv``
   with the same schema. Any text that occurs in both partitions is removed
   from the holdout, so the two files are text-disjoint and article-disjoint
   and can be used for leakage-free evaluation. The article-level audit
   (article id, split, counts, destination file) is written to
   ``backend/data/external/semeval2020_task11_article_index.csv``. The 75
   dev articles are not used because the public archive contains no gold dev
   labels (only a submission template).
   Note: this is news/political-propaganda text, a narrower notion than
   interpersonal manipulation; treat it as a style/technique proxy.

3. ABUSE / HATE - HateXplain
   URL:   https://github.com/hate-alert/HateXplain (commit 01d7422, Data/dataset.json)
   Repo:  https://github.com/hate-alert/HateXplain
   License: MIT
   Construction: each post has three annotator labels; a majority vote is
   used. ``hatespeech`` / ``offensive`` -> 1, ``normal`` -> 0. Three-way
   annotator ties (one vote per class) are dropped instead of guessed.
   Text is reconstructed by joining ``post_tokens`` with spaces. Caveat:
   posts come from Twitter and Gab (social-media domain) and "offensive"
   also covers non-hate offensive language; both are treated as abuse=1 as
   requested. Original posts may be subject to the source platforms' terms.

Usage
-----
    python backend/scripts/prepare_external_data.py
    python backend/scripts/prepare_external_data.py --force-download
    python backend/scripts/prepare_external_data.py --semeval-holdout-fraction 0.0

``--semeval-holdout-fraction 0.0`` emits every training article (no holdout
file); only use it when a separate evaluation set already exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = PROJECT_ROOT / "backend" / "data" / "external"
CACHE_DIR = EXTERNAL_DIR / "raw_downloads"

# Pinned revisions make the download reproducible even if the branches move.
THREATCORE_COMMIT = "f7c1ce674e790f08bbd668d43a03fea9f47f2f1a"
HATEXPLAIN_COMMIT = "01d742279dac941981f53806154481c0e15ee686"
THREATCORE_URL = (
    "https://raw.githubusercontent.com/DavideBruni/ThreatCore/"
    f"{THREATCORE_COMMIT}/ThreatCore_data.csv"
)
SEMEVAL_URL = "https://zenodo.org/records/3952415/files/datasets-v2.tgz?download=1"
HATEXPLAIN_URL = (
    f"https://github.com/hate-alert/HateXplain/archive/{HATEXPLAIN_COMMIT}.zip"
)

# Deterministic article split for SemEval (changing the seed changes splits).
SEMEVAL_SPLIT_SEED = "message-classifier-semeval2020-task11-v1"
SEMEVAL_MIN_TOKENS = 4
MIN_TEXT_CHARS = 10
USER_AGENT = "message-classifier-data-prep/1.0 (research use)"

# Website chrome left over from newspaper3k scraping of the PTC articles.
SEMEVAL_BOILERPLATE_RE = re.compile(
    r"(this field is for validation|you may opt out|"
    r"privacy policy|terms of use|completing this poll|take our poll|"
    r"story continues below|article posted with permission|"
    r"reprinted with permission|originally published by|"
    r"distributed by tribune|all rights reserved|"
    r"^\s*advertisement\s*$|^\s*email\s*\*?\s*$|^\s*comments\b|"
    r"^\s*phone\b|^\s*name\b.*validation)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Download / extraction helpers
# ---------------------------------------------------------------------------
def download(url: str, destination: Path, force: bool = False) -> Path:
    """Download ``url`` to ``destination`` unless a cached copy exists."""
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"  cached: {destination.name} ({destination.stat().st_size:,} bytes)")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response, open(
                destination, "wb"
            ) as handle:
                shutil.copyfileobj(response, handle)
            if destination.stat().st_size == 0:
                raise RuntimeError("downloaded file is empty")
            print(f"  downloaded: {destination.name} ({destination.stat().st_size:,} bytes)")
            return destination
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_error = exc
            print(f"  download attempt {attempt} failed: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download {url}: {last_error}")


def extract_tar(archive: Path, destination: Path, force: bool = False) -> Path:
    marker = destination / ".extracted"
    if marker.exists() and not force:
        print(f"  cached extract: {destination.name}")
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(destination, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(destination)
    marker.touch()
    print(f"  extracted: {destination.name}")
    return destination


def extract_zip(archive: Path, destination: Path, force: bool = False) -> Path:
    marker = destination / ".extracted"
    if marker.exists() and not force:
        print(f"  cached extract: {destination.name}")
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        root = destination.resolve()
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"unsafe path in archive: {member.filename}")
        zf.extractall(destination)
    marker.touch()
    print(f"  extracted: {destination.name}")
    return destination


# ---------------------------------------------------------------------------
# Shared cleaning / reporting
# ---------------------------------------------------------------------------
def finalize(
    frame: pd.DataFrame, source: str, min_chars: int = MIN_TEXT_CHARS
) -> tuple[pd.DataFrame, dict]:
    """Clean, deduplicate, label-check and return (data, stats)."""
    frame = frame.copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(int)
    frame["source"] = source

    original = len(frame)
    empty = int((frame["text"] == "").sum())
    short = int(((frame["text"] != "") & (frame["text"].str.len() < min_chars)).sum())
    frame = frame[(frame["text"] != "") & (frame["text"].str.len() >= min_chars)]

    # Identical texts with different labels are ambiguous: drop them instead
    # of silently letting the first occurrence win.
    label_counts = frame.groupby("text")["label"].nunique()
    ambiguous_texts = set(label_counts[label_counts > 1].index)
    ambiguous = int(frame["text"].isin(ambiguous_texts).sum())
    frame = frame[~frame["text"].isin(ambiguous_texts)]

    before_dedupe = len(frame)
    frame = frame.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    duplicates_removed = before_dedupe - len(frame)

    frame = frame[["text", "label", "source"]]
    stats = {
        "source": source,
        "rows_before_cleaning": original,
        "empty_removed": empty,
        "short_removed": short,
        "ambiguous_label_conflicts_removed": ambiguous,
        "duplicates_removed": duplicates_removed,
        "rows": len(frame),
        "label_counts": frame["label"].value_counts().sort_index().to_dict(),
    }
    return frame, stats


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", columns=["text", "label", "source"])


def print_dataset_report(dataset: str, frame: pd.DataFrame, stats: dict) -> None:
    labels = stats["label_counts"]
    pos = labels.get(1, 0)
    neg = labels.get(0, 0)
    ratio = (pos / len(frame)) if len(frame) else 0.0
    print(f"\n[{dataset}]")
    print(f"  rows: {len(frame):,}  (positive={pos:,}, negative={neg:,}, pos_share={ratio:.1%})")
    print(
        "  removed:"
        f" empty={stats['empty_removed']:,}"
        f" short(<{MIN_TEXT_CHARS} chars)={stats['short_removed']:,}"
        f" duplicate={stats['duplicates_removed']:,}"
        f" ambiguous-label={stats['ambiguous_label_conflicts_removed']:,}"
    )
    print(
        "  sources: "
        + ", ".join(
            f"{name}={count:,}"
            for name, count in frame["source"].value_counts().items()
        )
    )
    if "chrome_or_fragments_removed" in stats:
        print(f"  website chrome/fragments dropped: {stats['chrome_or_fragments_removed']:,}")
    if "annotator_ties_dropped" in stats:
        print(f"  three-way annotator ties dropped: {stats['annotator_ties_dropped']:,}")
    if "train_text_overlap_removed" in stats:
        print(
            "  texts also present in the train partition removed:"
            f" {stats['train_text_overlap_removed']:,}"
        )
    samples = frame.sample(n=min(2, len(frame)), random_state=42)
    for _, row in samples.iterrows():
        text = re.sub(r"\s+", " ", str(row["text"]))[:160]
        print(f"  sample label={row['label']}: {text}")


# ---------------------------------------------------------------------------
# 1. ThreatCore -> threat.csv
# ---------------------------------------------------------------------------
def build_threat(cache_dir: Path, force: bool) -> tuple[pd.DataFrame, dict]:
    print("\n== ThreatCore (threat) ==")
    csv_path = download(THREATCORE_URL, cache_dir / "ThreatCore_data.csv", force=force)
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    missing = {"Text", "Class"} - set(raw.columns)
    if missing:
        raise ValueError(f"ThreatCore is missing columns: {sorted(missing)}")

    class_map = {
        "explicit": 1,
        "implicit": 1,
        "explicit threat": 1,
        "implicit threat": 1,
        "non threat": 0,
        "non-threat": 0,
        "nonthreat": 0,
    }
    normalized = raw["Class"].str.strip().str.lower()
    unknown = sorted(set(normalized) - set(class_map))
    if unknown:
        raise ValueError(f"unexpected ThreatCore Class values: {unknown}")

    origin = raw.get("Origin", pd.Series("", index=raw.index)).fillna("").str.strip()
    origin_counts = origin.value_counts().to_dict()
    labels = normalized.map(class_map).astype(int)
    positive_origins = origin[labels == 1].value_counts().to_dict()
    frame = pd.DataFrame({"text": raw["Text"], "label": labels})
    frame, stats = finalize(frame, source="threatcore")
    stats["origin_counts"] = origin_counts
    stats["positive_origin_counts"] = positive_origins
    print(f"  origin distribution (before cleaning): {origin_counts}")
    print(f"  positive origin distribution: {positive_origins}")
    return frame, stats


# ---------------------------------------------------------------------------
# 2. SemEval-2020 Task 11 -> manipulation.csv
# ---------------------------------------------------------------------------
def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, content) for each line, offsets in the full text."""
    out: list[tuple[int, int, str]] = []
    position = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        out.append((position, position + len(content), content))
        position += len(line)
    return out


def _is_sentence_like(text: str) -> bool:
    """Reject website chrome and sentence-splitter fragments."""
    stripped = text.strip()
    if len(stripped.split()) < SEMEVAL_MIN_TOKENS:
        return False
    if not re.search(r"[A-Za-z]", stripped):
        return False
    if stripped.startswith("*") or re.fullmatch(r"[\W_]+", stripped):
        return False
    return SEMEVAL_BOILERPLATE_RE.search(stripped) is None


def _read_span_offsets(path: Path) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            spans.append((int(parts[-2]), int(parts[-1])))
    return spans


def _article_split(article_id: str, holdout_fraction: float) -> str:
    digest = hashlib.sha256(
        f"{SEMEVAL_SPLIT_SEED}:{article_id}".encode()
    ).digest()
    bucket = int.from_bytes(digest[:4], "big") / 2**32
    return "train" if bucket < (1.0 - holdout_fraction) else "holdout"


def build_manipulation(
    cache_dir: Path, force: bool, holdout_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("\n== SemEval-2020 Task 11 / PTC v2 (manipulation) ==")
    archive = download(SEMEVAL_URL, cache_dir / "datasets-v2.tgz", force=force)
    extracted = extract_tar(archive, cache_dir / "semeval2020_task11", force=force)
    data_root = extracted / "datasets"
    articles_dir = data_root / "train-articles"
    spans_dir = data_root / "train-labels-task1-span-identification"
    if not articles_dir.is_dir() or not spans_dir.is_dir():
        raise FileNotFoundError(
            f"unexpected SemEval archive layout under {extracted}"
        )

    records: list[dict] = []
    audit: list[dict] = []
    split_counts = {"train": 0, "holdout": 0}
    chrome_or_fragments = {"train": 0, "holdout": 0}

    for article_path in sorted(articles_dir.glob("*.txt")):
        article_id = article_path.stem
        split = _article_split(article_id, holdout_fraction)
        split_counts[split] += 1
        text = article_path.read_text(encoding="utf-8")
        lines = _sentence_spans(text)
        span_path = spans_dir / f"{article_id}.task1-SI.labels"
        if not span_path.exists():
            raise FileNotFoundError(f"missing span annotations: {span_path}")
        spans = _read_span_offsets(span_path)

        n_positive = 0
        n_negative = 0
        for index, (start, end, content) in enumerate(lines):
            if index == 0:  # title line, not annotated article content
                continue
            sentence = content.strip()
            if not sentence:
                continue
            if not _is_sentence_like(sentence):
                chrome_or_fragments[split] += 1
                continue
            is_propaganda = any(
                start < span_end and span_start < end for span_start, span_end in spans
            )
            if is_propaganda:
                n_positive += 1
            else:
                n_negative += 1
            records.append(
                {
                    "text": sentence,
                    "label": 1 if is_propaganda else 0,
                    "article_id": article_id,
                    "partition": split,
                }
            )
        audit.append(
            {
                "article_id": article_id,
                "split": split,
                "sentences": n_positive + n_negative,
                "positives": n_positive,
                "negatives": n_negative,
                "output": (
                    "holdout/manipulation.csv"
                    if split == "holdout"
                    else "manipulation.csv"
                ),
            }
        )

    print(
        f"  articles: train={split_counts['train']:,}, "
        f"holdout={split_counts['holdout']:,} "
        f"(holdout fraction={holdout_fraction:.2f})"
    )
    print(
        "  chrome/fragment lines removed:"
        f" train={chrome_or_fragments['train']:,},"
        f" holdout={chrome_or_fragments['holdout']:,}"
    )
    print(
        "  sentences before cleaning:"
        f" train={sum(r['partition'] == 'train' for r in records):,},"
        f" holdout={sum(r['partition'] == 'holdout' for r in records):,}"
    )

    audit_frame = pd.DataFrame(audit).sort_values("article_id")
    audit_path = EXTERNAL_DIR / "semeval2020_task11_article_index.csv"
    audit_frame.to_csv(audit_path, index=False, encoding="utf-8")
    print(f"  article audit written: {audit_path.relative_to(PROJECT_ROOT)}")

    frame = pd.DataFrame(records)
    train = frame[frame["partition"] == "train"].drop(columns="partition")
    holdout = frame[frame["partition"] == "holdout"].drop(columns="partition")
    train, stats = finalize(train, source="semeval2020_task11")
    holdout, holdout_stats = finalize(holdout, source="semeval2020_task11")

    # Guarantee the two files do not share a single text: a sentence that
    # occurs in both partitions would leak into the evaluation set.
    overlap = int(holdout["text"].isin(set(train["text"])).sum())
    if overlap:
        holdout = holdout[~holdout["text"].isin(set(train["text"]))].reset_index(
            drop=True
        )
    holdout_stats["rows"] = len(holdout)
    holdout_stats["label_counts"] = (
        holdout["label"].value_counts().sort_index().to_dict()
    )
    holdout_stats["train_text_overlap_removed"] = overlap

    stats["articles_train"] = split_counts["train"]
    stats["articles_holdout"] = split_counts["holdout"]
    stats["holdout_fraction"] = holdout_fraction
    stats["chrome_or_fragments_removed"] = chrome_or_fragments["train"]
    stats["holdout"] = holdout_stats
    return train, holdout, stats


# ---------------------------------------------------------------------------
# 3. HateXplain -> abuse.csv
# ---------------------------------------------------------------------------
def build_abuse(cache_dir: Path, force: bool) -> tuple[pd.DataFrame, dict]:
    print("\n== HateXplain (abuse) ==")
    archive = download(HATEXPLAIN_URL, cache_dir / "HateXplain-master.zip", force=force)
    extracted = extract_zip(archive, cache_dir / "hatexplain", force=force)
    dataset_path = extracted / "HateXplain-master" / "Data" / "dataset.json"
    if not dataset_path.exists():
        matches = list(extracted.rglob("dataset.json"))
        if not matches:
            raise FileNotFoundError(f"dataset.json not found under {extracted}")
        dataset_path = matches[0]

    with open(dataset_path, encoding="utf-8") as handle:
        raw = json.load(handle)

    records: list[dict] = []
    dropped_ties = 0
    for post in raw.values():
        votes: dict[str, int] = {}
        for annotation in post.get("annotators", []):
            label = str(annotation.get("label", "")).strip().lower()
            votes[label] = votes.get(label, 0) + 1
        if not votes:
            continue
        ranked = sorted(votes.items(), key=lambda item: item[1], reverse=True)
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            dropped_ties += 1
            continue
        majority = ranked[0][0]
        if majority in {"hatespeech", "offensive"}:
            label = 1
        elif majority == "normal":
            label = 0
        else:
            raise ValueError(f"unexpected HateXplain label: {majority!r}")

        text = " ".join(str(token) for token in post.get("post_tokens", []))
        records.append({"text": text, "label": label})

    print(f"  posts: {len(raw):,}, three-way annotator ties dropped: {dropped_ties:,}")
    frame = pd.DataFrame(records)
    frame, stats = finalize(frame, source="hatexplain")
    stats["annotator_ties_dropped"] = dropped_ties
    return frame, stats


# ---------------------------------------------------------------------------
# Verification / main
# ---------------------------------------------------------------------------
def verify_output(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        dtype={"text": str, "label": "int64", "source": str},
        keep_default_na=False,
    )
    if list(frame.columns) != ["text", "label", "source"]:
        raise ValueError(f"{path.name}: unexpected columns {list(frame.columns)}")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError(f"{path.name}: labels must be 0 or 1")
    if frame["text"].isna().any() or (frame["text"].str.strip() == "").any():
        raise ValueError(f"{path.name}: contains empty text")
    if frame["text"].duplicated().any():
        raise ValueError(f"{path.name}: contains duplicate text")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="re-download and re-extract everything, ignoring the cache",
    )
    parser.add_argument(
        "--semeval-holdout-fraction",
        type=float,
        default=0.2,
        help=(
            "fraction of SemEval articles kept out of manipulation.csv and "
            "written to holdout/manipulation.csv (default 0.2, article-level "
            "deterministic split)"
        ),
    )
    parser.add_argument(
        "--skip-hatexplain",
        action="store_true",
        help="do not build abuse.csv",
    )
    args = parser.parse_args()

    if not 0.0 <= args.semeval_holdout_fraction < 1.0:
        parser.error("--semeval-holdout-fraction must be in [0, 1)")

    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    built: list[tuple[str, Path, pd.DataFrame, dict]] = []
    holdout_artifact: tuple[Path, pd.DataFrame, dict, pd.DataFrame] | None = None
    failures: list[str] = []

    try:
        frame, stats = build_threat(CACHE_DIR, force=args.force_download)
        path = EXTERNAL_DIR / "threat.csv"
        write_csv(frame, path)
        built.append(("threat", path, frame, stats))
    except Exception as exc:  # noqa: BLE001 - report and continue
        failures.append(f"threat: {exc}")
        print(f"  FAILED to build threat.csv: {exc}", file=sys.stderr)

    try:
        frame, holdout_frame, stats = build_manipulation(
            CACHE_DIR,
            force=args.force_download,
            holdout_fraction=args.semeval_holdout_fraction,
        )
        path = EXTERNAL_DIR / "manipulation.csv"
        write_csv(frame, path)
        built.append(("manipulation", path, frame, stats))
        if len(holdout_frame):
            holdout_path = EXTERNAL_DIR / "holdout" / "manipulation.csv"
            write_csv(holdout_frame, holdout_path)
            holdout_artifact = (holdout_path, holdout_frame, stats["holdout"], frame)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"manipulation: {exc}")
        print(f"  FAILED to build manipulation.csv: {exc}", file=sys.stderr)

    if args.skip_hatexplain:
        print("\n== HateXplain (abuse): skipped by request ==")
    else:
        try:
            frame, stats = build_abuse(CACHE_DIR, force=args.force_download)
            path = EXTERNAL_DIR / "abuse.csv"
            write_csv(frame, path)
            built.append(("abuse", path, frame, stats))
        except Exception as exc:  # noqa: BLE001
            failures.append(f"abuse: {exc}")
            print(f"  FAILED to build abuse.csv: {exc}", file=sys.stderr)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, path, frame, stats in built:
        print_dataset_report(name, frame, stats)
        print(f"  file: {path.relative_to(PROJECT_ROOT)}")
        verified = verify_output(path)
        assert len(verified) == len(frame)

    if holdout_artifact is not None:
        holdout_path, holdout_frame, holdout_stats, train_frame = holdout_artifact
        print_dataset_report(
            "manipulation_holdout (leakage-free evaluation)", holdout_frame, holdout_stats
        )
        print(f"  file: {holdout_path.relative_to(PROJECT_ROOT)}")
        verified_holdout = verify_output(holdout_path)
        overlap = set(verified_holdout["text"]) & set(train_frame["text"])
        if overlap:
            raise AssertionError(
                f"holdout shares {len(overlap)} texts with manipulation.csv"
            )
        print("  text overlap with manipulation.csv: 0")

    print("\nCombined label totals:")
    for name, _, frame, _ in built:
        print(f"  {name}: {len(frame):,} rows")

    if failures:
        print("\nFAILURES:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
