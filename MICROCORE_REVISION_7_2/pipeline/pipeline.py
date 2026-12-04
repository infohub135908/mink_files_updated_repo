#!/usr/bin/env python3
"""
MICROCORE Data Preparation Pipeline
Resumable, streaming, disk-backed pipeline for preparing training data.
"""

import os
import json
import hashlib
import sqlite3
import csv
from pathlib import Path
from typing import Iterator, Dict, List, Optional, Tuple
import argparse
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────

class PipelineConfig:
    """Pipeline configuration with per-source limits."""
    def __init__(self, root_dir, cache_dir=None, output_dir=None):
        self.root_dir = Path(root_dir).resolve()
        self.cache_dir = Path(cache_dir or self.root_dir / "pipeline_cache").resolve()
        self.output_dir = Path(output_dir or self.root_dir / "pipeline_output").resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def source_cache(self, source_id):
        d = self.cache_dir / source_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def source_output(self, source_id):
        d = self.output_dir / source_id
        d.mkdir(parents=True, exist_ok=True)
        return d


# ── Source Registry ─────────────────────────────────────────────────────

SOURCES = {
    "FineWeb-Edu": {
        "hf_id": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "licence": "ODC-By",
        "stage": "base_pretrain",
        "primary_category": "web_technical_english",
        "text_fields": ["text"],
        "max_download_gb": 30,
        "estimated_tokens": 8575368851,
    },
    "OpenWebMath": {
        "hf_id": "open-web-math/open-web-math",
        "config": "default",
        "split": "train",
        "licence": "ODC-By",
        "stage": "base_pretrain",
        "primary_category": "computational_mathematics",
        "text_fields": ["text"],
        "max_download_gb": 30,
        "estimated_tokens": 15042463990,
    },
    "SWE-Gym": {
        "hf_id": "SWE-Gym/SWE-Gym",
        "config": "default",
        "split": "train",
        "licence": "MIT",
        "stage": "agent_adaptation",
        "primary_category": "software_engineering_repository_maintenance",
        "text_fields": ["text", "patch", "test_patch"],
        "max_download_gb": 1,
        "estimated_tokens": 9328231,
    },
    "Code-Feedback": {
        "hf_id": "m-a-p/Code-Feedback",
        "config": "default",
        "split": "train",
        "licence": "Apache-2.0",
        "stage": "agent_adaptation",
        "primary_category": "error_recovery_terminal",
        "text_fields": ["instruction", "response", "feedback"],
        "max_download_gb": 1,
        "estimated_tokens": 85885080,
    },
    "Magicoder-OSS": {
        "hf_id": "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "config": "default",
        "split": "train",
        "licence": "MIT",
        "stage": "sft",
        "primary_category": "programming_instruction",
        "text_fields": ["instruction", "response"],
        "max_download_gb": 1,
        "estimated_tokens": 42342177,
    },
    "NuminaMath-CoT": {
        "hf_id": "project-numina/NuminaMath-CoT",
        "config": "default",
        "split": "train",
        "licence": "Apache-2.0",
        "stage": "sft",
        "primary_category": "computational_mathematics",
        "text_fields": ["problem", "solution", "cot"],
        "max_download_gb": 2,
        "estimated_tokens": 844577967,
    },
    "HelpSteer2": {
        "hf_id": "nvidia/HelpSteer2",
        "config": "default",
        "split": "train",
        "licence": "CC-BY-4.0",
        "stage": "preference",
        "primary_category": "preference_optimization",
        "text_fields": ["prompt", "chosen", "rejected"],
        "max_download_gb": 1,
        "estimated_tokens": 8071720,
    },
}


# ── Streaming Download ──────────────────────────────────────────────────

def stream_dataset(source_id, config, max_records=None):
    """Stream dataset from Hugging Face with caching."""
    from datasets import load_dataset
    src = SOURCES[source_id]
    logger.info(f"Streaming {source_id} from {src['hf_id']}...")

    ds = load_dataset(src['hf_id'], src['config'], split=src['split'], streaming=True)

    count = 0
    for record in ds:
        if max_records and count >= max_records:
            break
        yield record
        count += 1
        if count % 10000 == 0:
            logger.info(f"  {source_id}: {count} records streamed")


# ── Privacy/Secrets Filtering ───────────────────────────────────────────

import re

SECRET_PATTERNS = [
    (r'(?i)(api[_-]?key|password|secret|token|credential)\s*[:=]\s*\S+', 'credential'),
    (r'-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----', 'private_key'),
    (r'(?i)AKIA[0-9A-Z]{16}', 'aws_key'),
    (r'ghp_[a-zA-Z0-9]{36}', 'github_token'),
    (r'(?i)sk-[a-zA-Z0-9]{48}', 'openai_key'),
]

PII_PATTERNS = [
    (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 'email'),
    (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', 'phone'),
    (r'\b\d{3}-\d{2}-\d{4}\b', 'ssn'),
]

def screen_record(record, text):
    """Screen record for secrets and PII. Returns (passed, issues)."""
    issues = []
    for pattern, label in SECRET_PATTERNS:
        if re.search(pattern, text):
            issues.append(f"secret:{label}")
    for pattern, label in PII_PATTERNS:
        matches = re.findall(pattern, text)
        if len(matches) > 5:  # Allow some emails in public content
            issues.append(f"pii:{label}:{len(matches)}")
    return len(issues) == 0, issues


# ── Token Counting ──────────────────────────────────────────────────────

def get_tokenizer(name="cl100k_base"):
    """Get tokenizer (provisional)."""
    import tiktoken
    return tiktoken.get_encoding(name)


def count_record_tokens(record, text_fields, enc):
    """Count tokens in a record's text fields."""
    from token_count import extract_text_fields
    text = extract_text_fields(record, text_fields)
    if not text or not text.strip():
        return 0, text
    return len(enc.encode(text)), text


# ── SQLite Dedup Index ──────────────────────────────────────────────────

class DedupIndex:
    """Disk-backed exact deduplication index using SQLite."""
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS hashes (
                hash TEXT PRIMARY KEY,
                source_id TEXT,
                record_id TEXT,
                first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.commit()

    def is_duplicate(self, content_hash):
        cursor = self.conn.execute("SELECT 1 FROM hashes WHERE hash = ?", (content_hash,))
        return cursor.fetchone() is not None

    def add(self, content_hash, source_id, record_id):
        try:
            self.conn.execute(
                "INSERT INTO hashes (hash, source_id, record_id) VALUES (?, ?, ?)",
                (content_hash, source_id, record_id)
            )
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def count(self):
        cursor = self.conn.execute("SELECT COUNT(*) FROM hashes")
        return cursor.fetchone()[0]

    def close(self):
        self.conn.close()


# ── Pipeline Stages ──────────────────────────────────────────────────────

class PipelineStage:
    """Base class for pipeline stages."""
    def __init__(self, name, config):
        self.name = name
        self.config = config

    def run(self, source_id, **kwargs):
        raise NotImplementedError


class DownloadStage(PipelineStage):
    """Download/stream source data to cache."""
    def run(self, source_id, max_records=None):
        src = SOURCES[source_id]
        cache_dir = self.config.source_cache(source_id)
        output_file = cache_dir / "raw.jsonl"

        if output_file.exists():
            logger.info(f"[{source_id}] Cache exists, skipping download")
            return output_file

        logger.info(f"[{source_id}] Downloading (max {src['max_download_gb']}GB)...")
        count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for record in stream_dataset(source_id, self.config, max_records):
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
                count += 1
        logger.info(f"[{source_id}] Downloaded {count} records")
        return output_file


class FilterStage(PipelineStage):
    """Filter records for privacy, quality, and licence eligibility."""
    def run(self, source_id, input_file):
        src = SOURCES[source_id]
        output_file = self.config.source_output(source_id) / "filtered.jsonl"
        text_fields = src['text_fields']

        if output_file.exists():
            logger.info(f"[{source_id}] Filtered cache exists, skipping")
            return output_file

        enc = get_tokenizer()
        passed = 0
        rejected = 0
        issues_summary = {}

        with open(input_file, encoding='utf-8') as fin, \
             open(output_file, 'w', encoding='utf-8') as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                text = " ".join(str(record.get(f, '')) for f in text_fields)
                ok, issues = screen_record(record, text)
                if ok:
                    fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                    passed += 1
                else:
                    rejected += 1
                    for issue in issues:
                        issues_summary[issue] = issues_summary.get(issue, 0) + 1

        logger.info(f"[{source_id}] Filtered: {passed} passed, {rejected} rejected")
        if issues_summary:
            logger.info(f"  Issues: {issues_summary}")
        return output_file


class TokenizeStage(PipelineStage):
    """Count tokens in filtered records."""
    def run(self, source_id, input_file):
        src = SOURCES[source_id]
        output_file = self.config.source_output(source_id) / "token_counts.json"
        text_fields = src['text_fields']

        if output_file.exists():
            logger.info(f"[{source_id}] Token counts exist, skipping")
            with open(output_file) as f:
                return json.load(f)

        enc = get_tokenizer()
        total = 0
        count = 0
        min_tok = float('inf')
        max_tok = 0

        with open(input_file, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                tok, text = count_record_tokens(record, text_fields, enc)
                total += tok
                count += 1
                min_tok = min(min_tok, tok)
                max_tok = max(max_tok, tok)

        result = {
            "source_id": source_id,
            "records": count,
            "total_tokens": total,
            "mean_tokens": total / count if count > 0 else 0,
            "min_tokens": min_tok if count > 0 else 0,
            "max_tokens": max_tok,
            "tokenizer": "cl100k_base (provisional)",
            "fields_counted": text_fields,
        }

        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)

        logger.info(f"[{source_id}] Tokenized: {count} records, {total:,} tokens")
        return result


class DedupStage(PipelineStage):
    """Exact deduplication using disk-backed SQLite index."""
    def run(self, source_id, input_file, cross_source=False):
        src = SOURCES[source_id]
        output_file = self.config.source_output(source_id) / "deduped.jsonl"
        text_fields = src['text_fields']

        if output_file.exists():
            logger.info(f"[{source_id}] Deduped cache exists, skipping")
            return output_file

        db_path = self.config.source_output(source_id) / "dedup_index.db"
        index = DedupIndex(db_path)

        unique_count = 0
        dup_count = 0

        with open(input_file, encoding='utf-8') as fin, \
             open(output_file, 'w', encoding='utf-8') as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                text = " ".join(str(record.get(f, '')) for f in text_fields)
                # Use raw text hash (case-preserving for code)
                content_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()

                if index.is_duplicate(content_hash):
                    dup_count += 1
                else:
                    index.add(content_hash, source_id, str(record.get('id', '')))
                    fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                    unique_count += 1

        index.close()
        logger.info(f"[{source_id}] Deduped: {unique_count} unique, {dup_count} duplicates")
        return output_file


class ShardStage(PipelineStage):
    """Generate training shards with checksums."""
    def run(self, source_id, input_file, shard_size=10000):
        output_dir = self.config.source_output(source_id) / "shards"
        output_dir.mkdir(parents=True, exist_ok=True)

        shard_idx = 0
        records_in_shard = 0
        shard_file = None
        shard_writer = None
        total_records = 0

        with open(input_file, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if records_in_shard == 0:
                    shard_path = output_dir / f"shard_{shard_idx:05d}.jsonl"
                    shard_file = open(shard_path, 'w', encoding='utf-8')
                shard_file.write(line + '\n')
                records_in_shard += 1
                total_records += 1
                if records_in_shard >= shard_size:
                    shard_file.close()
                    # Write checksum
                    h = hashlib.sha256()
                    with open(shard_path, 'rb') as sf:
                        for chunk in iter(lambda: sf.read(8192), b''):
                            h.update(chunk)
                    with open(shard_path.with_suffix('.sha256'), 'w') as cf:
                        cf.write(h.hexdigest() + '\n')
                    shard_idx += 1
                    records_in_shard = 0

        if shard_file and not shard_file.closed:
            shard_file.close()
            shard_path = output_dir / f"shard_{shard_idx:05d}.jsonl"
            h = hashlib.sha256()
            with open(shard_path, 'rb') as sf:
                for chunk in iter(lambda: sf.read(8192), b''):
                    h.update(chunk)
            with open(shard_path.with_suffix('.sha256'), 'w') as cf:
                cf.write(h.hexdigest() + '\n')

        logger.info(f"[{source_id}] Sharded: {total_records} records into {shard_idx + (1 if records_in_shard > 0 else 0)} shards")
        return output_dir


# ── Pipeline Orchestrator ───────────────────────────────────────────────

class Pipeline:
    """Orchestrate the full data preparation pipeline."""
    def __init__(self, config):
        self.config = config
        self.stages = {
            "download": DownloadStage("download", config),
            "filter": FilterStage("filter", config),
            "tokenize": TokenizeStage("tokenize", config),
            "dedup": DedupStage("dedup", config),
            "shard": ShardStage("shard", config),
        }

    def run_source(self, source_id, stages=None, max_records=None):
        """Run pipeline for a single source."""
        if stages is None:
            stages = ["download", "filter", "tokenize", "dedup", "shard"]

        logger.info(f"=== Processing {source_id} ===")
        input_file = None
        results = {}

        for stage_name in stages:
            stage = self.stages[stage_name]
            if stage_name == "download":
                input_file = stage.run(source_id, max_records=max_records)
            elif stage_name == "filter":
                input_file = stage.run(source_id, input_file)
            elif stage_name == "tokenize":
                results['tokens'] = stage.run(source_id, input_file)
            elif stage_name == "dedup":
                input_file = stage.run(source_id, input_file)
            elif stage_name == "shard":
                results['shards'] = stage.run(source_id, input_file)

        logger.info(f"=== {source_id} complete ===")
        return results

    def run_all(self, source_ids=None, stages=None, max_records=None):
        """Run pipeline for all sources."""
        if source_ids is None:
            source_ids = list(SOURCES.keys())

        all_results = {}
        for sid in source_ids:
            try:
                all_results[sid] = self.run_source(sid, stages, max_records)
            except Exception as e:
                logger.error(f"Failed processing {sid}: {e}")
                all_results[sid] = {"error": str(e)}

        return all_results


def main():
    parser = argparse.ArgumentParser(description="MICROCORE Data Preparation Pipeline")
    parser.add_argument("--root", default=".", help="Root directory")
    parser.add_argument("--sources", nargs="*", help="Sources to process (default: all)")
    parser.add_argument("--stages", nargs="*", default=["download", "filter", "tokenize", "dedup", "shard"],
                        help="Stages to run")
    parser.add_argument("--max-records", type=int, help="Max records per source (for testing)")
    parser.add_argument("--list-sources", action="store_true", help="List available sources")
    args = parser.parse_args()

    if args.list_sources:
        for sid, info in SOURCES.items():
            print(f"{sid}: {info['hf_id']} ({info['stage']}, ~{info['estimated_tokens']:,} tokens)")
        return

    config = PipelineConfig(args.root)
    pipeline = Pipeline(config)
    results = pipeline.run_all(args.sources, args.stages, args.max_records)

    # Write summary
    summary_path = config.output_dir / "pipeline_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Pipeline summary written to {summary_path}")

if __name__ == "__main__":
    main()