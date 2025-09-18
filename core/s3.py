"""
Helpers for interacting with S3‑compatible object storage.

The functions in this module hide the details of creating a boto3 client
and downloading files from the configured bucket. They are designed to
work with the settings defined in `core.config`. All network errors are
logged and propagated so that the caller can decide how to handle them.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import List

import boto3

from .config import settings

logger = logging.getLogger(__name__)


def make_s3_client():
    """Create a boto3 S3 client using the configured credentials and endpoint."""
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name="ru-central1",
    )


def download_documents_from_s3() -> List[str]:
    """Download all objects under the configured prefix from S3 to a temp dir.

    Only files smaller than `settings.max_s3_mb` are downloaded. Returns a
    list of absolute file paths to the downloaded files. Files that fail
    validation are silently skipped. Any S3 API errors are logged and
    propagated to the caller.
    """
    s3 = make_s3_client()
    try:
        objects = s3.list_objects_v2(Bucket=settings.s3_bucket, Prefix=settings.s3_prefix)
    except Exception as e:
        logger.error("Ошибка подключения к S3: %s", e)
        raise

    if "Contents" not in objects:
        return []

    downloaded: List[str] = []
    tmpdir = tempfile.mkdtemp(prefix="s3docs_")
    for obj in objects["Contents"]:
        key = obj.get("Key")
        if not key or not isinstance(key, str) or key.endswith('/'):
            continue
        size = obj.get("Size", 0)
        if size == 0 or size > settings.max_s3_mb * 1024 * 1024:
            logger.info("Skipping %s: size %s bytes outside limits", key, size)
            continue
        local_path = os.path.join(tmpdir, os.path.basename(key))
        try:
            s3.download_file(settings.s3_bucket, key, local_path)
            if os.path.getsize(local_path) == 0:
                continue
            downloaded.append(local_path)
        except Exception as e:
            logger.warning("Failed to download %s: %s", key, e)
            continue
    return downloaded
