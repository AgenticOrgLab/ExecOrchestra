"""Regression coverage for classifying portable public input artifacts."""

import pytest

from sgar_mvp.main import _portable_artifact_type


@pytest.mark.parametrize(
    ("path_kind", "extension", "media_type", "expected"),
    [
        ("directory", ".json", "text/csv", "directory"),
        ("file", " .JSON ", "text/csv", "json"),
        ("file", ".vo", "text/plain", "file"),
        ("file", ".v", "application/octet-stream", "code"),
    ],
)
def test_directory_and_known_extension_take_precedence(path_kind, extension, media_type, expected):
    assert _portable_artifact_type(
        extension=extension, media_type=media_type, path_kind=path_kind
    ) == expected


@pytest.mark.parametrize(
    ("media_type", "expected"),
    [
        ("text/csv; charset=utf-8", "csv"),
        ("text/x-csv+json", "csv"),
        (" Application/Vnd.Api+JSON ", "json"),
        ("text/markdown", "markdown"),
        ("text/plain", "plaintext"),
        ("text/x-spreadsheet", "plaintext"),
        ("audio/wav", "audio"),
        ("image/svg+xml", "image"),
        ("application/pdf", "pdf"),
        ("application/pdf; charset=utf-8", "file"),
        ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
        ("application/vnd.ms-excel", "xlsx"),
        ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
        ("application/msword", "doc"),
        ("application/vnd.openxmlformats-officedocument.presentationml.presentation", "pptx"),
        ("application/vnd.ms-powerpoint", "ppt"),
        ("application/octet-stream", "file"),
        ("", "file"),
    ],
)
def test_media_type_fallback(media_type, expected):
    assert _portable_artifact_type(
        extension=".unknown", media_type=media_type, path_kind="file"
    ) == expected
