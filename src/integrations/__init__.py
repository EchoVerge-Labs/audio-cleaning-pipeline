"""Shared Google Drive/Sheets access used by the sheet-driven stages.

Nothing in here is a pipeline stage. It's the plumbing stage0 (sheet
intake) and stage10 (publish + sheet writeback) both need: one OAuth
credential loader, a Sheets client that addresses cells by *header name*
rather than a hardcoded column letter, and a Drive client that can
resolve/create nested folders and upload into them.

Like `src/stage1_dedup_video/drive_client.py`, every `google-*` import
lives inside a function body rather than at module scope, so these
modules -- and the pure helpers in them (`extract_file_id`,
`normalize_header`, ...) -- stay importable, and unit-testable against
in-memory fakes, without the `gdrive` optional dependency group
installed.
"""
