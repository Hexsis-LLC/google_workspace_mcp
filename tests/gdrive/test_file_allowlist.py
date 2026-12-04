"""The allowed-file list behind drive:file: storage, removal and enforcement."""

import json
import os
import stat

import pytest

from core.utils import UserInputError
from gdrive.file_allowlist import (
    ACCESS_READ,
    ACCESS_WRITE,
    ALLOWLIST_FILENAME,
    AllowlistError,
    FileAllowlist,
    FileNotAllowedError,
    extract_file_id,
    get_file_allowlist,
    normalize_access,
)
from tests.gdrive.per_file_fakes import DOC_ID, DOC_TYPE, OWNER, SHEET_ID, SHEET_TYPE


@pytest.fixture
def allowlist(tmp_path):
    return FileAllowlist(str(tmp_path / "credentials" / ALLOWLIST_FILENAME))


def _add(allowlist, file_id=DOC_ID, access=ACCESS_READ, account=OWNER, **kwargs):
    return allowlist.add(
        account,
        file_id=file_id,
        name="Plan",
        mime_type=DOC_TYPE,
        link=f"https://docs.google.com/document/d/{file_id}/edit",
        access=access,
        **kwargs,
    )


# --- Storage -------------------------------------------------------------------------


def test_new_list_is_empty(allowlist):
    assert allowlist.list(OWNER) == []
    assert not os.path.exists(allowlist.path)


def test_added_file_is_listed_with_every_field(allowlist):
    added = _add(allowlist)

    (entry,) = allowlist.list(OWNER)
    assert entry == added
    assert (entry.id, entry.name, entry.type) == (DOC_ID, "Plan", DOC_TYPE)
    assert entry.link.endswith(f"{DOC_ID}/edit")
    assert entry.access == ACCESS_READ
    assert entry.added.endswith("Z")


def test_list_file_and_directory_are_private(allowlist):
    _add(allowlist)

    assert stat.S_IMODE(os.stat(allowlist.path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(os.path.dirname(allowlist.path)).st_mode) == 0o700


def test_list_survives_a_new_instance(allowlist):
    _add(allowlist, access=ACCESS_WRITE)

    assert FileAllowlist(allowlist.path).get(OWNER, DOC_ID).writable


def test_default_list_lives_in_the_credentials_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_MCP_CREDENTIALS_DIR", str(tmp_path))

    assert get_file_allowlist().path == str(tmp_path / ALLOWLIST_FILENAME)


def test_accounts_do_not_share_files(allowlist):
    _add(allowlist, account="Owner@Example.com")

    assert allowlist.get(OWNER, DOC_ID) is not None  # same account, any case
    assert allowlist.list("someone-else@example.com") == []
    with pytest.raises(FileNotAllowedError):
        allowlist.require("someone-else@example.com", DOC_ID)


def test_adding_again_updates_access_and_keeps_the_date(allowlist):
    first = _add(allowlist)
    second = _add(allowlist, access=ACCESS_WRITE)

    assert len(allowlist.list(OWNER)) == 1
    assert second.writable
    assert second.added == first.added


def test_an_unreadable_list_allows_nothing_and_is_not_overwritten(allowlist):
    _add(allowlist)
    with open(allowlist.path, "w") as handle:
        handle.write("{not json")

    with pytest.raises(AllowlistError, match="could not be read"):
        allowlist.require(OWNER, DOC_ID)
    with pytest.raises(AllowlistError):
        _add(allowlist, file_id=SHEET_ID)
    with open(allowlist.path) as handle:
        assert handle.read() == "{not json"


def test_an_entry_without_explicit_write_access_is_read_only(allowlist):
    _add(allowlist, access=ACCESS_WRITE)
    with open(allowlist.path) as handle:
        data = json.load(handle)
    data["accounts"][OWNER]["files"][0]["access"] = "WRITE "
    with open(allowlist.path, "w") as handle:
        json.dump(data, handle)

    assert not allowlist.get(OWNER, DOC_ID).writable


# --- Enforcement ---------------------------------------------------------------------


def test_an_unlisted_file_is_refused(allowlist):
    with pytest.raises(FileNotAllowedError, match="not on the allowed list"):
        allowlist.require(OWNER, DOC_ID)


def test_a_listed_file_may_be_read(allowlist):
    _add(allowlist)

    assert allowlist.require(OWNER, DOC_ID).id == DOC_ID


def test_a_read_only_file_is_refused_for_writing(allowlist):
    _add(allowlist)

    with pytest.raises(FileNotAllowedError, match="read-only"):
        allowlist.require(OWNER, DOC_ID, write=True)


def test_a_writable_file_may_be_written(allowlist):
    _add(allowlist, access=ACCESS_WRITE)

    assert allowlist.require(OWNER, DOC_ID, write=True).writable


def test_access_can_be_switched(allowlist):
    _add(allowlist)

    assert allowlist.set_access(OWNER, DOC_ID, ACCESS_WRITE).writable
    assert allowlist.require(OWNER, DOC_ID, write=True)
    assert not allowlist.set_access(OWNER, DOC_ID, ACCESS_READ).writable
    assert allowlist.set_access(OWNER, SHEET_ID, ACCESS_WRITE) is None


# --- Removal -------------------------------------------------------------------------


def test_a_removed_file_is_refused(allowlist):
    _add(allowlist, access=ACCESS_WRITE)

    removed = allowlist.remove(OWNER, DOC_ID)

    assert removed.id == DOC_ID
    assert allowlist.list(OWNER) == []
    with pytest.raises(FileNotAllowedError, match="was removed"):
        allowlist.require(OWNER, DOC_ID)


def test_removing_an_unlisted_file_changes_nothing(allowlist):
    assert allowlist.remove(OWNER, DOC_ID) is None
    assert allowlist.removed_on(OWNER, DOC_ID) is None


def test_a_removed_file_cannot_be_added_back_without_a_new_pick(allowlist):
    """Google still holds the grant, so only a fresh pick may bring it back."""
    _add(allowlist)
    allowlist.remove(OWNER, DOC_ID)

    with pytest.raises(FileNotAllowedError, match="picking it in the file picker"):
        _add(allowlist)

    assert allowlist.list(OWNER) == []


def test_a_new_pick_brings_a_removed_file_back(allowlist):
    _add(allowlist)
    allowlist.remove(OWNER, DOC_ID)

    _add(allowlist, picked=True)

    assert allowlist.require(OWNER, DOC_ID).id == DOC_ID
    assert allowlist.removed_on(OWNER, DOC_ID) is None


def test_removal_leaves_other_files_alone(allowlist):
    _add(allowlist)
    allowlist.add(OWNER, file_id=SHEET_ID, name="Budget", mime_type=SHEET_TYPE, link="")

    allowlist.remove(OWNER, DOC_ID)

    assert [entry.id for entry in allowlist.list(OWNER)] == [SHEET_ID]


# --- Input ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        DOC_ID,
        f"  {DOC_ID}\n",
        f"https://docs.google.com/document/d/{DOC_ID}/edit?tab=t.0",
        f"https://docs.google.com/spreadsheets/d/{DOC_ID}/edit#gid=0",
        f"https://drive.google.com/file/d/{DOC_ID}/view?usp=sharing",
        f"https://drive.google.com/open?id={DOC_ID}",
        f"https://drive.google.com/drive/folders/{DOC_ID}",
    ],
)
def test_file_id_is_found_in_ids_and_links(value):
    assert extract_file_id(value) == DOC_ID


@pytest.mark.parametrize("value", ["", "short", "../etc/passwd", "https://x.test/"])
def test_a_value_without_a_file_id_is_rejected(value):
    with pytest.raises(UserInputError, match="Could not find a Drive file ID"):
        extract_file_id(value)


def test_access_defaults_to_read_and_rejects_anything_else():
    assert normalize_access(None) == ACCESS_READ
    assert normalize_access(" Write ") == ACCESS_WRITE
    with pytest.raises(UserInputError, match="'read' or 'write'"):
        normalize_access("admin")
