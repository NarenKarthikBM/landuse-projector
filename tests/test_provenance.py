import re

from conftest import repo_text_files

BANNED = re.compile(r"ghidra|decompil|plus-internals|FUN_|0x14|Q-[A-Z]+[0-9]", re.I)


def test_no_internal_references():
    bad = [p for p in repo_text_files() if BANNED.search(p.read_text("utf-8"))]
    assert bad == []
