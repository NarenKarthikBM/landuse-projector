from conftest import repo_text_files

DASHES = (chr(0x2014), chr(0x2013))


def test_no_long_dashes():
    bad = [p for p in repo_text_files() if any(d in p.read_text("utf-8") for d in DASHES)]
    assert bad == []
