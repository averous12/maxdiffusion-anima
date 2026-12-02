"""A CivitAI download must keep the file's real name.

`resolve_url` is deliberately network-free, so for CivitAI it can only invent `civitai_<id>` --
the download route knows a version and nothing else. The download itself 307s to an R2
pre-signed URL whose response carries no Content-Disposition, so the header cannot name it
either. Without the version metadata every download landed as `civitai_12345.safetensors`.

`civitai_meta_name` is the missing step: read /api/v1/model-versions/<id> and take the name the
site shows. These cases pin the selection rules and, just as importantly, that it never raises --
a nicer filename is not worth failing a 600 MB download.
"""
import importlib.util
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))

spec = importlib.util.spec_from_file_location("add_lora", os.path.join(REPO, "scripts", "add_lora.py"))
add = importlib.util.module_from_spec(spec)
spec.loader.exec_module(add)

fails = []
SEEN = {}


def check(name, fn):
    try:
        fn()
        print(f"PASS  {name}")
    except AssertionError as exc:
        fails.append((name, str(exc)))
        print(f"FAIL  {name}: {exc}")


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_api(payload, status=200):
    def _open(req, timeout=None):
        SEEN["url"] = getattr(req, "full_url", req)
        SEEN["headers"] = dict(getattr(req, "headers", {}) or {})
        body = json.dumps(payload).encode()
        return _Resp(body)
    return _open


VERSION = {
    "files": [
        {"id": 1, "name": "preview.png", "type": "Image"},
        {"id": 2, "name": "Armored_dress_V03.safetensors", "type": "Model"},
        {"id": 4, "name": "Armored_dress_V03_rank8.safetensors", "type": "Model"},
        {"id": 3, "name": "training.zip", "type": "Training Data"},
    ]
}


def t_picks_the_model_file():
    add.urllib.request.urlopen = fake_api({"modelVersions": [VERSION]})
    got = add.civitai_meta_name("https://civitai.com/models/12345")
    assert got == "Armored_dress_V03.safetensors", got


def t_page_link_uses_the_model_endpoint():
    add.urllib.request.urlopen = fake_api({"modelVersions": [VERSION]})
    got = add.civitai_meta_name("https://civitai.com/models/12345")
    assert SEEN["url"] == "https://civitai.com/api/v1/models/12345", SEEN["url"]
    assert got == "Armored_dress_V03.safetensors", got


def t_version_param_pins_the_version():
    add.urllib.request.urlopen = fake_api(VERSION)
    got = add.civitai_meta_name("https://civitai.com/models/12345?modelVersionId=999")
    assert SEEN["url"] == "https://civitai.com/api/v1/model-versions/999", SEEN["url"]
    assert got, "a pinned version must still yield a name"


def t_download_link_uses_the_version_endpoint():
    add.urllib.request.urlopen = fake_api(VERSION)
    add.civitai_meta_name("https://civitai.com/api/download/models/12345")
    assert SEEN["url"] == "https://civitai.com/api/v1/model-versions/12345", SEEN["url"]


def t_fileid_wins():
    """A version can hold several .safetensors; fileId is what the download route honours."""
    add.urllib.request.urlopen = fake_api(VERSION)
    got = add.civitai_meta_name("https://civitai.com/api/download/models/12345?fileId=4")
    assert got == "Armored_dress_V03_rank8.safetensors", got


def t_no_safetensors_gives_empty():
    add.urllib.request.urlopen = fake_api({"files": [{"id": 1, "name": "a.png", "type": "Image"}]})
    assert add.civitai_meta_name("https://civitai.com/models/12345") == ""


def t_mirror_host_is_kept():
    add.urllib.request.urlopen = fake_api(VERSION)
    add.civitai_meta_name("https://civitai.red/models/12345")
    assert SEEN["url"].startswith("https://civitai.red/"), SEEN["url"]


def t_network_error_never_raises():
    def boom(req, timeout=None):
        raise OSError("no route to host")
    add.urllib.request.urlopen = boom
    assert add.civitai_meta_name("https://civitai.com/models/12345") == ""


def t_garbage_json_never_raises():
    class Bad(_Resp):
        def read(self, *a):
            return b"<html>nope</html>"
    add.urllib.request.urlopen = lambda req, timeout=None: Bad()
    assert add.civitai_meta_name("https://civitai.com/models/12345") == ""


def t_non_civitai_url_is_ignored():
    add.urllib.request.urlopen = fake_api(VERSION)
    assert add.civitai_meta_name("https://huggingface.co/x/y") == ""


def t_resolve_url_still_invents_a_placeholder():
    """The placeholder must still exist: it is what the guard in main() keys on."""
    dl, name = add.resolve_url("https://civitai.com/models/12345")
    assert dl and name == "civitai_12345.safetensors", (dl, name)
    dl2, name2 = add.resolve_url("https://civitai.com/api/download/models/12345?fileId=7")
    assert name2 == "civitai_12345_f7.safetensors", name2


for name, fn in [("picks the model file, not the preview", t_picks_the_model_file),
                 ("a page link asks the models endpoint", t_page_link_uses_the_model_endpoint),
                 ("modelVersionId pins the version endpoint", t_version_param_pins_the_version),
                 ("a download link asks the version endpoint", t_download_link_uses_the_version_endpoint),
                 ("an explicit fileId wins", t_fileid_wins),
                 ("no safetensors -> empty, not a crash", t_no_safetensors_gives_empty),
                 ("a mirror host is kept", t_mirror_host_is_kept),
                 ("a network error never raises", t_network_error_never_raises),
                 ("garbage JSON never raises", t_garbage_json_never_raises),
                 ("non-CivitAI links are ignored", t_non_civitai_url_is_ignored),
                 ("resolve_url still yields the placeholder", t_resolve_url_still_invents_a_placeholder)]:
    check(name, fn)

print()
if fails:
    print(f"{len(fails)} FAILURE(S)")
    sys.exit(1)
print("RESULT: CIVITAI FILENAME OK")
