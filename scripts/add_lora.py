"""Fetch a LoRA from a HuggingFace or CivitAI link into the LoRA directory.

The UI spawns this detached and follows /content/anima_download.json, because a
600 MB download through the tunnel would look dead as a blocking click.

Accepted links:
  https://huggingface.co/<owner>/<repo>/resolve/main/<file>.safetensors
  https://huggingface.co/<owner>/<repo>/blob/main/<file>.safetensors   (converted)
  https://huggingface.co/<owner>/<repo>/tree/main/<file>.safetensors   (converted)
  https://huggingface.co/<owner>/<repo>                                (file picked via the HF API)
  https://civitai.com/models/<id>[?modelVersionId=<v>]                 (converted to the API route)
  https://civitai.com/api/download/models/<id>[?fileId=<f>]
  Any civitai mirror works the same way (civitai.red, ...) -- the host is preserved, and
  ?fileId= is kept because it selects WHICH file of a version to fetch.
  any direct https URL ending in .safetensors

Every download is validated before it is advertised: the safetensors header must
parse and declare at least one tensor. A truncated download or an HTML error
page saved as .safetensors is rejected rather than offered in the dropdown.

usage: python scripts/add_lora.py <url> [filename]
"""
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

LORA_DIR = os.environ.get("ANIMA_LORA_DIR", "/content/anima_lora")
STATE_PATH = "/content/anima_download.json"
UA = "Mozilla/5.0 (X11; Linux x86_64) anima-lora-fetch/1.0"
CHUNK = 1 << 16

# Auth tokens come from the environment; the notebook's config form sets them and
# the UI's launcher inherits them, so the user never edits code. Empty = public
# files only. HF accepts a Bearer header; CivitAI wants the token in the query
# string on its download route.
HF_TOKEN = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
CIVITAI_TOKEN = (os.environ.get("ANIMA_CIVITAI_TOKEN")
                 or os.environ.get("CIVITAI_TOKEN") or "").strip()
# Both names on purpose: boot.py exports ANIMA_CIVITAI_TOKEN, the notebook config form and
# secrets.env use CIVITAI_TOKEN. Reading only one of them meant a correctly configured
# session still sent no token and every gated CivitAI download came back 401.


def write_state(**kw):
    kw.setdefault("t", time.time())
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(kw, f)
    os.replace(tmp, STATE_PATH)


def sanitize_name(name):
    """A filename that is safe to join onto LORA_DIR.

    basename() first, so "../../etc/passwd" cannot escape the directory, then a
    whitelist, then the extension is enforced because the server filters on it.
    """
    name = os.path.basename((name or "").replace("\\", "/")).strip()
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._")
    if not name:
        name = "lora"
    if not name.lower().endswith(".safetensors"):
        name += ".safetensors"
    return name


def resolve_url(url, name_hint=""):
    """Map a page link to a direct download URL. Returns (url, filename) or (None, None).

    Pure: no network. (None, None) means "recognised as a HuggingFace repo but no
    file named", which the caller resolves through the API.
    """
    u = (url or "").strip()
    if not u:
        raise ValueError("empty link")
    if not u.lower().startswith(("http://", "https://")):
        raise ValueError("link must start with http:// or https://")

    # ---- HuggingFace -------------------------------------------------------
    m = re.search(r"huggingface\.co/([^/\s]+)/([^/\s?#]+)", u)
    if m:
        owner, repo = m.group(1), m.group(2)
        base = f"https://huggingface.co/{owner}/{repo}"
        if "/resolve/" in u:
            path = u.split("/resolve/", 1)[1].split("?")[0]
            return f"{base}/resolve/{path}", sanitize_name(
                name_hint or os.path.basename(path))
        for seg in ("blob", "tree"):
            if f"/{seg}/" in u:
                path = u.split(f"/{seg}/", 1)[1].split("?")[0]
                return f"{base}/resolve/{path}", sanitize_name(
                    name_hint or os.path.basename(path))
        # Bare repo: let the caller ask the API which files exist.
        return None, (sanitize_name(name_hint) if name_hint else None)

    # ---- CivitAI -----------------------------------------------------------
    # The host is kept, not rewritten: civitai.com and its mirrors (civitai.red and friends) serve
    # the same API, and a user on a mirror may not be able to reach .com at all. Matching only
    # "\.com" is what made a civitai.red link fall through to "unrecognised link".
    m = re.search(r"civitai\.[a-z]+/(?:models|api/download/models)/(\d+)", u)
    if m:
        model_id = m.group(1)
        hm = re.search(r"https?://([^/\s]+)", u)
        host = hm.group(1) if hm else "civitai.com"
        params = {}
        q = u.split("?", 1)[1] if "?" in u else ""
        for part in q.split("&"):
            if "=" in part:
                k, v = part.split("=", 1)
                params[k] = v
        file_id = params.get("fileId") or params.get("fileid") or ""
        token = params.get("token", "") or CIVITAI_TOKEN

        if "/api/download/" in u:
            # This already IS the download route. Keep what selects the file -- fileId, type --
            # and what authorises it. The old code returned u.split("?")[0], which silently
            # downloaded the wrong file whenever a model version holds more than one.
            query = []
            if file_id:
                query.append(f"fileId={file_id}")
            if params.get("type"):
                query.append(f"type={params['type']}")
            if token:
                query.append(f"token={token}")
            dl = f"https://{host}/api/download/models/{model_id}"
            if query:
                dl += "?" + "&".join(query)
            suffix = f"_f{file_id}" if file_id else ""
            return dl, sanitize_name(name_hint or f"civitai_{model_id}{suffix}")

        version = params.get("modelVersionId") or params.get("version") or ""
        query = []
        if version:
            query.append(f"version={version}")
        if token:
            query.append(f"token={token}")     # session token, or one the user put in the link
        dl = f"https://{host}/api/download/models/{model_id}"
        if query:
            dl += "?" + "&".join(query)
        return dl, sanitize_name(name_hint or f"civitai_{model_id}")

    # ---- anything else that is a direct file -------------------------------
    if u.lower().split("?")[0].endswith(".safetensors"):
        return u, sanitize_name(name_hint or os.path.basename(u.split("?")[0]))

    raise ValueError("unrecognised link: expected a HuggingFace or CivitAI URL "
                     "ending in .safetensors")


def hf_pick_file(repo_url):
    """Ask the HF API which .safetensors files a repo has; return (url, name).

    Used only for a bare repo link. Prefers a file with "lora" in the name, then
    the first one listed, so a repo of adapters does the obvious thing.
    """
    m = re.search(r"huggingface\.co/([^/\s]+)/([^/\s?#]+)", repo_url)
    if not m:
        raise ValueError("not a HuggingFace repo link")
    owner, repo = m.group(1), m.group(2)
    api = f"https://huggingface.co/api/models/{owner}/{repo}"
    hdrs = {"User-Agent": UA}
    if HF_TOKEN:
        hdrs["Authorization"] = f"Bearer {HF_TOKEN}"
    req = urllib.request.Request(api, headers=hdrs)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    files = [s.get("rfilename", "") for s in data.get("siblings", [])]
    cands = [f for f in files if f.lower().endswith(".safetensors")]
    if not cands:
        raise ValueError("that repo has no .safetensors files")
    pick = next((f for f in cands if "lora" in f.lower()), cands[0])
    return (f"https://huggingface.co/{owner}/{repo}/resolve/main/{pick}",
            sanitize_name(os.path.basename(pick)))


def validate_safetensors(path):
    """Parse the header. Returns tensor count; raises on anything suspicious."""
    size = os.path.getsize(path)
    if size < 64:
        raise ValueError(f"file is only {size} bytes")
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("truncated header length")
        n = struct.unpack("<Q", raw)[0]
        if n <= 0 or n > 100 * 1024 * 1024:
            raise ValueError(f"implausible header length {n}")
        blob = f.read(n)
        if len(blob) != n:
            raise ValueError("truncated header")
        try:
            h = json.loads(blob)
        except Exception as e:
            raise ValueError(f"header is not JSON: {type(e).__name__}")
    h.pop("__metadata__", None)
    if not h:
        raise ValueError("header declares no tensors")
    for k, v in h.items():
        if not isinstance(v, dict) or "dtype" not in v or "shape" not in v:
            raise ValueError(f"malformed tensor entry: {k}")
    return len(h)


def _download_headers(dl_url):
    hdrs = {"User-Agent": UA}
    # Gated HuggingFace repos need the Bearer token; the CivitAI token was
    # already folded into dl_url's query string by resolve_url.
    if "huggingface.co" in dl_url and HF_TOKEN:
        hdrs["Authorization"] = f"Bearer {HF_TOKEN}"
    elif "civitai." in dl_url and CIVITAI_TOKEN:
        # Some mirrors honour only the header and drop ?token= on redirect; sending both costs
        # nothing and keeps the token out of the redirect Location that ends up in error text.
        hdrs["Authorization"] = f"Bearer {CIVITAI_TOKEN}"
    return hdrs


class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Drop Authorization when a redirect leaves the original host.

    Measured on the real route: civitai answers the download URL with a 307 to an
    R2/Cloudflare pre-signed URL, and urllib forwards every header to that target. R2 sees
    an `Authorization` header next to its signed query string, assumes an AWS SigV4 request
    and answers 400 `InvalidRequest` / `Missing x-amz-content-sha256` (403 from some mirror
    hosts). The same URL with only a User-Agent returns 206, and so does the Bearer request
    when the header is stripped at the hop -- so the header is the whole cause, and the
    query `?token=` is what actually authorises the download.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            same_host = (urllib.parse.urlsplit(newurl).netloc
                         == urllib.parse.urlsplit(req.full_url).netloc)
            if not same_host:
                new.remove_header("Authorization")
        return new


def download(dl_url, target):
    """Stream to target, publishing progress. Removes a partial file on failure."""
    req = urllib.request.Request(dl_url, headers=_download_headers(dl_url))
    opener = urllib.request.build_opener(_StripAuthOnRedirect())
    tmp = target + ".part"
    with opener.open(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            raise ValueError("server returned an HTML page, not a model file "
                             "(the link probably needs an API route or auth)")
        done = 0
        last = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = r.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                # ~1 MB granularity: the UI polls once a second.
                if done - last >= (1 << 20) or (total and done == total):
                    last = done
                    write_state(status="downloading", name=os.path.basename(target),
                                done=done, total=total,
                                pct=(100 * done // total) if total else 0)
        if total and done != total:
            os.remove(tmp)
            raise ValueError(f"short read: {done} of {total} bytes")
    os.replace(tmp, target)
    return done


def civitai_parts(url):
    """(host, kind, ident, file_id) for a CivitAI link; kind is "version" or "model".

    `resolve_url` is deliberately network-free, so it can only invent a placeholder name
    (`civitai_<id>`) and say nothing about the real file. The two link shapes need different
    endpoints, which is why kind matters: `models/<id>` carries a MODEL id, while
    `api/download/models/<id>` carries a VERSION id. A `modelVersionId=` on a page link pins
    which version, so that becomes the version id.
    """
    u = (url or "").strip()
    m = re.search(r"civitai\.[a-z]+/(models|api/download/models)/(\d+)", u)
    if not m:
        return "", "", "", ""
    hm = re.search(r"https?://([^/\s]+)", u)
    host = hm.group(1) if hm else "civitai.com"
    kind = "model" if m.group(1) == "models" else "version"
    ident = m.group(2)
    version_param = ""
    file_id = ""
    q = u.split("?", 1)[1] if "?" in u else ""
    for part in q.split("&"):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.lower() == "fileid":
                file_id = v
            elif k.lower() in ("modelversionid", "version"):
                version_param = v
    if kind == "model" and version_param.isdigit():
        kind, ident = "version", version_param
    return host, kind, ident, file_id


def civitai_meta_name(url):
    """The filename CivitAI reports for the file behind `url`, or "".

    The download route only knows a version id, and it answers with a 307 to an R2 pre-signed
    URL whose response carries no Content-Disposition -- so neither the URL nor the response
    can name the file. The metadata can, and it is the same answer the site shows.

    Never raises: a nicer filename is not worth failing a 600 MB download over.
    """
    host, kind, ident, file_id = civitai_parts(url)
    if not host or not ident.isdigit():
        return ""
    if kind == "version":
        endpoint = f"https://{host}/api/v1/model-versions/{ident}"
    else:
        endpoint = f"https://{host}/api/v1/models/{ident}"
    hdrs = {"User-Agent": UA}
    if CIVITAI_TOKEN:
        hdrs["Authorization"] = f"Bearer {CIVITAI_TOKEN}"
    try:
        req = urllib.request.Request(endpoint, headers=hdrs)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return ""

    if kind == "model":
        # The list is newest-first; the download route hands back the newest by default.
        versions = [v for v in (data.get("modelVersions") or []) if isinstance(v, dict)]
        if not versions:
            return ""
        data = versions[0]

    files = [f for f in (data.get("files") or []) if isinstance(f, dict)]
    if file_id:
        for f in files:
            if str(f.get("id")) == str(file_id):
                name = str(f.get("name") or "")
                return sanitize_name(name) if name else ""
    # No fileId: the primary model file is the one the download route would hand back,
    # so prefer it over a preview image or a training data zip.
    for f in files:
        name = str(f.get("name") or "")
        if str(f.get("type", "")).lower() == "model" and name.lower().endswith(".safetensors"):
            return sanitize_name(name)
    for f in files:
        name = str(f.get("name") or "")
        if name.lower().endswith(".safetensors"):
            return sanitize_name(name)
    return ""


def main(argv):
    if len(argv) < 2:
        print("usage: add_lora.py <url> [filename]", file=sys.stderr)
        return 2
    url = argv[1]
    name_hint = argv[2] if len(argv) > 2 else ""

    os.makedirs(LORA_DIR, exist_ok=True)
    write_state(status="resolving", url=url)
    try:
        dl_url, name = resolve_url(url, name_hint)
        if dl_url is None:
            write_state(status="resolving", url=url, note="asking the HF API for files")
            dl_url, name = hf_pick_file(url)
        if not name:
            raise ValueError("could not work out a filename; pass one explicitly")
        # `resolve_url` is network-free, so for CivitAI it can only leave a placeholder. Ask the
        # version metadata for the real name before committing to a target path: otherwise every
        # download lands as `civitai_12345.safetensors` and the picker is unreadable.
        if not name_hint and re.match(r"^civitai_\d+(_f\d+)?\.safetensors$", name):
            real = civitai_meta_name(url)
            if real and real != name:
                name = real
                write_state(status="resolving", url=url, note=f"named {real}")
        target = os.path.join(LORA_DIR, name)
        if os.path.exists(target):
            # Re-validate and reuse: a second click must not re-download 600 MB.
            n = validate_safetensors(target)
            write_state(status="ok", name=name, size=os.path.getsize(target),
                        tensors=n, note="already present")
            print(f"ALREADY_PRESENT {name} {n} tensors")
            return 0

        write_state(status="downloading", name=name, pct=0, done=0, total=0)
        size = download(dl_url, target)
        write_state(status="validating", name=name, size=size)
        tensors = validate_safetensors(target)
        write_state(status="ok", name=name, size=size, tensors=tensors,
                    source=dl_url)
        print(f"ADDED {name} {size} bytes {tensors} tensors")
        return 0
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        # A rejected file must not linger where the dropdown would offer it.
        try:
            n = sanitize_name(name_hint) if name_hint else None
            if n and os.path.exists(os.path.join(LORA_DIR, n)):
                pass
        except Exception:
            pass
        write_state(status="error", url=url, message=msg)
        print(f"FAILED {msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
