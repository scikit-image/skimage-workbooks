"""Survey the sigma values that public code passes to scikit-image Hessian functions.

Run from this directory:

    python survey.py

It needs the GitHub CLI (``gh``), logged in. It takes about 15 minutes,
because GitHub allows 10 code searches a minute. Downloads go to ``cache/``,
which git ignores, so a second run reuses them. The output is
``settings.csv``, with one row per call, and ``queries.csv``, with the hit
counts of each search. ``on_hessian_gold_standards.md`` reads both.

Steps:

1. **Search.** For each function and for ``.py`` and ``.ipynb`` files, ask
   GitHub code search for ``"<function>(" skimage``. GitHub returns at most
   1000 hits for one query.
2. **Filter.** Skip forks, scikit-image itself, and paths that hold a copy of
   scikit-image (a ``skimage/`` directory, ``site-packages``, type stubs, or a
   file named as a scikit-image module, such as ``corner.py``).
3. **Fetch.** Download each file once. Keep the code cells of notebooks. Drop
   files whose code is identical to a file already seen.
4. **Parse.** Find each call by regular expression, split its arguments at the
   top-level commas, and map positional arguments to their parameter names.
5. **Evaluate.** Evaluate an argument when it is a literal, or an expression
   of literals, ``range``, ``np.arange`` and similar. When it is a bare name,
   look for a literal assignment to that name in the same file, and take the
   smallest or largest value assigned. A missing argument takes the default
   of the current signature.
"""

import csv
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).parent
CACHE = HERE / "cache"

# Parameters after ``image``, in positional order, as far as the sigma
# parameters; ``scale_range`` and ``scale_step`` are the old frangi API.
PARAMETERS = {
    "blob_doh": ["min_sigma", "max_sigma", "num_sigma"],
    "hessian_matrix": ["sigma"],
    "hessian_matrix_det": ["sigma"],
    "shape_index": ["sigma"],
    "frangi": ["sigmas", "scale_range", "scale_step"],
    "sato": ["sigmas"],
    "meijering": ["sigmas"],
}
DEFAULTS = {"min_sigma": 1.0, "max_sigma": 30.0, "num_sigma": 10.0, "sigma": 1.0,
            "sigmas": [1.0, 3.0, 5.0, 7.0, 9.0], "scale_step": 2.0}
EXTENSIONS = ("py", "ipynb")
SKIP_REPOS = {"scikit-image/scikit-image"}
VENDORED = re.compile(
    r"(^|/)(skimage|_skimage2|site-packages|stubs?)/|\.pyi$"
    r"|(^|/)(corner|test_corner|ridges|test_ridges|blob|test_blob|_frangi|frangi"
    r"|_hessian_det_appx|skimage_future|test_hessian_det)\.py$"
    r"|(^|/)(feature|filters)/tests?/")


def gh(*args):
    """Run ``gh`` and return stdout, or None on failure."""
    result = subprocess.run(["gh", *args], capture_output=True)
    return result.stdout if result.returncode == 0 else None


def search():
    """Code-search hits for each function and extension, cached in hits.json."""
    path = CACHE / "hits.json"
    hits = json.loads(path.read_text()) if path.exists() else {}
    for function in PARAMETERS:
        for extension in EXTENSIONS:
            key = f"{function}|{extension}"
            if key in hits:
                continue
            query = f'"{function}(" skimage extension:{extension}'
            items, total = [], None
            for page in range(1, 11):
                for _ in range(5):
                    out = gh("api", "-X", "GET", "search/code", "-f", f"q={query}",
                             "-f", "per_page=100", "-f", f"page={page}")
                    if out is not None:
                        break
                    time.sleep(60)  # rate limit
                else:
                    sys.exit(f"search failed: {key}, page {page}")
                found = json.loads(out)
                total = found["total_count"]
                items += [{"repo": i["repository"]["full_name"], "fork": i["repository"]["fork"],
                           "path": i["path"], "url": i["url"]} for i in found["items"]]
                print(key, page, len(found["items"]), total, file=sys.stderr)
                time.sleep(7)
                if len(found["items"]) < 100:
                    break
            hits[key] = {"total_count": total, "items": items}
            path.write_text(json.dumps(hits))
    return hits


def fetch(hits):
    """Download the files that pass the filter; return {(repo, path): local file}."""
    wanted = {}
    for entry in hits.values():
        for item in entry["items"]:
            if item["fork"] or item["repo"] in SKIP_REPOS or VENDORED.search(item["path"]):
                continue
            local = CACHE / "raw" / hashlib.sha1(f"{item['repo']}/{item['path']}".encode()).hexdigest()
            wanted[item["repo"], item["path"]] = (item["url"], local)
    (CACHE / "raw").mkdir(exist_ok=True)

    def get(source):
        url, local = source
        if not local.exists():
            out = gh("api", "-H", "Accept: application/vnd.github.raw", url)
            if out is not None:
                local.write_bytes(out)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, wanted.values()))
    return {key: local for key, (_, local) in wanted.items() if local.exists()}


def code_of(local, path):
    """The text of a file; for a notebook, its code cells."""
    raw = local.read_text(errors="ignore")
    if not path.endswith(".ipynb"):
        return raw
    try:
        cells = json.loads(raw).get("cells", [])
    except ValueError:
        return ""
    return "\n".join("".join(c.get("source", "")) for c in cells if c.get("cell_type") == "code")


SAFE_NAMES = {"range": range, "np": np, "numpy": np, "list": list, "tuple": tuple,
              "int": int, "float": float, "arange": np.arange, "linspace": np.linspace}
ALLOWED = re.compile(r"\b(np|numpy|range|arange|linspace|logspace|geomspace|list|tuple|int|float)\b"
                     r"|np\.\w+|\d+(\.\d*)?e[-+]?\d+")


def evaluate(expression):
    """The values of a literal expression as a list of floats, or None."""
    if re.search(r"[A-Za-z_]\w*", ALLOWED.sub("", expression)):
        return None
    try:
        result = eval(expression, {"__builtins__": {}}, SAFE_NAMES)  # literals only, by the check above
        values = np.atleast_1d(np.asarray(list(result) if isinstance(result, range) else result,
                                          dtype=float))
    except Exception:
        return None
    return values.tolist() if values.size else None


def calls(text, function):
    """Argument strings of each call of `function` in `text`."""
    for match in re.finditer(rf"(?<![\w.])(?:\w+\.)*{function}\s*\(", text):
        if re.search(r"def\s+$", text[max(0, match.start() - 4):match.start()]):
            continue
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        args, depth, current = [], 0, ""
        for char in text[match.end():end - 1]:
            depth += (char in "([{") - (char in ")]}")
            if char == "," and depth == 0:
                args.append(current)
                current = ""
            else:
                current += char
        args.append(current)
        yield [a.strip() for a in args if a.strip()]


def by_name(name, text):
    """All literal values assigned to `name` in `text`, or None."""
    found = [evaluate(m.group(1)) for m in
             re.finditer(rf"(?<![\w.]){name}\s*[:=]\s*([^\n,)#]+)", text)]
    found = [v for v in found if v is not None]
    return sorted({x for v in found for x in v}) if found else None


def setting(function, args, text):
    """(smallest sigma, largest sigma, number of sigmas, source) for one call."""
    named = {}
    for position, arg in enumerate(args[1:]):
        if re.match(r"^\w+\s*=[^=]", arg):
            name, expression = arg.split("=", 1)
            named[name.strip()] = expression
        elif position < len(PARAMETERS[function]) and not arg.startswith("*"):
            named[PARAMETERS[function][position]] = arg
    keys = {"blob_doh": ("min_sigma", "max_sigma", "num_sigma"),
            "frangi": ("sigmas",) if "scale_range" not in named else ("scale_range", "scale_step")
            }.get(function, ("sigmas",) if function in ("sato", "meijering") else ("sigma",))
    values, sources = {}, set()
    for key in keys:
        if key not in named:
            values[key] = np.atleast_1d(DEFAULTS[key]).tolist()
            sources.add("default")
            continue
        expression = named[key].strip()
        values[key] = evaluate(expression)
        if values[key] is None and re.fullmatch(r"[A-Za-z_]\w*(\.\w+)?", expression):
            values[key] = by_name(expression.split(".")[-1], text)
            sources.add("by name")
        sources.add("literal")
        if values[key] is None:
            return None, None, None, "unread"
    source = ("default" if sources == {"default"} else
              "by name" if "by name" in sources else "literal")
    if function == "blob_doh":
        return min(values["min_sigma"]), max(values["max_sigma"]), values["num_sigma"][0], source
    if "scale_range" in values:
        sigmas = np.arange(values["scale_range"][0], values["scale_range"][-1],
                           values["scale_step"][0]).tolist() or values["scale_range"]
    else:
        sigmas = values.get("sigmas", values.get("sigma"))
    return min(sigmas), max(sigmas), len(sigmas), source


def main():
    CACHE.mkdir(exist_ok=True)
    hits = search()
    files = fetch(hits)
    seen, rows = set(), []
    for (repo, path), local in sorted(files.items()):
        text = code_of(local, path)
        digest = hashlib.sha1(text.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        for function in PARAMETERS:
            for args in calls(text, function):
                if not args or any(a.startswith("**") for a in args):
                    continue
                smallest, largest, count, source = setting(function, args, text)
                rows.append({"function": function, "repo": repo, "path": path,
                             "smallest": smallest, "largest": largest,
                             "n_sigma": count, "source": source})
    with open(HERE / "settings.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(HERE / "queries.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "extension", "total_count", "retrieved"])
        for key, entry in hits.items():
            writer.writerow([*key.split("|"), entry["total_count"], len(entry["items"])])
    print(f"{len(rows)} calls in {len(seen)} distinct files", file=sys.stderr)


if __name__ == "__main__":
    main()
