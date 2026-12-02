"""Turn a webpack `devtool: "eval"` development bundle into plain code.

Every module body is emitted as  eval("<JSON-encoded source>");  on its own
line. A raw newline can never occur inside a JSON string, so "\neval(\"" only
matches these module wrappers. The decoded source is inlined in place of the
eval call (same scope, same strictness), recursively for nested bundles.
"""
import json, sys

def find_string_end(text, q):
    j = q + 1
    n = len(text)
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == '"':
            return j
        if c == "\n":
            raise ValueError("raw newline inside JSON string literal")
        j += 1
    raise ValueError("unterminated string literal")

def deeval(text, depth=0, stats=None):
    stats = stats if stats is not None else {"modules": 0, "max_depth": 0}
    stats["max_depth"] = max(stats["max_depth"], depth)
    out, pos = [], 0
    while True:
        i = text.find('\neval("', pos)
        if i < 0:
            break
        start = i + 1
        q = start + len("eval(")
        j = find_string_end(text, q)
        if text[j + 1] != ")":
            raise ValueError(f"unexpected char after eval string at {j}: {text[j+1]!r}")
        code = json.loads(text[q:j + 1])
        code = deeval(code, depth + 1, stats)
        out.append(text[pos:start])
        out.append(code)
        out.append("\n")
        pos = j + 2  # skip the closing ')'; the following ';' stays
        stats["modules"] += 1
    out.append(text[pos:])
    return "".join(out)

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src, encoding="utf-8").read()
    stats = {"modules": 0, "max_depth": 0}
    res = deeval(text, 0, stats)
    open(dst, "w", encoding="utf-8").write(res)
    print(f"inlined {stats['modules']} eval'd modules (nesting depth {stats['max_depth']}), {len(text):,} -> {len(res):,} chars")
