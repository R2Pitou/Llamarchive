import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

BOOKS = {
    "alice": (11, "01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e", b"Alice was beginning"),
    "frankenstein": (84, "2b97b7f8aad508649481d8dd4f6b54f9b965ddb3ba634e9151c815f537b49e42", b"You will rejoice"),
    "pride": (1342, "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883", b"It is a truth universally"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(books):
    return {k: dict(length=len(v), sha256=sha(v)) for k, v in books.items()}


def corpus(mode, download=False):
    if mode == "toy":
        return dict(alice=b"ABCDEFGHabcdefgh", frankenstein=b"1234567890!@#$%?", pride=b"ponmlkjiPONMLKJ")
    books = {}
    for key, (number, digest, anchor) in BOOKS.items():
        path = Path(f"data/{number}.txt")
        url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
        if download and not path.exists():
            print("Downloading", url)
            with urlopen(url, timeout=45) as response:
                raw = response.read()
        else:
            raw = path.read_bytes()
        if sha(raw) != digest:
            raise ValueError(f"{url} changed: {sha(raw)}. Check edition before repinning.")
        if not path.exists():
            path.write_bytes(raw)
        start = raw.index(b"\n", raw.index(b"*** START OF THE PROJECT")) + 1
        body = raw[start:raw.index(b"*** END OF THE PROJECT", start)]
        body.decode("utf8")
        if mode == "smoke":
            start = body.index(anchor)
            body = body[start:start + 256]
        books[key] = body
    return books


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    manifest = {mode: fingerprint(corpus(mode, True)) for mode in ("full", "smoke", "toy")}
    output = json.dumps(manifest, indent=2)
    Path("data/manifest.json").write_text(output)
    print(output)
