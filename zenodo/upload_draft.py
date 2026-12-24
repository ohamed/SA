"""Create a Zenodo DRAFT with results.zip and reserve its DOI. It never publishes.

Usage:  python zenodo/upload_draft.py
Asks for a Zenodo token with only the `deposit:write` scope (input is hidden).
Uses the Python standard library only.
"""
import getpass
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path

API = "https://zenodo.org/api/deposit/depositions"
HERE = Path(__file__).resolve().parent


def call(method, url, token, body, content_type):
    req = urllib.request.Request(url, data=body, method=method, headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": content_type,
        "User-Agent": "zenodo-draft-upload/1.0",
    })
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Zenodo returned {e.code}: {e.read().decode('utf-8', 'replace')}")


def main():
    data = (HERE / "results.zip").read_bytes()
    metadata = json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))
    token = getpass.getpass("Zenodo token (hidden): ").strip()

    dep = call("POST", API, token, b"{}", "application/json")
    print("Draft created:", dep["links"]["html"])

    up = call("PUT", dep["links"]["bucket"] + "/results.zip", token, data, "application/octet-stream")
    if up["checksum"] != "md5:" + hashlib.md5(data).hexdigest():
        raise SystemExit("Checksum mismatch after upload; delete the draft and try again.")
    print("Uploaded results.zip, checksum OK")

    dep = call("PUT", f"{API}/{dep['id']}", token,
               json.dumps({"metadata": metadata}).encode("utf-8"), "application/json")
    print("Reserved DOI:", dep["metadata"]["prereserve_doi"]["doi"])
    print("NOT published. Review the draft at the link above.")


if __name__ == "__main__":
    main()
