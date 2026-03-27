#!/usr/bin/env python3
import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.github.com"


def gh_request(url, token, method="GET", data=None, content_type="application/json"):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "air-pollution-dataset-uploader",
    }
    if data is not None and content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, method=method, headers=headers, data=data)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read(), resp.getcode(), dict(resp.headers)


def find_release(owner, repo, tag, token):
    url = f"{API}/repos/{owner}/{repo}/releases/tags/{urllib.parse.quote(tag)}"
    try:
        body, _, _ = gh_request(url, token)
        return json.loads(body.decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def create_release(owner, repo, tag, token):
    url = f"{API}/repos/{owner}/{repo}/releases"
    payload = {
        "tag_name": tag,
        "name": tag,
        "draft": False,
        "prerelease": False,
        "generate_release_notes": False,
        "body": "Dataset assets uploaded in file form for zero-extra-local-space backup.",
    }
    body, _, _ = gh_request(url, token, method="POST", data=json.dumps(payload).encode("utf-8"))
    return json.loads(body.decode("utf-8"))


def list_assets(owner, repo, release_id, token):
    page = 1
    out = {}
    while True:
        url = f"{API}/repos/{owner}/{repo}/releases/{release_id}/assets?per_page=100&page={page}"
        body, _, _ = gh_request(url, token)
        arr = json.loads(body.decode("utf-8"))
        if not arr:
            break
        for a in arr:
            out[a["name"]] = a
        page += 1
    return out


def rel_to_asset_name(rel_path):
    raw = rel_path.replace("\\", "/").encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"f_{b64}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def upload_asset(upload_url_tmpl, token, asset_name, file_path):
    upload_url = upload_url_tmpl.split("{")[0]
    url = f"{upload_url}?name={urllib.parse.quote(asset_name)}"
    with open(file_path, "rb") as f:
        data = f.read()
    return gh_request(url, token, method="POST", data=data, content_type="application/octet-stream")


def walk_files(root):
    root = Path(root)
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != ".DS_Store":
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="owner/repo")
    ap.add_argument("--tag", default="dataset-v1")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--manifest", default="data_release_manifest.csv")
    ap.add_argument("--sleep", type=float, default=0.1)
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        print("GITHUB_TOKEN is required", file=sys.stderr)
        sys.exit(2)

    owner, repo = args.repo.split("/", 1)

    rel = find_release(owner, repo, args.tag, token)
    if rel is None:
        rel = create_release(owner, repo, args.tag, token)
        print(f"Created release: {rel['id']}")
    else:
        print(f"Using existing release: {rel['id']}")

    existing = list_assets(owner, repo, rel["id"], token)
    print(f"Existing assets: {len(existing)}")

    rows = ["rel_path,size,sha256,asset_name"]
    total = 0
    uploaded = 0
    skipped = 0

    root = Path(args.data_dir).resolve()
    for p in walk_files(root):
        total += 1
        rel_path = p.relative_to(root).as_posix()
        asset_name = rel_to_asset_name(rel_path)
        size = p.stat().st_size
        digest = sha256_file(p)

        if asset_name in existing:
            skipped += 1
            rows.append(f"{rel_path},{size},{digest},{asset_name}")
            if total % 100 == 0:
                print(f"[{total}] skip={skipped} upload={uploaded}")
            continue

        for attempt in range(1, 6):
            try:
                upload_asset(rel["upload_url"], token, asset_name, str(p))
                uploaded += 1
                break
            except Exception as e:
                if attempt == 5:
                    raise
                print(f"retry {attempt} for {rel_path}: {e}")
                time.sleep(2 * attempt)

        rows.append(f"{rel_path},{size},{digest},{asset_name}")
        if total % 20 == 0:
            print(f"[{total}] skip={skipped} upload={uploaded}")
        time.sleep(args.sleep)

    manifest_path = Path(args.manifest).resolve()
    manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    m_name = f"manifest_{args.tag}.csv"
    if m_name not in existing:
        upload_asset(rel["upload_url"], token, m_name, str(manifest_path))
        print(f"Uploaded {m_name}")
    else:
        print(f"{m_name} already exists")

    print(f"Done total={total} uploaded={uploaded} skipped={skipped}")


if __name__ == "__main__":
    main()
