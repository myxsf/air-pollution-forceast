#!/usr/bin/env python3
import argparse
import csv
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.github.com"


def gh_get_json(url, token):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "air-pollution-dataset-downloader",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8")


def find_release(owner, repo, tag, token):
    url = f"{API}/repos/{owner}/{repo}/releases/tags/{urllib.parse.quote(tag)}"
    import json
    return json.loads(gh_get_json(url, token))


def list_assets(owner, repo, release_id, token):
    import json
    page = 1
    out = {}
    while True:
        url = f"{API}/repos/{owner}/{repo}/releases/{release_id}/assets?per_page=100&page={page}"
        arr = json.loads(gh_get_json(url, token))
        if not arr:
            break
        for a in arr:
            out[a["name"]] = a
        page += 1
    return out


def download(url, out_path, token):
    headers = {"User-Agent": "air-pollution-dataset-downloader"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            while True:
                b = resp.read(1024 * 1024)
                if not b:
                    break
                f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tag", default="dataset-v1")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    owner, repo = args.repo.split("/", 1)

    rel = find_release(owner, repo, args.tag, token)
    assets = list_assets(owner, repo, rel["id"], token)

    m_name = f"manifest_{args.tag}.csv"
    if m_name not in assets:
        print(f"manifest not found: {m_name}", file=sys.stderr)
        sys.exit(2)

    manifest_tmp = Path(f"/tmp/{m_name}")
    download(assets[m_name]["browser_download_url"], manifest_tmp, token)

    with open(manifest_tmp, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        idx = 0
        for row in reader:
            idx += 1
            rel_path = row["rel_path"]
            asset_name = row["asset_name"]
            out_path = Path(args.out_dir) / rel_path
            if out_path.exists() and out_path.stat().st_size == int(row["size"]):
                if idx % 100 == 0:
                    print(f"[{idx}] skip {rel_path}")
                continue
            a = assets.get(asset_name)
            if not a:
                print(f"missing asset for {rel_path}", file=sys.stderr)
                continue
            download(a["browser_download_url"], out_path, token)
            if idx % 20 == 0:
                print(f"[{idx}] downloaded {rel_path}")

    print("done")


if __name__ == "__main__":
    main()
