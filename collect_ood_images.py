"""
Collect out-of-distribution test images from public sources for OOD eval figure.
Saves to external_data/{source}/ — no API keys required.

Sources:
  midjourney   — Reddit r/midjourney
  dalle3       — Reddit r/dalle3
  flux         — Reddit r/FluxAI
  sdxl         — Civitai public API (SDXL images)
  real_photos  — Picsum Photos (curated real photography)

Usage:
  .venv/bin/python3 collect_ood_images.py
"""

import os, time, requests
from pathlib import Path
from urllib.parse import urlparse

TARGET_N = 40
OUT_ROOT = Path("external_data")
DELAY    = 0.8   # seconds between requests — be polite

HEADERS = {
    "User-Agent": "AI-detection-research/1.0 (academic; non-commercial)",
    "Accept": "application/json, image/*, */*",
}

# ── Download helper ───────────────────────────────────────────────────────────
def download(url, dest: Path) -> bool:
    try:
        r = requests.get(url, headers=HEADERS, timeout=20, stream=True)
        r.raise_for_status()
        content_type = r.headers.get("content-type", "")
        if "text/html" in content_type:
            return False  # got a login wall or redirect page
        with open(dest, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        if dest.stat().st_size < 5000:  # skip tiny/broken files
            dest.unlink()
            return False
        return True
    except Exception as e:
        print(f"    [skip] {e}")
        return False

# ── Reddit scraper ────────────────────────────────────────────────────────────
def best_image_url(post_data: dict) -> str | None:
    """Return best direct image URL from a Reddit post dict."""
    url = post_data.get("url", "")
    if url.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        return url
    # Reddit-hosted image previews
    preview = post_data.get("preview", {})
    imgs = preview.get("images", [])
    if imgs:
        return imgs[0]["source"]["url"].replace("&amp;", "&")
    # i.redd.it direct links
    if "i.redd.it" in url:
        return url
    return None

def scrape_reddit(subreddit: str, out_dir: Path, n: int = TARGET_N) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved, after = 0, None

    while saved < n:
        endpoint = f"https://www.reddit.com/r/{subreddit}/new.json?limit=100&raw_json=1"
        if after:
            endpoint += f"&after={after}"
        try:
            r = requests.get(endpoint, headers=HEADERS, timeout=15)
            if r.status_code == 429:
                print("    Rate limited — sleeping 30s")
                time.sleep(30)
                continue
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"    Reddit fetch error: {e}")
            break

        posts = data["data"]["children"]
        if not posts:
            break

        for post in posts:
            if saved >= n:
                break
            img_url = best_image_url(post["data"])
            if not img_url:
                continue
            ext  = Path(urlparse(img_url).path).suffix or ".jpg"
            dest = out_dir / f"{saved:04d}{ext}"
            if download(img_url, dest):
                saved += 1
                print(f"    [{subreddit}] {saved}/{n}  {dest.name}")
            time.sleep(DELAY)

        after = data["data"].get("after")
        if not after:
            break

    print(f"  → {saved} images in {out_dir}")
    return saved

# ── Civitai scraper (SDXL) ────────────────────────────────────────────────────
def scrape_civitai_sdxl(out_dir: Path, n: int = TARGET_N) -> int:
    """
    Civitai public image API — no auth required.
    Requests images sorted by Most Reactions this month,
    then filters to those tagged with SDXL base model.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved, cursor = 0, None

    while saved < n:
        params = {
            "limit": 100,
            "nsfw": "None",
            "sort": "Most Reactions",
            "period": "Month",
        }
        if cursor:
            params["cursor"] = cursor

        try:
            r = requests.get("https://civitai.com/api/v1/images",
                             params=params, headers=HEADERS, timeout=20)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"    Civitai error: {e}")
            break

        for item in data.get("items", []):
            if saved >= n:
                break
            # Filter to SDXL base model where metadata is available
            meta = item.get("meta") or {}
            base = str(meta.get("baseModel", "")).lower()
            if base and "xl" not in base and "sdxl" not in base:
                continue  # skip non-XL if we can tell
            img_url = item.get("url", "")
            if not img_url:
                continue
            dest = out_dir / f"{saved:04d}.jpg"
            if download(img_url, dest):
                saved += 1
                print(f"    [sdxl] {saved}/{n}  {dest.name}")
            time.sleep(DELAY)

        cursor = data.get("metadata", {}).get("nextCursor")
        if not cursor:
            break

    print(f"  → {saved} images in {out_dir}")
    return saved

# ── Picsum real photos ────────────────────────────────────────────────────────
def collect_picsum_real(out_dir: Path, n: int = TARGET_N) -> int:
    """
    Lorem Picsum — free real photography, no API key.
    Uses seed parameter for reproducible variety.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for seed in range(n * 2):
        if saved >= n:
            break
        url  = f"https://picsum.photos/seed/{seed + 200}/1024/1024"
        dest = out_dir / f"{saved:04d}.jpg"
        if download(url, dest):
            saved += 1
            print(f"    [real] {saved}/{n}  {dest.name}")
        time.sleep(DELAY)

    print(f"  → {saved} images in {out_dir}")
    return saved

# ── Main ──────────────────────────────────────────────────────────────────────
sources = [
    ("midjourney",  lambda d: scrape_reddit("midjourney", d)),
    ("dalle3",      lambda d: scrape_reddit("dalle3", d)),
    ("flux",        lambda d: scrape_reddit("FluxAI", d)),
    ("sdxl",        lambda d: scrape_civitai_sdxl(d)),
    ("real_photos", lambda d: collect_picsum_real(d)),
]

if __name__ == "__main__":
    print(f"Collecting {TARGET_N} images per source → external_data/\n")
    totals = {}
    for name, fn in sources:
        print(f"── {name} ──")
        totals[name] = fn(OUT_ROOT / name)
        print()

    print("Summary:")
    for name, count in totals.items():
        label = "REAL" if name == "real_photos" else "AI"
        status = "✓" if count >= TARGET_N * 0.8 else "⚠ low count"
        print(f"  {name:15s}  {count:3d} images  [{label}]  {status}")
