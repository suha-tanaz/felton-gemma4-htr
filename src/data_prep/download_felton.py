import os
import sys
import json
import re
import time
import socket
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Tuple

TOKEN = os.environ.get("DROPBOX_ACCESS_TOKEN", "")
DEFAULT_OUTPUT_DIR = "/storage/ice1/9/2/stanaz3/felton_dataset"
WATCHDOG_TIMEOUT_SECONDS = 30
MAX_RETRIES = 3

def call_dropbox_api(endpoint: str, payload: dict, is_download: bool = False) -> bytes:
    """Executes a Dropbox API call with an active watchdog socket timeout and retries."""
    if not TOKEN:
        raise RuntimeError("DROPBOX_ACCESS_TOKEN environment variable is not set.")
    headers = {"Authorization": f"Bearer {TOKEN}"}
    if is_download:
        headers["Dropbox-API-Arg"] = json.dumps(payload)
        data = None
    else:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(endpoint, data=data, headers=headers)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=WATCHDOG_TIMEOUT_SECONDS) as resp:
                return resp.read()
        except (socket.timeout, urllib.error.URLError, TimeoutError) as e:
            print(f"[Watchdog Warn] Timeout/Error on {endpoint} (Attempt {attempt}/{MAX_RETRIES}): {e}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 * attempt)
    return b""

def list_folder_entries(path: str) -> List[dict]:
    endpoint = "https://api.dropboxapi.com/2/files/list_folder"
    raw = call_dropbox_api(endpoint, {"path": path})
    res = json.loads(raw.decode("utf-8"))
    entries = res.get("entries", [])
    cursor = res.get("cursor")
    has_more = res.get("has_more", False)

    while has_more:
        endpoint_cont = "https://api.dropboxapi.com/2/files/list_folder/continue"
        raw_cont = call_dropbox_api(endpoint_cont, {"cursor": cursor})
        res_cont = json.loads(raw_cont.decode("utf-8"))
        entries.extend(res_cont.get("entries", []))
        cursor = res_cont.get("cursor")
        has_more = res_cont.get("has_more", False)

    return entries

def extract_doc_clean_text(raw_bytes: bytes) -> str:
    """Extracts human transcription text from legacy Word 97-2003 OLE2 .doc files."""
    runs = re.findall(rb"[\x20-\x7e\r\n\t]{10,}", raw_bytes)
    cleaned = []
    boilerplate = {
        b"Microsoft", b"Normal", b"Heading", b"Times New Roman", b"Default",
        b"Root Entry", b"WordDocument", b"Table", b"Data", b"schema", b"w:", b"xml",
        b"DocumentSummaryInformation", b"CompObj", b"SummaryInformation"
    }
    for r in runs:
        if not any(b in r for b in boilerplate):
            line = r.decode("latin1", errors="ignore").strip()
            if line:
                cleaned.append(line)
    return "\n".join(cleaned).strip()

def natural_sort_key(name: str) -> int:
    match = re.search(r'p\.?(\d+)', name, re.IGNORECASE)
    if match:
        return int(match.group(1))
    digits = re.findall(r'\d+', name)
    return int(digits[0]) if digits else 9999

def download_and_align_dataset(output_dir: str, limit: Optional[int] = None):
    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Scanning Dropbox collections...")
    scan_folders = list_folder_entries("/Felton Letters.Scans")
    trans_files = list_folder_entries("/Felton Letters.Transcriptions")

    def get_prefix(s: str) -> Optional[str]:
        m = re.match(r"^(\d{3})", s)
        return m.group(1) if m else None

    scans_map = {get_prefix(f["name"]): f for f in scan_folders if get_prefix(f["name"])}
    trans_map = {get_prefix(t["name"]): t for t in trans_files if get_prefix(t["name"])}

    matched_keys = sorted(set(scans_map.keys()) & set(trans_map.keys()))
    print(f"[*] Found {len(matched_keys)} matched letters between Scans and Transcriptions.")

    if limit:
        matched_keys = matched_keys[:limit]
        print(f"[*] Selected subset of {len(matched_keys)} letters for this run.")

    manifest = []

    for idx, prefix in enumerate(matched_keys, 1):
        scan_entry = scans_map[prefix]
        trans_entry = trans_map[prefix]
        letter_id = f"letter_{prefix}"
        letter_dir = os.path.join(output_dir, letter_id)
        os.makedirs(letter_dir, exist_ok=True)

        print(f"\n[{idx}/{len(matched_keys)}] Processing {letter_id}: {scan_entry['name']}")

        # 1. Download and extract ground-truth transcription
        gt_path = os.path.join(letter_dir, "ground_truth.txt")
        if not os.path.exists(gt_path):
            print(f"  -> Downloading transcription: {trans_entry['name']}")
            doc_bytes = call_dropbox_api(
                "https://content.dropboxapi.com/2/files/download",
                {"path": trans_entry["path_lower"]},
                is_download=True
            )
            clean_gt = extract_doc_clean_text(doc_bytes)
            with open(gt_path, "w", encoding="utf-8") as f:
                f.write(clean_gt)
            print(f"  -> Saved ground truth ({len(clean_gt)} characters)")
        else:
            with open(gt_path, "r", encoding="utf-8") as f:
                clean_gt = f.read()
            print(f"  -> Using cached ground truth ({len(clean_gt)} characters)")

        # 2. List and download page scans
        scan_files = list_folder_entries(scan_entry["path_lower"])
        image_files = [f for f in scan_files if f["name"].lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
        # Exclude envelope unless it is the only image
        pages = [f for f in image_files if "envelope" not in f["name"].lower()]
        if not pages and image_files:
            pages = image_files
        pages.sort(key=lambda x: natural_sort_key(x["name"]))

        saved_page_paths = []
        for p in pages:
            local_img_path = os.path.join(letter_dir, p["name"])
            if not os.path.exists(local_img_path) or os.path.getsize(local_img_path) == 0:
                print(f"  -> Downloading scan: {p['name']} ({p.get('size', 0):,} bytes)")
                img_bytes = call_dropbox_api(
                    "https://content.dropboxapi.com/2/files/download",
                    {"path": p["path_lower"]},
                    is_download=True
                )
                if len(img_bytes) > 0:
                    with open(local_img_path, "wb") as f:
                        f.write(img_bytes)
                else:
                    print(f"  [Warn] Empty bytes returned for {p['name']}")
            saved_page_paths.append(local_img_path)

        manifest.append({
            "letter_id": letter_id,
            "scan_folder_name": scan_entry["name"],
            "transcription_file_name": trans_entry["name"],
            "ground_truth_path": gt_path,
            "char_count": len(clean_gt),
            "word_count": len(clean_gt.split()),
            "pages": saved_page_paths
        })

    manifest_path = os.path.join(output_dir, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[✓] Completed dataset download & alignment! Manifest saved to: {manifest_path}")

if __name__ == "__main__":
    limit_arg = int(sys.argv[1]) if len(sys.argv) > 1 else None
    out_dir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_DIR
    download_and_align_dataset(out_dir, limit=limit_arg)

