import os
import argparse
import re
import dropbox
import img2pdf

# Set DROPBOX_ACCESS_TOKEN in  environment before running: export DROPBOX_ACCESS_TOKEN="..."
DROPBOX_ACCESS_TOKEN = os.environ.get("DROPBOX_ACCESS_TOKEN", "")

# Target the path in your own account. 
# Make sure it matches the path string exactly as in root files window.
DROPBOX_TARGET_FOLDER = "/003.05.08.1867Unk.toE.A.Steele"

def natural_sort_key(entry_name):
    """
    Extracts the digit string following 'p.' and turns it into an integer.
    Example: 'p.2_scan.jpg' -> 2
    """
    match = re.search(r'p\.(\d+)', entry_name)
    if match:
        return int(match.group(1))
    
    numbers = re.findall(r'\d+', entry_name)
    if numbers:
        return int(numbers[0])
        
    return 999999

def download_and_compile(output_pdf_path):
    if not DROPBOX_ACCESS_TOKEN:
        raise RuntimeError("DROPBOX_ACCESS_TOKEN environment variable is not set.")
    print(f"Connecting to account storage and scanning: {DROPBOX_TARGET_FOLDER}")
    dbx = dropbox.Dropbox(DROPBOX_ACCESS_TOKEN)
    
    # Natively look inside your personal folder setup
    res = dbx.files_list_folder(DROPBOX_TARGET_FOLDER)
    all_entries = list(res.entries)
    while res.has_more:
        res = dbx.files_list_folder_continue(res.cursor)
        all_entries.extend(res.entries)
        
    file_entries = [e for e in all_entries if isinstance(e, dropbox.files.FileMetadata)]
    
    # Sort files sequentially by their text numbers
    file_entries.sort(key=lambda e: natural_sort_key(e.name))
    
    if not file_entries:
        raise FileNotFoundError(f"No files discovered inside the directory path: {DROPBOX_TARGET_FOLDER}")
        
    print(f"Validated {len(file_entries)} total files inside folder. Beginning downloads...")
    image_bytes_list = []
    
    for entry in file_entries:
        # Ignore subfolders or mismatched tracker log formats if present
        if not entry.name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            continue
            
        print(f" -> Downloading file stream: {entry.name}...")
        
        # Pull file chunks cleanly via the direct account lower path descriptor
        _, response = dbx.files_download(entry.path_lower)
        image_bytes_list.append(response.content)

    if not image_bytes_list:
        raise ValueError("No valid images could be collected from the target location.")

    print(f"\nStitching all {len(image_bytes_list)} files into structural PDF: {output_pdf_path}")
    with open(output_pdf_path, "wb") as f:
        f.write(img2pdf.convert(image_bytes_list))
        
    print("Data download and PDF aggregation complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_pdf_path", required=True)
    args = parser.parse_args()
    
    download_and_compile(args.output_pdf_path)
