"""Bronze ingestion: land raw files unchanged, with a hash manifest and retries."""
import os
import shutil

from .common import ensure_dir, path, retry, sha256_file, sha256_obj, write_json, now_iso


def land_raw(run_id, audit, settings, inject_failures=0):
    """Copy every file under data/raw into lake/bronze/<run_id>/raw and write a manifest.

    inject_failures > 0 makes the first N copy attempts fail; used to demonstrate retries.
    Returns the manifest (list of entries) and the dataset version (hash of the manifest).
    """
    src_root = path("data", "raw")
    dst_root = ensure_dir(path("lake", "bronze", run_id, "raw"))
    state = {"remaining_failures": inject_failures}
    entries = []

    for dirpath, _, filenames in os.walk(src_root):
        for name in sorted(filenames):
            src = os.path.join(dirpath, name)
            rel = os.path.relpath(src, src_root).replace("\\", "/")
            dst = os.path.join(dst_root, rel)

            def copy_one(src=src, dst=dst, rel=rel):
                if state["remaining_failures"] > 0:
                    state["remaining_failures"] -= 1
                    raise IOError(f"transient read error on {rel}")
                ensure_dir(os.path.dirname(dst))
                shutil.copyfile(src, dst)

            retry(copy_one, settings["retry"]["max_attempts"], settings["retry"]["backoff_seconds"],
                  audit=audit, stage="ingest", label=rel)
            entry = {"path": rel, "sha256": sha256_file(dst), "bytes": os.path.getsize(dst),
                     "landed_at": now_iso()}
            entries.append(entry)
            audit.event("ingest", "landed", path=rel, sha256=entry["sha256"], bytes=entry["bytes"])

    entries.sort(key=lambda e: e["path"])
    dataset_version = sha256_obj([(e["path"], e["sha256"]) for e in entries])
    write_json(path("lake", "bronze", run_id, "manifest.json"),
               {"run_id": run_id, "dataset_version": dataset_version, "files": entries})
    audit.event("ingest", "completed", files=len(entries), dataset_version=dataset_version)
    return entries, dataset_version
