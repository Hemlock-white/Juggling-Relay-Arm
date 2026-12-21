"""Upload the cloud run's files to a private Hugging Face repo as they are written (runs on the instance beside the jobs).

    tmux new -d -s hf 'python juggling/brev/hf_sync.py'          # stops by itself once ~/jobs/HF_STOP exists

Every 2 minutes, one commit per repo with every new or changed file:

- model repo (``MODEL``): checkpoints of ``~/juggling/train/act_<prefix>*`` as soon as a checkpoint folder is complete;
  result files, videos and pictures of ``~/juggling/results`` (``<prefix>*``, ``sel30_<prefix>*``, ``juggling_<prefix>*``,
  ``relay3*``) once unchanged for 30 s; job logs and the status file of ``~/jobs``.
- dataset repo (``DATASET``): a dataset folder of ``~/juggling/datasets/<prefix>*`` and its verification store, once the
  job has left ``~/jobs/upload_<name>`` (written after the spec check).

The repo and the prefixes come from ``HF_REPO`` and ``HF_PREFIXES`` (comma-separated; relay v2 rounds 3-4: v2c,v2d).

The login token stays where ``hf auth login`` put it; this script never reads or prints it. Uploaded files are listed in
``~/jobs/hf_uploaded.json`` (path, size, sha256), so the laptop can check its download against the instance.
"""
import hashlib, json, os, time, traceback
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

MODEL = DATASET = os.environ.get("HF_REPO", "Physical-AI-G3-2026-Fall/juggling-v2-round3-work")
HOME = Path.home()
J, R, TRAIN, DATA = HOME / "jobs", HOME / "juggling/results", HOME / "juggling/train", HOME / "juggling/datasets"
LEDGER = J / "hf_uploaded.json"
ROUND = tuple(os.environ.get("HF_PREFIXES", "v2c,v2d").split(","))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def candidates() -> dict[str, list[tuple[Path, str]]]:
    now, model, dataset = time.time(), [], []
    for run in sorted(p for p in TRAIN.glob("act_*") if p.name.removeprefix("act_").startswith(ROUND)):
        for f in run.glob("*.json*"):
            model.append((f, f"train/{run.name}/{f.name}"))
        for ckpt in sorted((run / "checkpoints").glob("[0-9]*")):
            files = [f for f in ckpt.rglob("*") if f.is_file()]
            if (ckpt / "pretrained_model/model.safetensors").exists() and files and now - max(f.stat().st_mtime for f in files) > 60:
                model += [(f, f"train/{run.name}/checkpoints/{f.relative_to(ckpt.parent)}") for f in files]
    for f in R.glob("*"):
        if f.is_file() and f.name.startswith((*ROUND, *(f"sel30_{r}" for r in ROUND), *(f"juggling_{r}" for r in ROUND), "relay3")) and now - f.stat().st_mtime > 30:
            model.append((f, f"results/{f.name}"))
    for f in J.glob("*"):
        if f.is_file() and f.suffix in (".log", ".txt", ".sh", ".json") and f.name != LEDGER.name:
            model.append((f, f"jobs/{f.name}"))
    for flag in J.glob("upload_*"):
        name = flag.name.removeprefix("upload_")
        # Looked up on every pass: the stores folder is made by the first spec check, after this script has started (relay v3
        # looked it up once at the start and so uploaded no store).
        stores = sorted(HOME.glob("Juggling-Relay-Arm*/stores"))
        for root, prefix in ((DATA / name, f"datasets/{name}"), *((s / name, f"stores/{name}") for s in stores)):
            dataset += [(f, f"{prefix}/{f.relative_to(root)}") for f in root.rglob("*") if f.is_file()]
    return {"model": model, "dataset": dataset}


def main() -> None:
    api = HfApi()
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    while True:
        stop = (J / "HF_STOP").exists()
        try:
            for repo_type, files in candidates().items():
                ops, new = [], {}
                for path, target in files:
                    key, st = f"{repo_type}:{target}", path.stat()
                    old = ledger.get(key)
                    if old and old["size"] == st.st_size and old["mtime"] == st.st_mtime:
                        continue
                    new[key] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": sha256(path), "local": str(path)}
                    ops.append(CommitOperationAdd(path_in_repo=target, path_or_fileobj=str(path)))
                for k in range(0, len(ops), 400):
                    api.create_commit(repo_id=MODEL if repo_type == "model" else DATASET, repo_type=repo_type, operations=ops[k : k + 400],
                                      commit_message=f"{','.join(ROUND)}: {len(ops[k : k + 400])} files")
                if ops:
                    ledger.update(new)
                    LEDGER.write_text(json.dumps(ledger, indent=1))
                    print(time.strftime("%H:%M:%S"), repo_type, len(ops), "files", flush=True)
        except Exception:  # keep going: a failed commit is retried next time
            print(time.strftime("%H:%M:%S"), "upload failed:", traceback.format_exc(limit=2).replace("\n", " | ")[-400:], flush=True)
        if stop:
            print("HF_STOP: last pass done", flush=True)
            break
        time.sleep(120)


if __name__ == "__main__":
    main()
