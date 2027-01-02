"""Download the original five benchmark datasets and splits from pinned HyperGCN."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

COMMIT = "de049387d8d8c9fe6ebab83cb4b49cacfd4ed534"
URL = "https://github.com/malllabiisc/HyperGCN.git"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="datasets")
    args = parser.parse_args()
    root = Path(args.data_root)
    if root.exists():
        raise SystemExit(f"{root} exists; refusing to overwrite. Choose another --data-root.")
    with tempfile.TemporaryDirectory() as temp:
        repo = Path(temp) / "repo"
        subprocess.run(["git", "init", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "fetch", "--depth", "1", URL, COMMIT], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"], check=True)
        if subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() != COMMIT:
            raise RuntimeError("Unexpected dataset source revision")
        root.mkdir(parents=True)
        for part in ("cocitation", "coauthorship"):
            shutil.copytree(repo / "data" / part, root / part)
        shutil.copyfile(repo / "LICENSE", root / "LICENSE-HyperGCN.txt")
        (root / "SOURCE.txt").write_text(f"{URL}\n{COMMIT}\n")
    print(f"Downloaded fixed benchmark splits to {root}")


if __name__ == "__main__":
    main()
