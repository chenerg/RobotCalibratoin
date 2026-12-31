"""Download the TCP projection review pages matching this checkout."""

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
TAG = "projection-v1.0"
BASE = f"https://github.com/chenerg/RobotCalibratoin/releases/download/{TAG}"
# Each archive contains one directory relative to the repository root.
PROJECTIONS = {
    "agibot/tcp_projection": "8d0494d76df72d77da8c4bd1922a51512c62f89df604c1ec4ff5689fa68df5dd",
    "yam/tcp_projection": "04f6f7411f7f2115a7694ab5c1c1c07ee60623f81b76499ce7a96a16762397f5",
    "yam/tcp_projection_tasks": "13009910fe73d8ad0db9b7aab0ba3508dfc752a34d61e5d314fbb134bf5d7991",
}


def install(directory, expected):
    target = ROOT / directory
    if target.exists() or target.is_symlink():
        print(f"已存在，跳过 {directory}（未校验本地内容）")
        return

    filename = directory.replace("/", "_") + ".zip"
    print(f"正在下载 {filename}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        archive = Path(temp) / filename
        digest = hashlib.sha256()
        with urllib.request.urlopen(f"{BASE}/{filename}", timeout=60) as src, archive.open("wb") as out:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{filename} SHA-256 校验失败")

        with zipfile.ZipFile(archive) as package:
            package.extractall(temp)
        staged = Path(temp) / directory
        if not (staged / "index.html").is_file():
            raise ValueError(f"{filename} 缺少 index.html")
        staged.rename(target)
    print(f"可打开 {target / 'index.html'}")


def main():
    parser = argparse.ArgumentParser(description="下载 TCP 投影审核页，默认下载全部，保留已有目录")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--robot", choices=["yam", "agibot"], help="只下载指定机型")
    group.add_argument("--all", action="store_true", help="下载所有机型（默认）")
    args = parser.parse_args()
    failed = False
    for directory, expected in PROJECTIONS.items():
        if args.robot and not directory.startswith(args.robot + "/"):
            continue
        try:
            install(directory, expected)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            print(f"{directory} 下载或解压失败，{error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
