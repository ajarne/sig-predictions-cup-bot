#!/usr/bin/env python3
"""s3io.py - move code and results between this server and its private S3 bucket.

  s3io.py pull            bring ~/sig-bot up to date with code/manifest.json: every file listed there is
                          fetched from code/files/<name> when its SHA-256 differs, checked, and replaced
                          atomically (files not in the manifest, like data/, are left alone)
  s3io.py push FILE...    upload files to out/files/<path relative to ~/sig-bot>
"""
import hashlib
import json
import os
import sys

import boto3

BUCKET = os.environ["SIGBOT_BUCKET"]
BOT_DIR = os.path.abspath(os.path.expanduser(os.environ.get("SIGBOT_DIR", "~/sig-bot")))
s3 = boto3.client("s3", region_name=os.environ.get("AWS_DEFAULT_REGION", "eu-north-1"),
                  endpoint_url=os.environ.get("SIGBOT_S3_ENDPOINT") or None)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def pull():
    man = json.loads(s3.get_object(Bucket=BUCKET, Key="code/manifest.json")["Body"].read())
    modes = man.get("modes", {})
    os.makedirs(BOT_DIR, exist_ok=True)
    changed, same = [], 0
    for name, sha in sorted(man["files"].items()):
        dest = os.path.abspath(os.path.join(BOT_DIR, name))
        if os.path.commonpath([BOT_DIR, dest]) != BOT_DIR:
            sys.exit("refusing a path outside %s: %s" % (BOT_DIR, name))
        try:
            with open(dest, "rb") as f:
                if _sha(f.read()) == sha:
                    same += 1
                    continue
        except FileNotFoundError:
            pass
        data = s3.get_object(Bucket=BUCKET, Key="code/files/" + name)["Body"].read()
        if _sha(data) != sha:
            sys.exit("checksum mismatch for %s: got %s, expected %s" % (name, _sha(data)[:12], sha[:12]))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.chmod(tmp, int(str(modes.get(name, "644")), 8))
        os.replace(tmp, dest)
        changed.append(name)
    print("code version %s: %d updated %s, %d already current" % (
        man.get("version", "?"), len(changed), changed, same))


def push(paths):
    for path in paths:
        full = os.path.abspath(path)
        rel = os.path.relpath(full, BOT_DIR) if full.startswith(BOT_DIR + os.sep) else os.path.basename(full)
        with open(full, "rb") as f:
            s3.put_object(Bucket=BUCKET, Key="out/files/" + rel, Body=f.read())
        print("pushed", rel)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "pull":
        pull()
    elif len(sys.argv) >= 3 and sys.argv[1] == "push":
        push(sys.argv[2:])
    else:
        sys.exit(__doc__)
