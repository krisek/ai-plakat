"""Open a GitHub pull request for a set of new files.

Each request works in its own temporary git worktree, so concurrent
requests and the shared checkout never interfere with each other.
"""
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

GITHUB_REPO = os.getenv("GITHUB_REPO", "lelekhivatal/web")
BASE_BRANCH = os.getenv("GITHUB_BASE", "main")
REPO_DIR = Path(os.getenv("DEST", "..")).resolve()


def _github_token() -> str:
    """GITHUB_TOKEN env, else the token git already uses (PVC /web/.git-credentials)."""
    token = os.getenv("GITHUB_TOKEN", "")
    if token:
        return token
    creds = REPO_DIR.parent / ".git-credentials"
    if creds.exists():
        for line in creds.read_text().splitlines():
            m = re.match(r"https://[^:]+:([^@]+)@github\.com", line.strip())
            if m:
                return m.group(1)
    return ""


def _git(args, cwd):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True,
                          capture_output=True, text=True)


def open_pr(branch_prefix: str, files: dict, commit_msg: str,
            pr_title: str, pr_body: str) -> str:
    """files maps repo-relative paths to contents (str or bytes). Returns PR URL."""
    token = _github_token()
    if not token:
        raise RuntimeError("no GitHub token (GITHUB_TOKEN or /web/.git-credentials)")

    branch = f"{branch_prefix}-{int(time.time())}"
    tmp = Path(tempfile.mkdtemp(prefix="pr-"))
    worktree = tmp / "wt"
    try:
        _git(["fetch", "origin", BASE_BRANCH], REPO_DIR)
        _git(["worktree", "add", "-b", branch, str(worktree),
              f"origin/{BASE_BRANCH}"], REPO_DIR)

        for rel, content in files.items():
            dest = worktree / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                dest.write_bytes(content)
            else:
                dest.write_text(content, encoding="utf-8")
            _git(["add", rel], worktree)

        _git(["-c", "user.name=plakat", "-c", "user.email=plakat@budavar.local",
              "commit", "-m", commit_msg], worktree)
        _git(["push", "-u", "origin", branch], worktree)

        resp = requests.post(
            f"https://api.github.com/repos/{GITHUB_REPO}/pulls",
            headers={"Authorization": f"Bearer {token}",
                     "Accept": "application/vnd.github+json"},
            json={"title": pr_title, "body": pr_body,
                  "head": branch, "base": BASE_BRANCH},
            timeout=20,
        )
        resp.raise_for_status()
        return resp.json()["html_url"]
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"git failed: {exc.stderr}") from exc
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(worktree)],
                       cwd=str(REPO_DIR), capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


def list_pull_requests() -> list[dict]:
    """All PRs (open and closed) in the site repo, with state and body.

    Each item: {url, state, merged, body}. state is 'open' or 'closed'.
    """
    token = _github_token()
    if not token:
        raise RuntimeError("no GitHub token (GITHUB_TOKEN or /web/.git-credentials)")
    out, page = [], 1
    while True:
        resp = requests.get(
            f"https://api.github.com/repos/{GITHUB_REPO}/pulls",
            params={"state": "all", "per_page": 100, "page": page},
            headers={"Authorization": f"Bearer {token}",
                     "Accept": "application/vnd.github+json"},
            timeout=20,
        )
        resp.raise_for_status()
        batch = resp.json()
        out += [{"url": p["html_url"], "state": p["state"],
                 "merged": p.get("merged_at") is not None,
                 "body": p.get("body") or ""} for p in batch]
        if len(batch) < 100:
            break
        page += 1
    return out

