"""Read-only check of reachable Git history before changing repository visibility.

Reports paths and finding categories, never matching credential values. This is
pattern screening, not a guarantee that all private or third-party material has
been identified. It does not infer redistribution permission from a clean scan.
"""
from pathlib import Path
import json
import re
import subprocess
import sys


def git(*args):
    return subprocess.check_output(['git', *args])


def main():
    root = Path(git('rev-parse', '--show-toplevel').decode().strip())
    if Path.cwd().resolve() != root.resolve():
        raise SystemExit('Run from the repository root.')
    records = git('rev-list', '--objects', '--all').decode().splitlines()
    patterns = {
        'GitHub token': re.compile(rb'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b'),
        'AWS access-key identifier': re.compile(rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
        'Private key': re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
        'OpenAI-style key': re.compile(rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{40,}\b'),
    }
    findings = []
    checked = 0
    process = subprocess.Popen(['git', 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for record in records:
            object_id, _, name = record.partition(' ')
            process.stdin.write((object_id + '\n').encode())
            process.stdin.flush()
            header = process.stdout.readline().split()
            if len(header) != 3:
                raise RuntimeError('Unexpected Git object response.')
            size = int(header[2])
            data = process.stdout.read(size)
            if len(data) != size or process.stdout.read(1) != b'\n':
                raise RuntimeError('Incomplete Git object response.')
            if header[1] != b'blob':
                continue
            checked += 1
            categories = []
            path = Path(name)
            parts = path.parts
            if size >= 100 * 1024 * 1024:
                categories.append('Object at or above 100 MiB')
            if path.suffix.lower() == '.mat':
                categories.append('Raw MATLAB recording in reachable history')
            if any(part in {'.venv', '.ssh', '__pycache__'} for part in parts):
                categories.append('Local-only directory in reachable history')
            if path.name == '.env' or (path.name.startswith('.env.') and path.name != '.env.example'):
                categories.append('Environment file in reachable history')
            if 'chatgpt chat' in name.lower():
                categories.append('Private chat export in reachable history')
            if b'\0' not in data:
                categories.extend(label for label, pattern in patterns.items() if pattern.search(data))
            if categories:
                findings.append({'path': name or '(unnamed object)', 'object': object_id, 'categories': categories})
    finally:
        process.stdin.close()
        process.stdout.close()
        process.wait()
    result = {
        'head_commit': git('rev-parse', 'HEAD').decode().strip(),
        'scope': 'All objects reachable from all local Git refs, including fetched remote refs and tags',
        'blob_objects_checked': checked,
        'findings': findings,
        'limitations': 'Pattern screening of text blobs and paths; does not establish dataset permissions, code ownership, or absence of all personal information. Historical results and course artifacts remain visible if the repository becomes public.',
    }
    print(json.dumps(result, indent=2))
    if findings:
        raise SystemExit(1)
    print('No findings in the configured checks. No files or Git refs were modified.')


if __name__ == '__main__':
    main()
