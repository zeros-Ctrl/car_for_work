#!/usr/bin/env python3
"""Patch ONLY MPPI near-goal handoff parameters in an existing nav2_params.yaml.

Usage:
  python3 apply_mppi_terminal_path_mode.py /path/to/nav2_params.yaml

A timestamped .bak file is created before modification.
All other YAML text / tuning remains unchanged.
"""
from __future__ import annotations
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

TARGETS = {
    "CostCritic": ("near_goal_distance", "0.10"),
    "GoalCritic": ("threshold_to_consider", "0.12"),
    "PathAlignCritic": ("threshold_to_consider", "0.12"),
    "PathFollowCritic": ("threshold_to_consider", "0.12"),
    "PathAngleCritic": ("threshold_to_consider", "0.12"),
    "PreferForwardCritic": ("threshold_to_consider", "0.12"),
}

def patch_text(text: str) -> tuple[str, dict[str, tuple[str, str]]]:
    lines = text.splitlines(True)
    changed: dict[str, tuple[str, str]] = {}
    section = None
    section_indent = None

    for i, line in enumerate(lines):
        msec = re.match(r'^(\s{6})(CostCritic|GoalCritic|PathAlignCritic|PathFollowCritic|PathAngleCritic|PreferForwardCritic):\s*(?:#.*)?$', line.rstrip('\n'))
        if msec:
            section = msec.group(2)
            section_indent = len(msec.group(1))
            continue

        if section is None:
            continue

        stripped = line.lstrip(' ')
        indent = len(line) - len(stripped)
        if stripped.strip() and indent <= section_indent:
            section = None
            section_indent = None
            continue

        key, new_value = TARGETS[section]
        mk = re.match(rf'^(\s*){re.escape(key)}:\s*([^#\n]+?)(\s*(?:#.*)?)(\n?)$', line)
        if mk:
            old_value = mk.group(2).strip()
            lines[i] = f"{mk.group(1)}{key}: {new_value}{mk.group(3)}{mk.group(4)}"
            changed[section] = (old_value, new_value)
            section = None
            section_indent = None

    missing = [name for name in TARGETS if name not in changed]
    if missing:
        raise RuntimeError("Did not find expected keys in sections: " + ", ".join(missing))
    return ''.join(lines), changed

def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python3 apply_mppi_terminal_path_mode.py /path/to/nav2_params.yaml", file=sys.stderr)
        return 2
    path = Path(sys.argv[1]).expanduser().resolve()
    if not path.is_file():
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        return 2
    old = path.read_text()
    new, changed = patch_text(old)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = path.with_name(path.name + f'.bak_{stamp}')
    shutil.copy2(path, backup)
    path.write_text(new)
    print(f"Backup: {backup}")
    print(f"Patched: {path}")
    for section, (before, after) in changed.items():
        key = TARGETS[section][0]
        print(f"  {section}.{key}: {before} -> {after}")
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
