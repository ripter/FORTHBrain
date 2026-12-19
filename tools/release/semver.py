#!/usr/bin/env python3
"""Semantic-version tag parsing and precedence for FORTHBrain releases.

Supported release tags are ``v`` followed by a SemVer 2.0.0 version:
``vMAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``.  Precedence follows SemVer 2.0:
numeric prerelease identifiers compare numerically, numeric identifiers sort
below alphanumeric identifiers, a longer prerelease prefix sorts above a shorter
one, and a stable release sorts above every prerelease of the same core version.
Build metadata is accepted for validation but ignored for precedence.

This module uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

_NUM = r"(?:0|[1-9]\d*)"
_PRE_ID = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_BODY = re.compile(
    rf"(?P<major>{_NUM})\.(?P<minor>{_NUM})\.(?P<patch>{_NUM})"
    rf"(?:-(?P<prerelease>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)


class InvalidVersion(ValueError):
    """Raised when a release tag is not a supported semantic version."""


@dataclass(frozen=True)
class SemVer:
    tag: str
    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...]
    build: Tuple[str, ...]

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def version(self) -> str:
        return self.tag[1:]

    @property
    def precedence_key(self) -> Tuple:
        if not self.prerelease:
            pre = (1, ())
        else:
            ids = tuple(
                (0, int(part)) if part.isdigit() else (1, part)
                for part in self.prerelease
            )
            pre = (0, ids)
        # Build metadata is intentionally omitted from precedence.
        return (self.major, self.minor, self.patch, pre)

    def to_json(self) -> dict:
        return {
            "tag": self.tag,
            "version": self.version,
            "major": self.major,
            "minor": self.minor,
            "patch": self.patch,
            "prerelease": list(self.prerelease),
            "build": list(self.build),
            "is_prerelease": self.is_prerelease,
        }


def parse_tag(tag: str) -> SemVer:
    if not isinstance(tag, str) or not tag:
        raise InvalidVersion("release version tag must be a non-empty string (e.g. v0.1.0-alpha.2)")
    if not tag.startswith("v") or tag.startswith("vv") or len(tag) < 2:
        raise InvalidVersion(f"release version tag must start with 'v': {tag!r}")
    if any(ch.isspace() for ch in tag):
        raise InvalidVersion(f"release version tag contains whitespace: {tag!r}")
    match = _SEMVER_BODY.fullmatch(tag[1:])
    if match is None:
        raise InvalidVersion(
            f"release version tag is not a supported SemVer 2.0 tag "
            f"(expected vMAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]): {tag!r}"
        )
    pre_raw = match.group("prerelease")
    build_raw = match.group("build")
    return SemVer(
        tag=tag,
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre_raw.split(".")) if pre_raw else (),
        build=tuple(build_raw.split(".")) if build_raw else (),
    )


def compare(left: SemVer, right: SemVer) -> int:
    lk, rk = left.precedence_key, right.precedence_key
    if lk < rk:
        return -1
    if lk > rk:
        return 1
    return 0


def sort_tags(tags) -> list:
    """Return tags sorted ascending by SemVer precedence (stable on ties)."""
    import functools

    parsed = [parse_tag(t) if isinstance(t, str) else t for t in tags]
    return [t.tag for t in sorted(parsed, key=functools.cmp_to_key(lambda a, b: compare(a, b)))]


def highest_tag(tags):
    """Return the highest-precedence tag string, or None if empty/invalid-free."""
    valid = []
    for raw in tags:
        try:
            valid.append(parse_tag(raw) if isinstance(raw, str) else raw)
        except InvalidVersion:
            continue
    if not valid:
        return None
    import functools

    return max(valid, key=functools.cmp_to_key(compare)).tag


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_val = sub.add_parser("validate", help="validate one release tag")
    p_val.add_argument("tag")
    p_val.add_argument("--json", action="store_true")
    p_cmp = sub.add_parser("compare", help="compare two release tags by SemVer precedence")
    p_cmp.add_argument("left")
    p_cmp.add_argument("right")
    p_sort = sub.add_parser("sort", help="sort release tags ascending by SemVer precedence")
    p_sort.add_argument("tags", nargs="+")
    args = parser.parse_args(argv)

    if args.command == "validate":
        try:
            sv = parse_tag(args.tag)
        except InvalidVersion as exc:
            if args.json:
                print(json.dumps({"tag": args.tag, "valid": False, "error": str(exc)}))
            else:
                print(f"invalid: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps({"valid": True, **sv.to_json()}, sort_keys=True))
        else:
            print(f"valid {sv.tag} (prerelease={str(sv.is_prerelease).lower()})")
        return 0
    if args.command == "compare":
        try:
            l, r = parse_tag(args.left), parse_tag(args.right)
        except InvalidVersion as exc:
            print(f"invalid: {exc}", file=sys.stderr)
            return 2
        print(compare(l, r))
        return 0
    if args.command == "sort":
        try:
            print("\n".join(sort_tags(args.tags)))
        except InvalidVersion as exc:
            print(f"invalid: {exc}", file=sys.stderr)
            return 2
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
