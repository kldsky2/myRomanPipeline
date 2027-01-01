"""Read-only PyPI wheel discovery for the running interpreter."""
import sys
from urllib.parse import quote

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

import roman_doctor


def _compatible(files, name, version, tags, python):
    for file in files:
        if file.get('packagetype') != 'bdist_wheel' or file.get('yanked'):
            continue
        try:
            pkg, ver, _, wheel_tags = parse_wheel_filename(file['filename'])
            spec = SpecifierSet(file.get('requires_python') or '')
        except (InvalidWheelFilename, InvalidSpecifier):
            continue
        if pkg == name and ver == version and not tags.isdisjoint(wheel_tags) and python in spec:
            yield file


def candidates(name, old, latest):
    """Return descending stable wheel metadata in (old, latest], plus query errors."""
    rows, errors = [], []
    try:
        name = canonicalize_name(name, validate=True)
        low, high = Version(old), Version(latest)
        if low >= high:
            return rows, errors
        base = f'https://pypi.org/pypi/{name}'
        releases = roman_doctor.fetch(f'{base}/json')['releases']
        versions = []
        for key in releases.keys():
            try:
                version = Version(key)
            except InvalidVersion:
                continue
            if low < version <= high and not version.is_prerelease and not version.local:
                versions.append((version, key))
    except Exception as exc:
        return [], [f'{name}: {type(exc).__name__}: {exc}']

    tags = set(sys_tags())
    python = '.'.join(map(str, sys.version_info[:3]))
    seen = set()
    for version, key in sorted(versions, reverse=True):
        if version in seen:
            continue
        try:
            # Discover versions from the index; recheck files against the release snapshot.
            if not any(_compatible(releases[key], name, version, tags, python)):
                continue
            data = roman_doctor.fetch(f'{base}/{quote(key, safe="")}/json')
            info = data['info']
            if canonicalize_name(info['name']) != name or Version(info['version']) != version:
                raise ValueError('PyPI release identity mismatch')
            spec = info.get('requires_python') or ''
            if info.get('yanked') or python not in SpecifierSet(spec):
                continue
            files = _compatible(data['urls'], name, version, tags, python)
            wheel = min(files, key=lambda f: f['upload_time_iso_8601'], default=None)
            if wheel is None:
                continue
            requires = info.get('requires_dist')
            if requires is None:
                requires = []
            if not isinstance(requires, list) or not all(isinstance(r, str) for r in requires):
                raise ValueError('Invalid requires_dist')
            rows.append(dict(latest=str(version), requires=requires,
                             requires_python=spec or wheel.get('requires_python') or '',
                             uploaded=wheel['upload_time_iso_8601'][:10]))
            seen.add(version)
        except Exception as exc:
            errors.append(f'{name}=={key}: {type(exc).__name__}: {exc}')
    return rows, errors
