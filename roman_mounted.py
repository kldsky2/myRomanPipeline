"""List Roman public PID directories or inventory selected PIDs by filename only."""
import argparse
import csv
import os
import re
import stat
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from roman_archive import program_id

PUBLIC = Path('/s3/stpubdata/roman/public')
FRAME = re.compile(r'r(\d{19})_(\d{4})_(wfi(?:0[1-9]|1[0-8]))_([a-z0-9]+)_([a-z0-9]+)\.[a-z0-9.]+')
TILE = re.compile(r'r\d{5}_p_v(\d{14})_[a-z0-9]+_([a-z0-9]+)_([a-z0-9]+)\.[a-z0-9.]+')


def identify(name, pid):
    low = name.lower()
    if not low.startswith(f'r{int(pid):05d}'):
        return None
    m = FRAME.fullmatch(low)
    if m:
        visit, number, detector, band, kind = m.groups()
        return visit, 'r' + visit + '_' + number, detector.upper(), band.upper(), kind
    m = TILE.fullmatch(low)
    if m:
        visit, band, kind = m.groups()
        return f'{int(pid):05d}' + visit, '', '', band.upper(), kind
    return None


def directory(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(mode):
        raise OSError(f'Not a real directory: {path}')
    return True


def inventory(root, pid, args, files):
    base = root / pid
    visits, exposures, counts = set(), set(), Counter()
    ignored = errors = 0
    present = []
    try:
        if not directory(base):
            return 'MISSING_PID', '', 0, 0, 0, 0, ''
        for level in sorted(set(args.level)):
            folder = base / ('L' + level)
            if not directory(folder):
                print(f'{pid} L{level}: not visible', file=sys.stderr)
                continue
            present.append('L' + level)
            with os.scandir(folder) as entries:
                for item in entries:
                    if not item.is_file(follow_symlinks=False):
                        ignored += 1
                        continue
                    parsed = identify(item.name, pid)
                    if not parsed:
                        ignored += 1
                        continue
                    visit, exposure, detector, band, kind = parsed
                    if any(wanted and value not in wanted for wanted, value in (
                            (args.filters, band), (args.kind, kind),
                            (args.detector, detector), (args.visit, visit))):
                        continue
                    if exposure:
                        visits.add(visit)
                        exposures.add(exposure)
                    counts[f'L{level}/{band}/{kind}'] += 1
                    if files:
                        files.writerow([pid, level, visit, exposure, detector, band, kind, item.path])
                    if args.verbose:
                        print(item.path)
    except OSError as exc:
        print(f'{pid}: incomplete scan: {exc}', file=sys.stderr)
        errors += 1
    status = 'INCOMPLETE' if errors else 'NO_LEVELS' if not present else 'MATCH' if counts else 'NO_MATCH'
    groups = ' '.join(f'{key}={n}' for key, n in sorted(counts.items()))
    return status, ' '.join(present), len(visits), len(exposures), sum(counts.values()), ignored, groups


def main(argv):
    p = argparse.ArgumentParser(prog='roman.py archive --mounted', description=__doc__, allow_abbrev=False)
    p.add_argument('--mounted', action='store_true', required=True, help=argparse.SUPPRESS)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument('--list-pids', action='store_true', help='List numeric directories only (default)')
    choice.add_argument('--pid', nargs='+', type=program_id, action='extend')
    p.add_argument('--from', dest='root', type=Path, default=PUBLIC, help=f'Public directory containing PIDs (default: {PUBLIC})')
    p.add_argument('--level', nargs='+', choices=list('1234'))
    p.add_argument('--kind', nargs='+', type=str.lower)
    p.add_argument('--filters', nargs='+', type=str.upper)
    p.add_argument('--detector', nargs='+', type=str.upper)
    p.add_argument('--visit', nargs='+')
    p.add_argument('--verbose', action='store_true', help='Print each matched path')
    p.add_argument('--out', type=Path, help='New report directory outside the mount')
    a = p.parse_args(argv)
    if not a.pid and any((a.level, a.kind, a.filters, a.detector, a.visit)):
        p.error('Select --pid before filtering files')
    a.level = a.level or list('1234')
    root = a.root.expanduser().resolve(strict=True)
    if not root.is_dir():
        p.error(f'Not a directory: {root}')
    print(f'Mounted directory: {root} | names only; no MAST or product validation')
    with ExitStack() as stack:
        if a.out:
            out = a.out.expanduser().resolve()
            if out.is_relative_to(root) or a.out.expanduser().is_symlink():
                p.error('Use a new report directory outside the public tree')
            out.mkdir(parents=True, exist_ok=False)
            print('Report:', out)

        def report(name, header):
            if not a.out:
                return None
            writer = csv.writer(stack.enter_context((out / name).open('x', newline='', encoding='utf8')))
            writer.writerow(header.split())
            return writer

        if not a.pid:
            with os.scandir(root) as entries:
                ids = sorted((e.name for e in entries if re.fullmatch(r'[1-9][0-9]{0,4}', e.name)
                              and e.is_dir(follow_symlinks=False)), key=int)
            print(f'PID directories ({len(ids)}):', ' '.join(ids))
            table = report('programs.csv', 'pid path')
            for pid in ids:
                if table:
                    table.writerow([pid, root / pid])
                if a.verbose:
                    print(root / pid)
            return 0
        header = 'pid status visible_levels frame_visits exposures files skipped groups'
        table = report('programs.csv', header)
        files = report('files.csv', 'pid level visit exposure detector band kind path')
        print(header.replace(' ', ' | '))
        failed = False
        for pid in dict.fromkeys(a.pid):
            row = (pid, *inventory(root, pid, a, files))
            failed |= row[1] not in ('MATCH', 'NO_MATCH')
            print(*row, sep=' | ', flush=True)
            if table:
                table.writerow(row)
        return int(failed)
