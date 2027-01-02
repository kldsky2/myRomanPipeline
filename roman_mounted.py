"""List Roman public PID directories or inventory selected PIDs by filename or L2 exposure time."""
import argparse
import csv
import os
import re
import sqlite3
import stat
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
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


def utc_mtime(ns):
    seconds, fraction = divmod(ns, 1_000_000_000)
    return datetime.fromtimestamp(seconds, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S') + f'.{fraction:09d}Z'


def timing_cache(stack, root):
    folder = (Path.home() / '.cache/myRomanPipeline').resolve()
    path = folder / 'mounted-time-v1.sqlite'
    if folder.is_relative_to(root) or path.is_symlink():
        raise ValueError('Unsafe cache path')
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=15)
    stack.callback(db.close)
    db.execute('CREATE TABLE IF NOT EXISTS times(path TEXT PRIMARY KEY, size INTEGER, ns INTEGER, utc TEXT, seconds REAL)')
    return db


def representative(candidates, db, reader):
    # Try a second detector only if the first cannot be used. Never cache failures.
    errors = []
    for path, size, ns in sorted(candidates):
        hit = db.execute('SELECT utc, seconds FROM times WHERE path=? AND size=? AND ns=?',
                         (str(path), size, ns)).fetchone()
        if hit:
            return (*hit, 'CACHE', str(path), errors)
        try:
            info = reader(path)
            after = path.lstat()
            if not stat.S_ISREG(after.st_mode) or (after.st_size, after.st_mtime_ns) != (size, ns):
                raise ValueError('Changed during read')
            utc = info['start_utc'] + 'Z'
            seconds = info['effective_s']
        except (ImportError, MemoryError):
            raise
        except Exception as exc:
            errors.append((str(path), type(exc).__name__))
            continue
        db.execute('INSERT OR REPLACE INTO times VALUES (?,?,?,?,?)', (str(path), size, ns, utc, seconds))
        db.commit()
        return utc, seconds, 'ASDF', str(path), errors
    return '', '', 'UNREADABLE', '', errors


def time_report(root, ids, args, report, stack):
    from roman_summary import NAME, inspect
    import roman_datamodels  # fail before scanning if Nexus dependencies are missing

    def read(path):
        match = NAME.fullmatch(path.name.lower())
        if not match:
            raise ValueError('Unsupported WFI image name')
        return inspect(path, match, None)

    db = timing_cache(stack, root)
    header = 'pid status visits exposures timed files filters first_obs_utc last_obs_utc last_modified_utc cache_hits errors'
    table = report('programs.csv', header)
    detail = report('exposures.csv', 'pid visit exposure filter files start_utc effective_s last_modified_utc source representative')
    issues = report('issues.csv', 'pid path reason')
    files = report('files.csv', 'pid exposure filter detector modified_utc path')
    print(header.replace(' ', ' | '), flush=True)
    latest = modified = ('', '', '')
    partial = False
    total = timed = 0
    for pid in ids:
        base = root / pid
        folder = base / 'L2'
        groups = defaultdict(list)
        faults = []
        last = ('', '', '')
        count = hits = 0
        status = 'OK'
        try:
            if not directory(base):
                status = 'MISSING_PID'
            elif not directory(folder):
                status = 'NO_L2'
            else:
                with os.scandir(folder) as entries:
                    for item in entries:
                        if not item.name.lower().endswith('_cal.asdf'):
                            continue
                        parsed = identify(item.name, pid)
                        if not parsed or not parsed[1]:
                            faults.append((item.path, 'UNRECOGNIZED'))
                            continue
                        visit, exposure, detector, band, _ = parsed
                        if any(w and v not in w for w, v in ((args.visit, visit), (args.filters, band),
                                                            (args.detector, detector))):
                            continue
                        try:
                            meta = item.stat(follow_symlinks=False)
                            if not stat.S_ISREG(meta.st_mode):
                                faults.append((item.path, 'NOT_REGULAR'))
                                continue
                            stamp = utc_mtime(meta.st_mtime_ns)
                        except (OSError, OverflowError, ValueError) as exc:
                            faults.append((item.path, type(exc).__name__))
                            continue
                        count += 1
                        last = max(last, (stamp, pid, item.name))
                        groups[exposure, band].append((Path(item.path), meta.st_size, meta.st_mtime_ns))
                        if files:
                            files.writerow([pid, exposure, band, detector, stamp, item.path])
        except OSError as exc:
            faults.append((str(folder), type(exc).__name__))
        starts = []
        rows = []
        for i, ((exp, band), options) in enumerate(sorted(groups.items()), 1):
            if i == 1 or i % 100 == 0:
                print(f'PID {pid}: exposure {i}/{len(groups)}', file=sys.stderr, flush=True)
            utc, sec, source, path, errors = representative(options, db, read)
            faults.extend(errors)
            hits += int(source == 'CACHE')
            if utc:
                starts.append(utc)
                latest = max(latest, (utc, pid, exp))
            visit = exp[1:20]
            rows.append((pid, visit, exp, band, len(options), utc, sec, utc_mtime(max(x[2] for x in options)), source, path))
        for row in sorted(rows, key=lambda x: (not x[5], x[5], x[2])):
            if detail:
                detail.writerow(row)
            if args.verbose:
                print('  ', row[2], row[3], row[5] or 'UNKNOWN', row[6], row[8], row[9])
        if faults:
            status = 'PARTIAL'
            for path, reason in faults:
                if issues:
                    issues.writerow([pid, path, reason])
            print(f'PID {pid}: first issue: {faults[0]}', file=sys.stderr)
        elif not groups and status == 'OK':
            status = 'NO_MATCH'
        partial |= status not in ('OK', 'NO_MATCH')
        total += len(groups)
        timed += len(starts)
        modified = max(modified, last)
        row = [pid, status, len({e[1:20] for e,b in groups}), len(groups), len(starts), count,
               ' '.join(sorted({b for e,b in groups})), min(starts, default=''), max(starts, default=''),
               last[0], hits, len(faults)]
        print(*row, sep=' | ', flush=True)
        if table:
            table.writerow(row)
    now = datetime.now(timezone.utc)
    age = ''
    if latest[0]:
        from astropy.time import Time
        age = round((Time(now) - Time(latest[0][:-1], format='isot', scale='utc')).to_value('day'), 3)
    print('Latest observation UTC:', ' | '.join(latest) if latest[0] else 'UNKNOWN')
    print('Latest L2 cal modification UTC:', ' | '.join(modified) if modified[0] else 'UNKNOWN')
    print(f'Timed {timed}/{total} | age (days): {age if age != "" else "unknown"} | not an archive completeness date')
    state = 'PARTIAL' if partial else 'OK' if timed else 'NO_DATA'
    print('Scan:', state)
    summary = report('summary.csv', 'status checked_utc pids exposures timed latest_obs_utc obs_pid exposure latest_modified_utc modified_pid filename age_days')
    if summary:
        summary.writerow([state, now.isoformat(), len(ids), total, timed, *latest, *modified, age])
    return int(partial or not timed)


def main(argv):
    p = argparse.ArgumentParser(prog='roman.py archive --mounted', description=__doc__, allow_abbrev=False)
    p.add_argument('--mounted', action='store_true', required=True, help=argparse.SUPPRESS)
    p.add_argument('--info', action='store_true', help='Read representative L2 cal times for selected or ALL visible PIDs (S3 I/O)')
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
    if a.info and (a.list_pids or a.level not in (None, ['2']) or a.kind not in (None, ['cal'])):
        p.error('--info is for L2 cal only; omit --list-pids, --level and --kind')
    if not a.pid and not a.info and any((a.level, a.kind, a.filters, a.detector, a.visit)):
        p.error('Select --pid before filtering files')
    a.level = a.level or list('1234')
    root = a.root.expanduser().resolve(strict=True)
    if not root.is_dir():
        p.error(f'Not a directory: {root}')
    mode = 'L2 cal timing; reads mounted metadata' if a.info else 'names only; no MAST or product validation'
    print(f'Mounted directory: {root} | {mode}')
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

        ids = list(dict.fromkeys(a.pid or []))
        if not ids:
            with os.scandir(root) as entries:
                ids = sorted((e.name for e in entries if re.fullmatch(r'[1-9][0-9]{0,4}', e.name)
                              and e.is_dir(follow_symlinks=False)), key=int)
            print(f'PID directories ({len(ids)}):', ' '.join(ids))
        if a.info:
            return time_report(root, ids, a, report, stack)
        if not a.pid:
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