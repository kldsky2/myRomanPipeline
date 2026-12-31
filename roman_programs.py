"""Coordinate-free Roman program metadata and optional public file inventories.

Contracts: https://mast.stsci.edu/search/roman/api/v0.1/openapi.json
https://mast.stsci.edu/api/v0/_services.html#MastCaomFiltered
https://mast.stsci.edu/api/v0/_c_a_o_mfields.html
"""
from collections import Counter
from datetime import datetime, timezone
import json
import re

if __package__:
    from . import roman_coord as coord
else:
    import roman_coord as coord

_PAGE = 1000
_CAOM = ('obs_collection obs_id obsid proposal_id proposal_pi obs_title target_name '
         'proposal_type instrument_name calib_level filters s_region dataURL dataRights '
         't_min t_max t_exptime s_ra s_dec dataproduct_type').split()
_WFI = ('fileSetName program program_title pi_name investigator_name program_category '
        'program_subcategory science_category observation observation_id visit visit_id '
        'target_ra target_dec ra dec exposure exposure_start_time exposure_end_time '
        'exposure_time exposure_type detector instrument_name s_region optical_element '
        'access ArchiveFileID dataset_category productLevel calibration_software_version').split()


def _pid(value):
    coord.check(isinstance(value, str) and re.fullmatch('[0-9]+', value),
                'Expected a decimal PID string')
    return value.lstrip('0') or '0'


def _caom(session, pid, page):
    filters = [dict(paramName='obs_collection', values=['ROMAN'])]
    if pid is not None:
        filters.append(dict(paramName='proposal_id', values=[pid]))
    query = dict(service='Mast.Caom.Filtered', format='json', page=page, pagesize=_PAGE,
                 params=dict(columns=','.join(_CAOM), filters=filters))
    body = coord.get(session, coord.CAOM, params={'request': json.dumps(query, separators=(',', ':'))})
    coord.check(body['status'] == 'COMPLETE' and not body.get('msg'), 'CAOM incomplete')
    p, rows = body['paging'], body['data']
    n, size = p['rowsFiltered'], p['pageSize']
    coord.check(n == p['rowsTotal'] and p['rows'] == len(rows) and
                type(size) is int and size >= 0, 'CAOM count mismatch')
    if n == 0:
        coord.check(page == 1 and p['page'] in (0, 1) and p['pagesFiltered'] in (0, 1),
                    'CAOM invalid empty page')
    else:
        coord.check(size > 0 and p['page'] == page and p['pagesFiltered'] == (n + size - 1) // size
                    and len(rows) == min(size, n - (page - 1) * size), 'CAOM pagination mismatch')
    return rows, n, size


def _wfi(session, pid, offset):
    query = dict(offset=offset, limit=_PAGE, skip_count=False, sort_by=['fileSetName'],
                 sort_desc=[False], select_cols=_WFI,
                 conditions=[] if pid is None else [{'program': pid}])
    body = coord.get(session, coord.SEARCH, json=query)
    # Name only known fields: server messages and echoed values are untrusted.
    coord.check(isinstance(body, dict), 'WFI invalid response object')
    p, rows = body.get('search_params'), body.get('results')
    coord.check(isinstance(p, dict), 'WFI missing/invalid search_params')
    issues = []
    if body.get('messages'):
        issues.append('messages present')
    if p.get('target'):
        issues.append('unexpected search_params.target')
    if type(p.get('offset')) is not int or p['offset'] != offset:
        issues.append(f'search_params.offset expected {offset}')
    if p.get('sort_by') != ['fileSetName']:
        issues.append('search_params.sort_by expected fileSetName')
    if not isinstance(rows, list) or len(rows) > _PAGE:
        issues.append(f'results expected list of at most {_PAGE} rows')
    n = body.get('totalResults')
    if type(n) is not int or n < 0:
        issues.append('invalid totalResults')
    coord.check(not issues, 'WFI mismatch: ' + '; '.join(issues))
    return rows, n, None


def _pages(session, src, pid, stats, runner=None):
    page, count, total, last, size = 1, 0, None, None, None
    overlap = 0
    while True:
        if src == 'CAOM':
            rows, n, current = _caom(session, pid, page)
            coord.check(size in (None, current), 'CAOM page size changed')
            size = current
        else:
            # Repeat the boundary row to catch shifts in a changing index.
            rows, n, _ = _wfi(session, pid, count - overlap)
            width = len(rows)
            if overlap:
                coord.check(rows and rows[0] == last, 'WFI page boundary shifted')
                rows = rows[1:]
            overlap = int(width > 1)
        coord.check(isinstance(rows, list) and type(n) is int and n >= 0 and total in (None, n),
                    'Invalid or changed result count')
        total = n
        count += len(rows)
        coord.check(count <= n and (rows or not n), 'Truncated or excessive page')
        stats.update(pages=page, rows=count, expected=n)
        if runner:
            runner.index(f'{src} {pid}', stats)
        yield from rows
        if count == n:
            return
        last = rows[-1]
        page += 1


def _record(src, row, requested):
    ca = src == 'CAOM'
    if ca:
        coord.check(row.get('obs_collection', 'ROMAN') == 'ROMAN', 'Wrong collection')
    key = row['obs_id' if ca else 'fileSetName']
    coord.check(isinstance(key, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', key),
                'Invalid dataset')
    pid = _pid(str(row['proposal_id' if ca else 'program']))
    coord.check(requested is None or requested == pid, 'Unexpected PID ' + pid)
    encoded = re.match(r'^[rR]([0-9]{5})(?:[0-9]{14}(?:_|$)|_)', key)
    coord.check(not encoded or _pid(encoded[1]) == pid, 'Dataset PID mismatch')
    band = row.get('filters' if ca else 'optical_element') or 'UNKNOWN'
    coord.check(isinstance(band, str), 'Invalid band')
    return key, dict(row, pid=pid, band=band.upper(), region=row.get('s_region'),
                     access=row.get('dataRights' if ca else 'access'),
                     instrument=row.get('instrument_name') or 'WFI', mode=row.get('exposure_type'),
                     levels=row.get('calib_level' if ca else 'productLevel'))


def _parent(key, indices, gaps):
    ca, wf = indices.get('CAOM', {}), indices.get('WFI', {})
    bands = {r['band'] for r in indices.values()} - {'UNKNOWN'}
    band = next(iter(bands)) if len(bands) == 1 else 'UNKNOWN'
    if len(bands) > 1 or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_+\-]{0,99}', band):
        gaps.append(key + ' conflicting or unsafe band')
        band = 'UNKNOWN'
    pi = wf.get('pi_name') or ca.get('proposal_pi')
    # CAOM obs_title is an observation description, not a verified program title.
    return dict(pid=(wf or ca)['pid'], band=band, indices=indices,
                title=wf.get('program_title') or ca.get('obs_title'), pi=pi, PI=pi,
                target=ca.get('target_name'), visit_id=wf.get('visit_id'),
                visit=wf.get('visit') if wf.get('visit') is not None else wf.get('visit_id'),
                detector=wf.get('detector'), region=wf.get('region') or ca.get('region'),
                exposure_start_time=wf.get('exposure_start_time'), t_min=ca.get('t_min'))


def search(pids, *, inventory=True, runner=None, source='both'):
    """Return a schema-1 manifest. None always means an all-program metadata census.

    Pass a nonempty list of ASCII decimal strings for targeted queries. PID keys
    are unpadded. Metadata-only results retain access flags; inventory mode
    requires PUBLIC observations and uses roman_coord.products. Inspect gaps
    before interpreting counts; successful pages survive a later failure.
    """
    coord.check(type(inventory) is bool, 'Expected boolean inventory')
    if pids is None:
        inventory = False
    else:
        coord.check(isinstance(pids, list) and pids, 'Expected a nonempty PID list or None')
        pids = list(dict.fromkeys(_pid(p) for p in pids))
    coord.check(source == 'both' or (inventory and source in ('caom', 'wfi')),
                'Single source requires a live PID inventory')
    indices = {name: url for name, url in [('CAOM', coord.CAOM), ('WFI', coord.SEARCH)]
               if source in ('both', name.lower())}
    m = dict(schema=1, utc=datetime.now(timezone.utc).isoformat(), position=None, mode='live',
             pids=pids, inventory=inventory, sources={}, parents={}, gaps=[], files=[], requests=[],
             endpoints=list(indices.values()) + ([coord.LIST_API] if inventory else []))
    if inventory:
        m.update(source=source, scope='combined' if source == 'both' else 'single-index')
    gaps, groups, blocked = m['gaps'], {}, set()
    with coord.public_session() as session:
        session.audit = m['requests']
        for src in indices:
            stats = m['sources'][src] = dict(ok=True, queries={}, rows=0, pages=0)
            for pid in pids or [None]:
                label = src + ' ' + (pid or 'all')
                q = stats['queries'][pid or 'all'] = dict(rows=0, pages=0, ok=True)
                bad = Counter()
                try:
                    if runner:
                        runner.index(label, q)
                    for row in _pages(session, src, pid, q, runner):
                        try:
                            key, rec = _record(src, row, pid)
                        except (ValueError, KeyError, TypeError, AttributeError) as exc:
                            bad[coord.reason(exc)] += 1
                            continue
                        if inventory and rec['access'] != 'PUBLIC':
                            bad['not public or access unknown'] += 1
                            blocked.add(key)
                            continue
                        group = groups.setdefault(key, {})
                        if src in group or any(r['pid'] != rec['pid'] for r in group.values()):
                            if group.get(src) == rec:
                                bad['duplicate result'] += 1
                            else:
                                blocked.add(key)
                                bad['conflicting dataset or PID'] += 1
                            continue
                        group[src] = rec
                except Exception as exc:
                    q.update(ok=False, error=coord.reason(exc))
                    gaps.append(label + ' failed ' + q['error'])
                if bad:
                    q.update(ok=False, excluded=dict(bad))
                    gaps.append(f'{label} excluded {dict(bad)}')
                stats['ok'] &= q['ok']
                stats['rows'] += q['rows']
                stats['pages'] += q['pages']
        for key, indices in groups.items():
            if key not in blocked:
                m['parents'][key] = _parent(key, indices, gaps)
        parents = m['parents'].values()
        m['overlap'] = dict(Counter('+'.join(p['indices']) for p in parents))
        for src, stats in m['sources'].items():
            stats['hits'] = sum(src in p['indices'] for p in parents)
        if inventory:
            coord.products(session, m, runner=runner)
    return m
