"""Immutable Gaia cone snapshots. No network unless online=True.

Angles are ICRS degrees. A cache hit returns the entire original cone, NOT
rows clipped to the requested cone. Keep a trusted external pin for replay:
a filename digest alone cannot authenticate a replaced cache directory.
"""
import hashlib
import copy
import io
import math
import os
import re
import tempfile
import time
import random
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from pathlib import Path

import requests
from astropy.coordinates import angular_separation
from astropy.io.votable import parse
from astropy.table import Table
from xml.etree import ElementTree

TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
TABLES = {'dr4': 'gaiadr4.gaia_source', 'dr3': 'gaiadr3.gaia_source'}
REQUIRED = 'source_id ra dec ref_epoch pmra pmdec'.split()
OPTIONAL = ('parallax radial_velocity ruwe duplicated_source non_single_star '
            'astrometry_origin blended unreliable_astrometry phot_g_mean_mag phot_bp_mean_mag phot_rp_mean_mag '
            'bp_rp ra_error dec_error parallax_error pmra_error pmdec_error '
            'radial_velocity_error astrometric_params_solved visibility_periods_used '
            'astrometric_excess_noise ipd_frac_multi_peak phot_bp_rp_excess_factor').split()
MAX_BYTES = 256 * 1024**2


class Unreachable(ConnectionError):
    """The endpoint did not return a usable HTTP response."""


class ServiceBusy(Unreachable):
    """Stop probes of the same endpoint during this command."""


class TapError(RuntimeError):
    """Invalid, incomplete or rejected TAP result."""


class MissingTable(LookupError):
    """A successful metadata query did not list this table."""


def _decode(data, limit):
    # Check trailing QUERY_STATUS as well as the initial OK. Reject external
    # streams before handing any untrusted document to the VOTable reader.
    statuses = []
    if b'<!DOCTYPE' in data or b'<!ENTITY' in data or b'\x00' in data:
        raise TapError('Unsupported XML encoding or DTD')
    for _, node in ElementTree.iterparse(io.BytesIO(data)):
        tag = node.tag.split('}')[-1]
        if tag == 'INFO' and node.get('name') == 'QUERY_STATUS':
            statuses.append(node.get('value'))
        if tag == 'STREAM' and any(k.endswith('href') for k in node.attrib):
            raise TapError('External VOTable stream')
        node.clear()
    if not statuses or any(s != 'OK' for s in statuses):
        raise TapError(f'Unsafe TAP QUERY_STATUS: {statuses}')
    vot = parse(io.BytesIO(data), verify='warn', invalid='exception')
    result, = list(vot.iter_tables())
    table = result.to_table(use_names_over_ids=True)
    if len(table) > limit:
        raise TapError(f'Row limit exceeded: {limit}')
    for name in table.colnames:
        if name != name.lower():
            table.rename_column(name, name.lower())
    return table


def _tap(query, limit):
    params = dict(REQUEST='doQuery', LANG='ADQL', FORMAT='votable',
                  MAXREC=str(limit + 1), QUERY=query)
    # Synchronous metadata SELECTs only: do not repeat a cone transfer.
    metadata = ' FROM TAP_SCHEMA.' in query
    attempts = 3 if metadata else 1
    start = time.monotonic()
    for attempt in range(1, attempts+1):
        data = bytearray()
        try:
            with requests.Session() as session:
                session.trust_env = False
                with session.post(TAP, data=params, timeout=(10,60), stream=True,
                                  allow_redirects=False) as response:
                    code = response.status_code
                    if code == 200:
                        for chunk in response.iter_content(65536):
                            if time.monotonic()-start > 180:
                                raise Unreachable('ESA TAP response timeout')
                            data.extend(chunk)
                            if len(data)>MAX_BYTES:
                                raise TapError('Response too large')
                        break
                    if code not in (429,502,503,504):
                        raise TapError(f'ESA TAP HTTP {code}; not retried')
                    delay = 2**attempt + random.uniform(0,1)
                    retry = response.headers.get('Retry-After')
                    if retry:
                        try:
                            seconds = int(retry) if retry.isdigit() else (
                                parsedate_to_datetime(retry)-datetime.now(timezone.utc)).total_seconds()
                            delay = max(delay,seconds)
                        except (ValueError,TypeError,OverflowError):
                            pass
                    if attempt==attempts or delay>30 or time.monotonic()-start+delay>180:
                        raise ServiceBusy(f'ESA TAP HTTP {code} after {attempt} attempt(s); retry later')
        except requests.RequestException as exc:
            raise Unreachable('ESA TAP request failed') from exc
        time.sleep(delay)
    try:
        return _decode(data, limit)
    except TapError:
        raise
    except Exception as exc:
        raise TapError('Malformed TAP response') from exc


def _names(kind, key, name):
    query = f"SELECT {key} FROM TAP_SCHEMA.{kind} WHERE table_name = '{name}'"
    result = _tap(query, 4096)
    if key not in result.colnames:
        raise TapError(f'Missing metadata field: {key}')
    return {str(value).strip().lower() for value in result[key]}


def _probe(release):
    name = TABLES[release]
    tables = _names('tables', 'table_name', name)
    if not tables:
        return {'status': 'missing_table'}
    if tables != {name}:
        raise TapError('Unexpected TAP table metadata')
    available = _names('columns', 'column_name', name)
    missing = sorted(set(REQUIRED) - available)
    if missing:
        return {'status': 'incompatible', 'missing': missing}
    fields = REQUIRED + [c for c in OPTIONAL if c in available]
    return {'status': 'available', 'fields': fields}


def _cone(ra, dec, radius):
    ra, dec, radius = map(float, (ra, dec, radius))
    if not (0 <= ra < 360 and -90 <= dec <= 90 and 0 < radius <= 180):
        raise ValueError('Invalid ICRS cone in degrees')
    return dict(ra=ra, dec=dec, radius=radius, unit='deg', frame='ICRS')


def _covers(outer, inner):
    if outer['radius'] == 180:
        return True
    angles = [math.radians(c[k]) for c in (outer, inner) for k in ('ra', 'dec')]
    distance = math.degrees(angular_separation(*angles))
    return distance + inner['radius'] <= outer['radius'] + 1e-12


def _query(release, fields, cone, limit):
    circle = f"CIRCLE('ICRS', {cone['ra']}, {cone['dec']}, {cone['radius']})"
    return (f"SELECT TOP {limit + 1} {', '.join(fields)} FROM {TABLES[release]} "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), {circle})")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _load(path, release, destination=None):
    destination = destination or path
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError('Invalid cache entry')
    data = path.read_bytes()
    if _digest(data) != destination.stem:
        raise ValueError('ECSV checksum mismatch')
    table = Table.read(io.BytesIO(data), format='ascii.ecsv')
    m = table.meta['gaia_store']
    c = m['coverage']
    fields = m['fields']
    if release == 'GAIADR3_S3':
        from gaia_s3 import validate
        validate(table)
        if not (m['release']=='dr3' and m['source']==release and m['epoch_applied'] is False
                and m['rows']==len(table)<=m['limit'] and fields==table.colnames
                and c==_cone(c['ra'],c['dec'],c['radius']) and c['radius']<=1
                and datetime.fromisoformat(m['queried_at']).tzinfo is not None):
            raise ValueError('Invalid S3 snapshot metadata')
    elif not (m['release'] == release and m['source'] == TAP and
            m['table'] == TABLES[release] and m['rows'] == len(table) <= m['limit'] and
            fields == table.colnames == REQUIRED + [k for k in OPTIONAL if k in fields] and
            c == _cone(c['ra'], c['dec'], c['radius']) and
            m['query'] == _query(release, fields, c, m['limit']) and
            datetime.fromisoformat(m['queried_at']).tzinfo is not None):
        raise ValueError('Invalid snapshot metadata')
    return table, dict(copy.deepcopy(m), sha256=destination.stem, path=str(destination.absolute()))


def _entries(cache, release, pin, invalid):
    folder = Path(cache) / 'gaia_store' / release
    for path in sorted(folder.glob(f'{pin or "*"}.ecsv')):
        try:
            yield _load(path, release)
        except Exception as exc:
            invalid.append(f'{path.name}: {type(exc).__name__}')


def versions(cache, online=False):
    """Inventory verified snapshots; online latest is unknown on probe failure."""
    result = {'source': TAP, 'online': online, 'latest': None, 'releases': {}}
    paused = False
    result['latest_cached'] = None
    uncertain = False
    for release, name in TABLES.items():
        invalid = []
        cached = [m for _, m in _entries(cache, release, None, invalid)]
        info = dict(table=name, cached=cached, invalid=invalid,
                    status='cached' if cached else 'not_cached')
        if cached and not result['latest_cached']:
            result['latest_cached'] = release
        if online is True and paused:
            info.update(status='not_probed', error='Shared TAP endpoint busy; retry later')
        elif online is True:
            try:
                info.update(_probe(release))
            except (Unreachable, TapError) as exc:
                info.update(status='unreachable' if isinstance(exc, Unreachable) else 'error',
                            error=str(exc))
                uncertain = True
                paused = isinstance(exc, ServiceBusy)
        result['releases'][release] = info
        if not uncertain and not result['latest'] and info['status'] in ('available', 'cached'):
            result['latest'] = release
    return result


def _store(cache, release, table, metadata):
    table.meta['gaia_store'] = metadata
    stream = io.StringIO()
    table.write(stream, format='ascii.ecsv')
    data = stream.getvalue().encode('utf-8')
    if len(data) > MAX_BYTES:
        raise TapError('ECSV too large')
    folder = Path(cache) / 'gaia_store' / release
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (_digest(data) + '.ecsv')
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        stage = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            verified = _load(stage, release, path)
            try:
                os.link(stage, path)  # Publish only a complete, verified snapshot.
            except FileExistsError:
                return _load(path, release)
        finally:
            stage.unlink(missing_ok=True)
    return verified


def fetch(cache, release, ra, dec, radius, *, online=False, refresh=False,
          limit=100000, pin=None):
    """Return (raw Table, manifest). Pin is replay-only; refresh creates a new snapshot."""
    cone = _cone(ra, dec, radius)
    if release not in (*TABLES, 'latest'):
        raise ValueError('Expected dr3, dr4 or latest')
    if type(limit) is not int or not 1 <= limit < 2**31 - 1:
        raise ValueError('Invalid row limit')
    if pin is not None and not re.fullmatch('[0-9a-f]{64}', pin):
        raise ValueError('Expected lowercase SHA-256')
    if refresh and (online is not True or pin is not None):
        raise ValueError('Refresh requires online=True and no pin')
    invalid = []
    for candidate in TABLES if release == 'latest' else (release,):
        info = None
        if online is True and release == 'latest' and pin is None:
            info = _probe(candidate)
            if info['status'] != 'available':
                continue
        if not refresh:
            best = None
            for table, m in _entries(cache, candidate, pin, invalid):
                if info and not pin and not set(info['fields']).issubset(m['fields']):
                    continue
                if m['rows'] <= limit and _covers(m['coverage'], cone):
                    if best is None or m['queried_at'] > best[1]['queried_at']:
                        best = table, m
            if best is not None:
                return best
        if online is not True or pin is not None:
            continue
        info = info or _probe(candidate)
        if info['status'] == 'missing_table':
            raise MissingTable(TABLES[candidate])
        if info['status'] != 'available':
            raise TapError(f'Incompatible {candidate}: {info}')
        fields = info['fields']
        query = _query(candidate, fields, cone, limit)
        table = _tap(query, limit)
        if table.colnames != fields or len(table) > limit:
            raise TapError('Unexpected Gaia fields or row count')
        metadata = dict(release=candidate, source=TAP, table=TABLES[candidate],
                        fields=fields, query=query, coverage=cone, rows=len(table),
                        limit=limit, queried_at=datetime.now(timezone.utc).isoformat())
        return _store(cache, candidate, table, metadata)
    if online is True and pin is None:
        raise LookupError('No compatible supported ESA Gaia release')
    raise FileNotFoundError(f'No verified covering {release} snapshot; pin={pin}; invalid={invalid}')