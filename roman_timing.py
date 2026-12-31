"""Offline same-exposure Roman photometry and exploratory period searches."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time
from astropy.timeseries import LombScargle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from scipy.stats import chi2

from phot_named import choose, selection
from phot_rank import ranked, attach

LABEL = {'official': 'RomanCal', 'l4': 'Archive L4', 'crowdscope': 'CrowdScope',
         'dual': 'CrowdScope', 'all': 'CrowdScope'}
FLAGS = ['psf_flags', 'warning_flags', 'image_flags', 'image_flags2']


def common(p):
    p.add_argument('--run', type=Path, required=True, help='Photometry cache directory')
    pick = p.add_mutually_exclusive_group(required=True)
    pick.add_argument('--sources', nargs='+', help='Full S/R/O ranks or CrowdScope C IDs')
    pick.add_argument('--top', type=int, metavar='N', help='First N full-field ranks, including flagged sources')
    p.add_argument('--out', type=Path, required=True, help='New directory outside the cache')
    p.add_argument('--reference', help='Select one reference branch (required for multi-branch runs)')


def _read(path):
    return pd.read_csv(path, low_memory=False, float_precision='round_trip')


def _select(cat, ids):
    if cat.rank_id.str.startswith('S').all():
        return choose(cat, selection(ids, None))
    requested = dict.fromkeys((key.upper() for key in ids), '')
    if not requested or len(requested) != len(ids):
        raise ValueError('Empty or duplicate rank selection')
    return choose(cat, requested)


def _clean(t):
    if not set(FLAGS) <= set(t):
        return pd.Series(False, index=t.index)
    return t[FLAGS].eq(0).fillna(False).all(axis=1)


def _rank_tables(cat, t, method):
    prefix = {'official':'R', 'l4':'O'}.get(method, 'S')
    if (cat.empty or not {'rank','distance_arcsec'} <= set(cat) or 'rank' not in t or
            not cat['rank'].astype(str).str.fullmatch(prefix + r'[0-9]{4,}', na=False).all()):
        raise ValueError('Missing or incompatible unified ranks')
    cat = cat.sort_values('rank', key=lambda s: s.str[1:].astype(int)).reset_index(drop=True)
    counts = t['rank'].value_counts()
    if (not cat['rank'].is_unique or (cat['rank'].str[1:].astype(int) < 1).any() or
            t['rank'].isna().any() or set(counts.index) != set(cat['rank']) or
            not np.isfinite(cat.distance_arcsec).all() or (cat.distance_arcsec < 0).any() or
            not cat.distance_arcsec.is_monotonic_increasing or
            ('rows' in cat and not cat['rank'].map(counts).eq(cat.rows).all())):
        raise ValueError('Inconsistent unified ranks or membership counts')
    for df in (cat, t):
        if 'rank_id' in df and not df.rank_id.eq(df['rank']).all():
            raise ValueError('Conflicting stored rank IDs')
        df['rank_id'] = df['rank']
    if prefix == 'S':
        if ('source_id' not in cat or 'source_id' not in t or not cat.source_id.is_unique or
                not cat.source_id.astype(str).str.fullmatch(r'C[0-9]{6,}', na=False).all() or
                not t.source_id.eq(t['rank'].map(cat.set_index('rank').source_id)).all()):
            raise ValueError('Inconsistent CrowdScope rank mapping')
        cat['display'] = cat.rank_id + ' / ' + cat.source_id
    else:
        cat['source_id'] = cat['display'] = cat.rank_id
        t['source_id'] = t.rank_id
        uncertain = cat.get('ambiguous', pd.Series(True, index=cat.index)).ne(False).fillna(True)
        if 'ambiguous' in t:
            uncertain |= cat.rank_id.isin(t.loc[t.ambiguous.ne(False).fillna(True), 'rank_id'])
        cat['ambiguous'] = uncertain
        t['ambiguous'] = t.rank_id.map(cat.set_index('rank_id').ambiguous)
    return cat, t


def _check_entries(raw, t, official):
    # The run fingerprint covers the source tables, not the unified export.
    if official:
        raw = raw.rename(columns={'official_ra':'ra', 'official_dec':'dec'})
    keys = ['file', 'label' if official else 'source_id']
    if not set(keys) <= set(raw):
        keys = ['file','ra','dec']
    cols = ['band','ra','dec','start_time','flux_njy','err_njy','flag','psf_flux','psf_flux_err',*FLAGS]
    if not official and 'rank_id' in raw and 'rank' in t:
        raw = raw.assign(rank=raw.rank_id)
        cols.append('rank')
    cols = [c for c in cols if c in raw and c not in keys]
    if not set(keys + cols) <= set(t) or not set(keys) <= set(raw):
        raise ValueError('Unified entries missing source columns')
    left, right = [df.set_index(keys)[cols].sort_index() for df in (raw, t)]
    if not left.index.is_unique or not left.equals(right):
        raise ValueError('Unified entries disagree with photometry')


def _official_flux(t, summary, coadd):
    # Single-exposure phot_official checks both PSF units at ingestion.
    unit = summary.get('flux_unit')
    if unit not in (None, 'nJy'):
        raise ValueError('Unverified flux units; require nJy')
    for col in ('flux_unit','psf_flux_unit','psf_flux_err_unit'):
        if col in t and not t[col].eq('nJy').all():
            raise ValueError('Unverified PSF flux units; require nJy')
    if {'flux_njy','err_njy'} <= set(t):
        return
    if not {'psf_flux','psf_flux_err'} <= set(t):
        raise ValueError('No measured flux and error in verified nJy; position-only coadd catalogs cannot supply an SED')
    if coadd and unit is None and 'flux_unit' not in t and not {'psf_flux_unit','psf_flux_err_unit'} <= set(t):
        raise ValueError('Unverified PSF flux units; require nJy')
    t['flux_njy'], t['err_njy'] = t.psf_flux, t.psf_flux_err


def cache(o):
    meta = o.run/'summary.json'
    summary = json.loads(meta.read_text()) if meta.exists() else {}
    if meta.exists() and summary.get('status') not in ('COMPLETE','PARTIAL'):
        raise ValueError('Incomplete phot run')
    o.input_status = summary.get('status', 'unknown')
    folder = o.run/'figures'/'unified'
    ranks, entries = folder/'Rank.csv', folder/'entries.csv'
    info = summary.get('unified') or {}
    o.method = summary.get('method', info.get('primary','crowdscope'))
    if o.method not in LABEL or info.get('primary', o.method) != o.method:
        raise ValueError('Inconsistent photometry method')
    official = o.method in ('official','l4')
    replay = summary.get('replayed')
    o.time_root = o.run
    o.fingerprint_verified = False
    if replay and Path(replay).is_absolute() and (Path(replay)/'photometry.csv').is_file() and summary.get('science_hash'):
        o.time_root = Path(replay)
    if summary.get('science_hash') and (not replay or o.time_root != o.run):
        from phot_report import fingerprint
        if fingerprint(o.time_root) != summary['science_hash']:
            raise ValueError('Changed photometry cache')
        o.fingerprint_verified = True
    unified = ranks.exists() or entries.exists()
    if unified and (not ranks.is_file() or not entries.is_file() or info.get('status') == 'FAILED'):
        raise ValueError('Incomplete unified rank/entries pair')
    path = o.time_root/'photometry.csv'
    if not path.exists() and official and not replay:
        path = o.run/'catalog.csv'
    if replay and not unified:
        raise ValueError('Missing unified replay tables')
    t = _read(entries if unified else path)
    if t.empty or not {'file','band'} <= set(t) or t[['file','band']].isna().any().any():
        raise ValueError('Empty photometry or missing file/band')
    o.coadd = (str(summary.get('level')).upper() in ('3','L3') or
               t.file.astype(str).str.endswith('_coadd.asdf').any() or
               str(info.get('background','')).startswith('L3 '))
    if o.coadd and getattr(o, 'timing', False):
        raise ValueError('Timing requires individual exposures, not coadds')
    if o.coadd and o.method != 'l4':
        raise ValueError('Expected L4 catalog for coadd SED')
    if getattr(o, 'l4', None) is not None:
        if not o.coadd:
            raise ValueError('--l4 is only for a coadd SED')
        from phot_series import coadd_flux
        t = coadd_flux(t, o.l4)
    if official:
        _official_flux(t, summary, o.coadd)
        if 'label' in t and (t.label.isna().any() or t.duplicated(['file','label']).any()):
            raise ValueError('Duplicate or missing catalog detection')
    if unified:
        cat = _read(ranks)
        if info.get('groups', len(cat)) != len(cat) or info.get('rows', len(t)) != len(t):
            raise ValueError('Unified summary counts disagree')
        if path.is_file():
            _check_entries(_read(path), t, official)
        cat, t = _rank_tables(cat, t, o.method)
    elif official:
        from astropy.coordinates import SkyCoord
        from phot_unified import group
        match = summary.get('match_arcsec', summary.get('match'))
        if (not {'ra','dec'} <= set(summary) or match is None or
                not np.isfinite([summary['ra'],summary['dec'],match]).all() or match <= 0):
            raise ValueError('Need original ra, dec and match_arcsec to recover ranks')
        center = SkyCoord(summary['ra'], summary['dec'], unit='deg')
        cat, t = _rank_tables(*group(t, center, match, o.method), o.method)
    else:
        cat = ranked(_read(o.run/'catalog.csv'))
        t = t.dropna(subset=['source_id'])
    top = getattr(o, 'top', None)
    if top is not None and (top <= 0 or getattr(o, 'sources', None)):
        raise ValueError('Use positive --top N or --sources, not both')
    targets = _select(cat, cat.rank_id.head(top).tolist() if top else o.sources)
    if 'reference' not in t:
        t['reference'] = 'none'
    branches = t.reference.dropna().unique()
    if getattr(o, 'reference', None) is None and len(branches) == 1:
        o.reference = branches[0]
    if getattr(o, 'reference', None) not in branches:
        raise ValueError('Select --reference from ' + str(list(branches)))
    if 'rank_id' in t and not t.rank_id.eq(t.source_id.map(cat.set_index('source_id').rank_id)).all():
        raise ValueError('Stored exposure ranks disagree with catalog')
    t = attach(t[t.reference == o.reference], cat).reset_index(drop=True)
    if t.duplicated(['source_id','file']).any():
        raise ValueError('Duplicate exposure for a source')
    if t.groupby('file').band.nunique().max() > 1:
        raise ValueError('Inconsistent band for exposure')
    if not set(targets.source_id) <= set(t.source_id):
        raise ValueError('Selected source missing from photometry')
    for col in ('flux_njy','err_njy'):
        t[col] = pd.to_numeric(t[col], errors='coerce').astype(float)
    if o.coadd and not valid(t).any():
        raise ValueError('Coadd has no measured nJy flux with positive error')
    if o.coadd:
        o.method = 'l4_coadd'
    if official:
        t['usable'] = valid(t) & _clean(t) & t.ambiguous.eq(False)
        t['flag'] = np.select([t.ambiguous, ~_clean(t), ~valid(t)], ['AMBIGUOUS','FLAGS','INVALID'], default='OK')
    else:
        t['usable'] = valid(t) & t.flag.eq('OK')
    return t, targets, cat


def valid(t):
    return np.isfinite(t.flux_njy) & np.isfinite(t.err_njy) & (t.err_njy > 0)


def output(o):
    dest = o.out.resolve()
    if dest.is_relative_to(o.run.resolve()) or dest.is_relative_to(getattr(o, 'time_root', o.run).resolve()):
        raise ValueError('Keep output outside the read-only cache')
    dest.mkdir(parents=True, exist_ok=False)
    args = {**vars(o), 'run': o.run.resolve(), 'cwd': Path.cwd()}
    (dest / 'options.json').write_text(json.dumps(args, default=str, indent=2) + '\n')
    return dest


def constant(f, e):
    w = np.asarray(e, float) ** -2
    mean = np.average(f, weights=w)
    return mean, 1 / np.sqrt(w.sum()), np.sum(((np.asarray(f)-mean)/e)**2)


def timestamps(t, root, method='crowdscope'):
    times = {}
    availability = root/method/'availability.csv'
    if method in ('official','l4') and availability.is_file():
        log = _read(availability)
        if {'file','start_time'} <= set(log):
            t = pd.concat([t, log.loc[log.file.isin(t.file), ['file','start_time']]], ignore_index=True)
    for name, g in t.groupby('file'):
        zfile = root / 'crowdscope' / (Path(name).stem + '.npz')
        raw, origin = '', 'missing'
        if method not in ('official','l4') and zfile.is_file():
            with np.load(zfile, allow_pickle=False) as z:
                if 'start_time' in z:
                    raw = z['start_time'].item()
                    if isinstance(raw, bytes):
                        raw = raw.decode()
                    origin = 'npz'
        if not raw and 'start_time' in g:
            vals = g.start_time.dropna().astype(str).str.strip().str.strip('"').unique()
            if len(vals) > 1:
                raise ValueError('Conflicting timestamps: ' + name)
            if len(vals):
                raw, origin = vals[0], 'photometry'
        try:
            mjd = Time(str(raw), scale='utc').mjd if raw else np.nan
        except ValueError:
            mjd = np.nan
            if raw:
                origin = 'invalid'
        times[name] = (raw, mjd, origin)
    return pd.DataFrame.from_dict(times, orient='index', columns=['start_time','mjd','time_origin'])


def differential(field, target):
    """Fixed ensemble per band; no variable membership as coverage changes."""
    rows = []
    for band, g in target.groupby('band'):
        r = field[(field.band == band) & field.file.isin(g.file) & field.usable &
                  (field.source_id != g.source_id.iloc[0]) & (field.flux_njy >= 5*field.err_njy)]
        flux = r.pivot(index='source_id', columns='file', values='flux_njy').reindex(columns=g.file).dropna()
        if len(flux) < 2 or len(g) < 2:
            continue
        err = r.pivot(index='source_id', columns='file', values='err_njy').loc[flux.index, g.file]
        norm = flux.median(axis=1)
        factor = flux.div(norm, axis=0).mean()
        sigma = np.sqrt((err.div(norm, axis=0)**2).sum()) / len(norm)
        v = g.copy()
        v['ensemble'] = ','.join(flux.index)
        v['factor'] = v.file.map(factor)
        v['factor_err'] = v.file.map(sigma)
        v['err_njy'] = np.hypot(v.err_njy/v.factor, v.flux_njy*v.factor_err/v.factor**2)
        v['flux_njy'] = v.flux_njy / v.factor
        v['usable'] &= valid(v)
        v['series'] = 'relative'
        rows.append(v)
    return rows


def curves(t, targets, cat, o):
    if o.coadd:
        raise ValueError('Timing requires individual exposures, not coadds')
    times = timestamps(t, o.time_root, o.method)
    t = t.drop(columns=times.columns, errors='ignore').join(times, on='file')
    data = t[t.source_id.isin(targets.source_id)].copy()
    data['series'] = LABEL[o.method]
    parts = [data]
    from phot_series import paired_l4
    ref = paired_l4(t, o)
    if ref is not None and len(ref):
        parts.append(ref.loc[ref.source_id.isin(targets.source_id)].merge(
            times.reset_index(names='file'), on='file', how='left', validate='m:1'))
    if o.method not in ('official','l4') and {'psf_flux','psf_flux_err','status','ambiguous'} <= set(data):
        r = data[data.status.eq('mutual')].copy()
        r['flux_njy'] = pd.to_numeric(r.psf_flux, errors='coerce')
        r['err_njy'] = pd.to_numeric(r.psf_flux_err, errors='coerce')
        # Atlas excludes this auxiliary series; reference/origin retain the branch.
        r['series'] = 'reference'
        r['usable'] = valid(r) & r.ambiguous.eq(False) & _clean(r)
        if len(r):
            parts.append(r)
    if o.comparisons:
        ids = _select(cat, o.comparisons).source_id
        t = t[t.source_id.isin(ids)]
    if o.csv:
        extra = pd.read_csv(o.csv)
        extra = extra[extra.source_id.isin(targets.source_id)].copy()
        if extra.empty or extra[['band','mjd','file']].isna().any().any() or extra.duplicated(['source_id','file']).any():
            raise ValueError('Empty selection, incomplete or duplicate external exposure')
        extra['series'], extra['time_origin'] = 'external', 'csv'
        extra['usable'] = valid(extra) & np.isfinite(extra.mjd)
        parts.append(attach(extra, cat))
    for _, g in data.groupby('source_id'):
        parts.extend(differential(t, g))
    a = pd.concat(parts, ignore_index=True).sort_values(['rank_id','band','series','mjd'])
    a['snr'] = a.flux_njy / a.err_njy.where(a.err_njy > 0)
    return a.reset_index(drop=True)


def search(g, low=None, high=None):
    """Frequency in cycles/day. The window is independent of the flux values."""
    h = g[np.isfinite(g.mjd)].sort_values('mjd')
    x = np.unique(h.mjd)
    s = dict(n_timed=len(h), n_unique=len(x), span_d=np.ptp(x) if len(x) else 0,
             min_gap_d=np.min(np.diff(x)) if len(x)>1 else np.nan,
             max_gap_d=np.max(np.diff(x)) if len(x)>1 else np.nan,
             median_gap_d=np.median(np.diff(x)) if len(x)>1 else np.nan,
             search='insufficient sampling')
    if len(x) < 3:
        return s, None
    lo = 1 / (high or s['span_d']/2)
    hi = 1 / (low or 2*s['median_gap_d'])
    if len(x) < 8 and low is None:
        # Sparse window preview only; no inference over unresolved aliases.
        hi = min(hi, 32/s['span_d'])
    if hi <= lo:
        s['search'] = 'empty frequency range'
        return s, None
    n = int(np.ceil((hi-lo)*s['span_d']*8))+1
    if n > 50000:
        s['search'] = 'grid too large; narrow period bounds'
        return s, None
    freq = np.linspace(lo, hi, max(n, 32))
    s.update(f_min_per_day=lo, f_max_per_day=hi, n_grid=len(freq))
    dt = h.mjd.to_numpy()-x[0]
    window = np.concatenate([abs(np.exp(2j*np.pi*np.outer(f, dt)).mean(axis=1))**2
                             for f in np.array_split(freq, 1+len(freq)*len(dt)//500000)])
    scan = pd.DataFrame(dict(frequency_per_day=freq, window=window, power=np.nan))
    if len(x) < 8 or h.flux_njy.nunique() < 2:
        if len(x) >= 8:
            s['search'] = 'constant flux'
        return s, scan
    ls = LombScargle(dt, h.flux_njy.to_numpy(), h.err_njy.to_numpy())
    power = ls.power(freq, method='cython')
    good = np.isfinite(power) & (power >= 0) & (power <= 1+1e-8) & (window < 1-1e-10)
    if not good.any():
        s['search'] = 'degenerate grid'
        return s, scan
    scan['power'] = np.where(good, power, np.nan)
    i = scan.power.idxmax()
    s.update(search='candidate only', period_d=1/freq[i], peak_power=power[i],
             epoch_mjd=x[0], window_at_peak=window[i], cycles=s['span_d']*freq[i])
    return s, scan


def report(a, dest, o):
    stats, scans = [], []
    a[['model_njy','residual_njy','pull','phase']] = np.nan
    with PdfPages(dest/'timing.pdf') as pdf:
        for (sid, band), block in a.groupby(['source_id','band']):
            fig = Figure(figsize=(11, 9), layout='constrained')
            axes = fig.subplots(3, 2).ravel()
            fig.suptitle(f'{block.rank_id.iloc[0]} / {sid}   {band}   |   {o.reference}   |   exploratory only')
            for series, b in block.groupby('series'):
                g = b[b.usable]
                key = dict(source_id=sid, rank_id=b.rank_id.iloc[0], band=band, series=series)
                row = dict(**key, n=len(g), total=len(b), search='no usable data')
                stats.append(row)
                if g.empty:
                    continue
                mean, err, q = constant(g.flux_njy, g.err_njy)
                res = g.flux_njy-mean
                a.loc[g.index,'model_njy'] = mean
                a.loc[g.index,'residual_njy'] = res
                a.loc[g.index,'pull'] = res/g.err_njy
                row.update(mean_njy=mean, mean_err_njy=err, chi2=q, dof=len(g)-1,
                           p_constant=chi2.sf(q,len(g)-1) if len(g)>1 else np.nan)
                sampling, scan = search(g, o.min_period, o.max_period)
                row.update(sampling)
                label = series + ': ' + sampling['search']
                line = axes[0].errorbar(g.mjd, g.flux_njy, g.err_njy, fmt='o', ms=4, label=label)
                color = line[0].get_color()
                axes[0].axhline(mean, color=color, ls=':', lw=1)
                axes[1].plot(g.mjd, g.snr, 'o', color=color)
                axes[2].errorbar(g.mjd, res, g.err_njy, fmt='.', color=color)
                if scan is not None:
                    scans.append(scan.assign(**key))
                    axes[3].set_xscale('log');axes[4].set_xscale('log')
                    axes[3].plot(scan.frequency_per_day, scan.window, color=color)
                if 'period_d' in row:
                    axes[4].plot(scan.frequency_per_day, scan.power, color=color)
                period = o.fold_period or row.get('period_d')
                if period and sampling['n_timed']:
                    row.update(fold_period_d=period, fold_epoch_mjd=block.mjd.min(),
                               fold_source='specified' if o.fold_period else 'candidate')
                    phase = ((g.mjd-row['fold_epoch_mjd'])/period) % 1
                    a.loc[g.index,'phase'] = phase
                    axes[5].errorbar(phase, g.flux_njy, g.err_njy, fmt='.', color=color,
                                     label=f"{series}: {period:.6g} d ({row['fold_source']})")
            for ax, ylabel, xlabel in zip(axes, ['Flux (nJy)','S/N','Residual (nJy)','Window','LS power','Flux (nJy)'],
                                           ['Start MJD (UTC)']*3+['Frequency (1/d)']*2+['Phase']):
                ax.set(xlabel=xlabel, ylabel=ylabel)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7)
                if not ax.has_data():
                    ax.text(.5,.5,'Not available', ha='center', transform=ax.transAxes)
            pdf.savefig(fig)
    a.to_csv(dest/'curves.csv', index=False)
    pd.DataFrame(stats).to_csv(dest/'constants.csv', index=False)
    if scans:
        pd.concat(scans).to_csv(dest/'periodograms.csv', index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument('--comparisons', nargs='+', help='Restrict field ensemble to these IDs')
    p.add_argument('--csv', type=Path, help='Optional external source_id,file,band,mjd,flux_njy,err_njy CSV')
    p.add_argument('--min-period', type=float, help='Days; default twice median gap')
    p.add_argument('--max-period', type=float, help='Days; default half the baseline')
    p.add_argument('--fold-period', type=float, help='Fold all series on this trial period in days')
    o = p.parse_args(argv)
    if any(x is not None and (not np.isfinite(x) or x <= 0) for x in [o.min_period,o.max_period,o.fold_period]) or (
            o.min_period and o.max_period and o.min_period >= o.max_period):
        p.error('Require positive, increasing period bounds')
    o.timing = True
    t, targets, cat = cache(o)
    a = curves(t, targets, cat, o)
    dest = output(o)
    report(a, dest, o)
    from phot_series import timing_atlas
    timing_atlas(a, targets, o, dest)
    print(f'{len(a)} series rows -> {o.out.resolve()}')


if __name__ == '__main__':
    main()
