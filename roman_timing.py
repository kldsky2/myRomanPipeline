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


def common(p):
    p.add_argument('--run', type=Path, required=True, help='Photometry cache directory')
    p.add_argument('--sources', nargs='+', required=True, help='Full catalog ranks or CrowdScope IDs')
    p.add_argument('--out', type=Path, required=True, help='New directory outside the cache')
    p.add_argument('--reference', help='Select one reference branch (required for multi-branch runs)')


def cache(o):
    if (o.run/'summary.json').exists():
        from phot_report import fingerprint
        summary=json.loads((o.run/'summary.json').read_text())
        if summary.get('status') not in ('COMPLETE','PARTIAL'):raise ValueError('Incomplete phot run')
        if summary.get('science_hash') and summary['science_hash']!=fingerprint(o.run):raise ValueError('Changed photometry cache')
        o.input_status=summary['status']
    cat = ranked(pd.read_csv(o.run / 'catalog.csv',float_precision='round_trip'))
    targets = choose(cat, selection(o.sources, None))
    t = pd.read_csv(o.run / 'photometry.csv', low_memory=False).dropna(subset=['source_id'])
    if 'reference' not in t:
        t['reference'] = 'none'
    branches = t.reference.dropna().unique()
    if o.reference is None and len(branches) == 1:
        o.reference = branches[0]
    if o.reference not in branches:
        raise ValueError('Select --reference from ' + str(list(branches)))
    t = attach(t[t.reference == o.reference], cat).reset_index(drop=True)
    if t[['file','band']].isna().any().any() or t.duplicated(['source_id','file']).any():
        raise ValueError('Missing file/band or duplicate exposure for a source')
    if t.groupby('file').band.nunique().max() > 1:
        raise ValueError('Inconsistent band for exposure')
    if not set(targets.source_id) <= set(t.source_id):
        raise ValueError('Selected source missing from photometry')
    t['usable'] = valid(t) & t.flag.eq('OK')
    return t, targets, cat


def valid(t):
    return np.isfinite(t.flux_njy) & np.isfinite(t.err_njy) & (t.err_njy > 0)


def output(o):
    dest = o.out.resolve()
    if dest.is_relative_to(o.run.resolve()):
        raise ValueError('Keep output outside the read-only cache')
    dest.mkdir(parents=True, exist_ok=False)
    args = {**vars(o), 'run': o.run.resolve(), 'cwd': Path.cwd()}
    (dest / 'options.json').write_text(json.dumps(args, default=str, indent=2) + '\n')
    return dest


def constant(f, e):
    w = np.asarray(e, float) ** -2
    mean = np.average(f, weights=w)
    return mean, 1 / np.sqrt(w.sum()), np.sum(((np.asarray(f)-mean)/e)**2)


def timestamps(t, root):
    times = {}
    for name, g in t.groupby('file'):
        zfile = root / 'crowdscope' / (Path(name).stem + '.npz')
        raw, origin = '', 'missing'
        if zfile.is_file():
            with np.load(zfile, allow_pickle=False) as z:
                if 'start_time' in z:
                    raw = z['start_time'].item()
                    if isinstance(raw, bytes):
                        raw = raw.decode()
                    origin = 'npz'
        if not raw and 'start_time' in g:
            vals = g.start_time.dropna().unique()
            if len(vals) > 1:
                raise ValueError('Conflicting timestamps: ' + name)
            if len(vals):
                raw, origin = vals[0], 'photometry'
        try:
            mjd = Time(str(raw), scale='utc').mjd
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
        v['flux_njy'] /= v.factor
        v['series'] = 'relative'
        rows.append(v)
    return rows


def curves(t, targets, cat, o):
    times = timestamps(t, o.run)
    t = t.drop(columns=['start_time'], errors='ignore').join(times, on='file')
    data = t[t.source_id.isin(targets.source_id)].copy()
    data['series'] = 'CrowdScope'
    parts = [data]
    if {'psf_flux','psf_flux_err','status','ambiguous'} <= set(data):
        r = data[data.status.eq('mutual')].copy()
        r['flux_njy'], r['err_njy'] = r.psf_flux, r.psf_flux_err
        r['series'] = 'reference'
        r['usable'] = valid(r) & r.ambiguous.eq(False)
        for key in ['psf_flags','image_flags','image_flags2','warning_flags']:
            r['usable'] &= r[key].eq(0) if key in r else False
        if len(r):
            parts.append(r)
    if o.comparisons:
        ids = choose(cat, selection(o.comparisons, None)).source_id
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
    a = curves(*cache(o), o)
    report(a, output(o), o)
    print(f'{len(a)} series rows -> {o.out.resolve()}')


if __name__ == '__main__':
    main()
