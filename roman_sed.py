"""Offline Roman flux-space SED diagnostics with optional local Synphot inputs."""
import argparse
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from roman_timing import cache, common, constant, output
from phot_series import sed_atlas, label


def ab(f, e):
    if not np.isfinite(f) or f <= 0:
        return np.nan, np.nan
    return (f*u.nJy).to_value(u.ABmag), 2.5 / np.log(10) * e/f


def summarize(t, extinction):
    rows = []
    for (sid, rank, band), block in t.groupby(['source_id','rank_id','band']):
        g = block[block.usable]
        f, e, q = constant(g.flux_njy, g.err_njy) if len(g) else (np.nan,)*3
        m, dm = ab(f, e)
        a = extinction.get(band, np.nan)
        scale = 10**(0.4*a)
        rows.append(dict(source_id=sid, rank_id=rank, band=band, total=len(block), n=len(g),
                         flux_njy=f, err_njy=e, chi2_constant=q, snr=f/e, ab=m, ab_err=dm,
                         A_mag=a, ab0=m-a, flux0_njy=f*scale, err0_njy=e*scale))
    return pd.DataFrame(rows)


def named(values):
    result = {}
    for entry in values:
        k, sep, v = entry.partition('=')
        if not sep or not k or not v or k in result:
            raise ValueError('Use distinct NAME=VALUE entries')
        result[k] = v
    return result


def table(path, column):
    x = pd.read_csv(Path(path))
    wave, values = x.wavelength_A.to_numpy(float), x[column].to_numpy(float)
    if (len(wave) < 3 or not np.isfinite([wave, values]).all() or wave[0] <= 0
            or (np.diff(wave) <= 0).any() or (values < 0).any() or not values.any()):
        raise ValueError(f'Invalid wavelength or {column}: {path}')
    return wave*u.AA, values


def synthetic(o, bands):
    files = named(o.passband)
    explicit = {k:float(v) for k,v in named(o.extinction).items()}
    if explicit and (set(explicit) != set(bands) or any(not np.isfinite(a) or a < 0 for a in explicit.values())):
        raise ValueError('Supply nonnegative A_band in mag for every observed band')
    if set(files)-set(bands):
        raise ValueError('Passband not in cache')
    if o.ebv and set(files) != set(bands):
        raise ValueError('E(B-V) requires measured responses for every observed band')
    extinction = explicit or dict.fromkeys(bands, 0.)
    if not files:
        if o.spectrum or o.temperatures:
            raise ValueError('Synthetic photometry needs --passband')
        return extinction, pd.DataFrame()
    from synphot import Observation, SourceSpectrum, SpectralElement
    from synphot.models import BlackBodyNorm1D, ConstFlux1D, Empirical1D
    if o.ebv:
        from dust_extinction.parameter_averages import F99

    responses = {}
    for band, path in files.items():
        wave, response = table(path, 'throughput')
        if response.max() > 1 or response[0] or response[-1]:
            raise ValueError('Throughput must be in [0,1] and zero at both ends')
        bp = SpectralElement(Empirical1D, points=wave, lookup_table=response)
        screen = None
        if o.ebv:
            trans = F99(Rv=o.rv).extinguish(wave, Ebv=o.ebv)
            screen = SpectralElement(Empirical1D, points=wave, lookup_table=trans)
            flat = SourceSpectrum(ConstFlux1D, amplitude=1*u.Jy)
            ratio = Observation(flat*screen, bp).effstim(u.Jy) / Observation(flat, bp).effstim(u.Jy)
            extinction[band] = -2.5*np.log10(ratio.value)
        responses[band] = (bp, screen)

    def models():
        for temp in o.temperatures or np.arange(2500, 12501, 250):
            if not np.isfinite(temp) or temp <= 0:
                raise ValueError('Temperatures must be positive Kelvin')
            yield 'blackbody', f'{temp:g}', SourceSpectrum(BlackBodyNorm1D, temperature=temp)
        for name, path in named(o.spectrum).items():
            wave, flux = table(path, 'flux_njy')
            for bp, _ in responses.values():
                if wave[0] > bp.waveset[0] or wave[-1] < bp.waveset[-1]:
                    raise ValueError(f'Incomplete spectral coverage: {name}')
            yield 'stellar', name, SourceSpectrum(Empirical1D, points=wave, lookup_table=flux*u.nJy)

    rows = []
    for family, model, spec in models():
        for band, (bp, screen) in responses.items():
            intrinsic = Observation(spec, bp).effstim(u.nJy).value
            observed = (Observation(spec*screen, bp).effstim(u.nJy).value if screen is not None
                        else intrinsic*10**(-0.4*extinction[band]))
            rows.append(dict(family=family, model=model, band=band, pivot_A=bp.pivot().value,
                             intrinsic_njy=intrinsic, model_njy=observed))
    return extinction, pd.DataFrame(rows)


def fit_grid(measured, grid):
    """Profile the non-negative amplitude on the same bands for every template."""
    result = []
    for (family, name), model in grid.groupby(['family','model']):
        data = measured[measured.n > 0].merge(model, on='band', validate='1:1')
        if len(data) < 2:
            continue
        x = data.model_njy.to_numpy()/data.err_njy.to_numpy()
        y = data.flux_njy.to_numpy()/data.err_njy.to_numpy()
        if not np.isfinite(x).all() or x@x <= 0:
            raise ValueError('Degenerate template: ' + name)
        amp = max(0., (x@y)/(x@x))
        result.append(dict(source_id=data.source_id.iloc[0], family=family, model=name,
                           bands=','.join(data.band), n=len(data), scale=amp, at_boundary=amp==0,
                           chi2=np.sum((y-amp*x)**2), dof_fixed_shape=len(data)-1))
    fits = pd.DataFrame(result)
    if not fits.empty:
        fits['minimum'] = fits.chi2 == fits.groupby('family').chi2.transform('min')
    return fits


def diagrams(summary, targets, bands, pdf, dest, method='CrowdScope'):
    x, y, z = bands
    m = summary.pivot(index='source_id', columns='band', values='ab0')
    e = summary.pivot(index='source_id', columns='band', values='ab_err')
    d = pd.DataFrame({'color_xy':m[x]-m[y], 'color_yz':m[y]-m[z], 'mag_y':m[y],
                      'err_xy':np.hypot(e[x],e[y]), 'err_yz':np.hypot(e[y],e[z]),
                      'err_y':e[y], 'shared_cov_mag2':-e[y]**2})
    selected = d.index.isin(targets.source_id)
    d.assign(selected=selected, x=x, y=y, z=z).to_csv(dest/'colors.csv')
    fig = Figure(figsize=(10,5), layout='constrained')
    frame = 'extinction-corrected' if summary.A_mag.fillna(0).ne(0).any() else 'observed'
    fig.suptitle(f'{method} | {frame} AB | positive means only')
    for ax, ordinate, label, err in zip(fig.subplots(1,2), ['mag_y','color_yz'], [y,f'{y} - {z}'], ['err_y','err_yz']):
        ax.scatter(d.color_xy,d[ordinate],s=10,c='0.6')
        for sid, row in d[selected].dropna(subset=['color_xy',ordinate]).iterrows():
            ax.errorbar(row.color_xy,row[ordinate],xerr=row.err_xy,yerr=row[err],fmt='o',label=sid)
        ax.set(xlabel=f'{x} - {y} (mag)', ylabel=label+' (mag)')
        if ordinate == 'mag_y':
            ax.invert_yaxis()
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    if all(k in summary for k in ('A_mag','band')):
        a=summary.groupby('band').A_mag.first()
        for ax,dy in zip(fig.axes,[a[y],a[y]-a[z]]):
            dx=a[x]-a[y]
            if np.isfinite([dx,dy]).all() and np.hypot(dx,dy)>0:
                # Preserve data units: draw at the median with the actual vector length.
                x0=float(np.nanmedian(d.color_xy)) if d.color_xy.notna().any() else 0.
                y0=float(np.mean(ax.get_ylim()))
                ax.plot([x0,x0+dx],[y0,y0+dy],alpha=0)
                ax.annotate('',(x0+dx,y0+dy),(x0,y0),arrowprops={'arrowstyle':'->','color':'firebrick'})
    pdf.savefig(fig)


def distance_profiles(o, bands, selected, dest):
    from copy import copy
    import itertools
    names=named(o.spectrum)
    if not names or set(named(o.passband))!=set(bands):raise ValueError('Need templates at 10 pc and all passbands')
    if o.pairs and len(names)>50:raise ValueError('Limit pair grid to 50 templates')
    fits=[]
    for ebv in sorted(set(o.distance_grid)):
        if not 0<=ebv<np.inf:raise ValueError('Invalid reddening')
        p=copy(o);p.ebv=ebv;p.temperatures=[5000.]
        grid=synthetic(p,bands)[1];g=grid[grid.family=='stellar'].pivot(index='model',columns='band',values='model_njy')
        models=[(k,'',g.loc[k]) for k in names]
        if o.pairs:models.extend((k,l,g.loc[k]+g.loc[l]) for k,l in itertools.combinations_with_replacement(names,2))
        for sid,obs in selected[selected.n>0].groupby('source_id'):
            if len(obs)<3:continue
            y=obs.flux_njy.to_numpy()/obs.err_njy.to_numpy()
            for k,l,f in models:
                x=f.loc[obs.band].to_numpy()/obs.err_njy.to_numpy()
                if not np.isfinite(x).all() or x@x<=0:continue
                scale=max(0.,float(x@y/(x@x)))
                fits.append(dict(source_id=sid,primary=k,secondary=l,ebv=ebv,rv=o.rv,n=len(x),
                                 boundary=not scale,distance_pc=10/np.sqrt(scale) if scale else np.nan,
                                 chi2=float(np.sum((y-scale*x)**2))))
    if not fits:raise ValueError('No valid three-band distance fit')
    pd.DataFrame(fits).sort_values(['source_id','chi2']).to_csv(dest/'distance_grid.csv',index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument('--l4',type=Path,help='Local Parquet root for a positions-only L3 coadd rank export. SED only.')
    p.add_argument('--colors', nargs=3, metavar=('X','Y','Z'), help='X-Y versus Y and Y-Z')
    p.add_argument('--passband', action='append', default=[], metavar='BAND=CSV')
    p.add_argument('--spectrum', action='append', default=[], metavar='MODEL=CSV')
    p.add_argument('--temperatures', nargs='+', type=float, help='Blackbody grid in Kelvin')
    ext = p.add_mutually_exclusive_group()
    ext.add_argument('--extinction', action='append', default=[], metavar='BAND=MAG')
    ext.add_argument('--ebv', type=float, default=0., help='F99 foreground E(B-V)')
    p.add_argument('--distance-grid',type=float,nargs='+',help='E(B-V) grid; requires absolute stellar spectra at 10 pc')
    p.add_argument('--absolute-10pc',action='store_true',help='Assert input spectral normalization at 10 pc')
    p.add_argument('--pairs',action='store_true',help='Also test sums of two stellar spectra at a shared distance')
    p.add_argument('--rv', type=float, default=3.1)
    o = p.parse_args(argv)
    if not np.isfinite(o.ebv) or o.ebv < 0 or not 2 <= o.rv <= 6:
        p.error('Require E(B-V) >= 0 and 2 <= R_V <= 6')
    if bool(o.distance_grid)!=o.absolute_10pc or (o.pairs and not o.distance_grid) or (o.distance_grid and o.extinction):p.error('Distance grid needs --absolute-10pc and no explicit band corrections')
    t, targets, _ = cache(o)
    bands = sorted(t.band.unique())
    colors = o.colors or bands[:3]
    if o.colors and (len(set(colors)) < 3 or set(colors)-set(bands)):
        p.error('Choose three distinct bands from ' + str(bands))
    extinction, grid = synthetic(o, bands)
    summary = summarize(t, extinction)
    # Complete source x band table, including missing bands with n=0 and no invented flux.
    keys = pd.MultiIndex.from_product([targets.source_id.tolist(), bands], names=['source_id','band'])
    selected = summary.set_index(['source_id','band']).reindex(keys).reset_index()
    selected['rank_id'] = selected.source_id.map(dict(zip(targets.source_id, targets.rank_id)))
    for column in ('n','total'):
        selected[column] = selected[column].fillna(0).astype(int)
    selected['method'] = label(o)
    selected['A_mag'] = selected.band.map(extinction)
    selected['status'] = np.select([selected.total==0, selected.n==0, selected.n==1],
                                   ['missing','excluded','single'], default='multiple')
    dest = output(o)
    if o.distance_grid:distance_profiles(o,bands,selected,dest)
    selected.to_csv(dest/'sed.csv', index=False)
    wide = selected.pivot(index=['rank_id','source_id'],columns='band',values=['flux_njy','err_njy','n'])
    wide.columns = [f'{band}_{metric}' for metric,band in wide.columns]
    wide.to_csv(dest/'sed_wide.csv')
    targets.to_csv(dest/'targets.csv', index=False)
    from phot_series import paired_l4
    ref = paired_l4(t,o)
    overlay = None
    if ref is not None and len(ref):
        overlay = summarize(ref, extinction)
        overlay = overlay.loc[overlay.source_id.isin(targets.source_id)]
        overlay.to_csv(dest/'l4_matched_sed.csv',index=False)
    sed_atlas(selected, targets, bands, o, dest,overlay)
    t[t.source_id.isin(targets.source_id)].to_csv(dest/'exposures.csv', index=False)
    if not grid.empty:
        grid.to_csv(dest/'synthetic.csv', index=False)
    all_fits = []
    with PdfPages(dest/'sed.pdf') as pdf:
        if len(colors) == 3:
            diagrams(summary, targets, colors, pdf, dest, label(o))
        for sid, g in selected.groupby('source_id', sort=False):
            fig = Figure(figsize=(9,5), layout='constrained')
            ax, residual = fig.subplots(2,1,sharex=True,gridspec_kw={'height_ratios':[3,1]})
            residual.axhline(0,color='.6',lw=.8)
            residual.set(ylabel='(Data - model) / err',xlabel='Filter')
            ax.set(title=f'{g.rank_id.iloc[0]} / {sid} | observed frame, fixed extinction',
                   ylabel='Flux density (nJy)', xticks=range(len(bands)), xticklabels=bands)
            index = {b:i for i,b in enumerate(bands)}
            ax.axhline(0, color='0.6', lw=1)
            ax.errorbar(g.band.map(index),g.flux_njy,yerr=g.err_njy,fmt='ko',label=label(o))
            if not grid.empty:
                fits = fit_grid(g,grid)
                if not fits.empty:
                    all_fits.append(fits)
                    for r in fits[fits.minimum & ~fits.at_boundary].drop_duplicates('family').itertuples():
                        v = grid[(grid.family==r.family) & (grid.model==r.model)].sort_values('band')
                        line,=ax.plot(v.band.map(index),r.scale*v.model_njy,'o',mfc='none',label=f'{r.family}: {r.model}')
                        used=g[g.n>0].merge(v,on='band',validate='1:1')
                        residual.plot(used.band.map(index),(used.flux_njy-r.scale*used.model_njy)/used.err_njy,
                                      'o',color=line.get_color(),ms=4)
            if grid.empty:
                residual.set_visible(False);ax.tick_params(labelbottom=True);ax.set_xlabel('Filter')
            ax.legend()
            pdf.savefig(fig)
    if all_fits:
        pd.concat(all_fits).to_csv(dest/'fits.csv', index=False)
    print(f'{len(selected)} band rows; {len(grid)} synthetic rows; {len(all_fits)} sources fitted -> {dest}')


if __name__ == '__main__':
    main()
