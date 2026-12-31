"""Shared ranked display panels. Read cached photometry only, never fit images."""
import math
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from astropy.time import Time
from phot_report import STYLE


def label(o):
    if getattr(o,'coadd',False):
        return 'Archive L4 (coadds)'
    return {"official": "RomanCal", "l4": "Archive L4", "coadd": "Archive L4 (coadds)",
            "l4_coadd": "Archive L4 (coadds)"}.get(getattr(o, "method", ""), "CrowdScope")


def paired_l4(t, o):
    """Use only existing same-exposure strict matches, never rank equality across runs."""
    folder = o.run/'figures'/'unified'
    if o.method not in ('crowdscope','official') or not (folder/'pairs.csv').is_file():
        return None
    pairs = pd.read_csv(folder/'pairs.csv', low_memory=False)
    rows = pairs.loc[pairs.strict.eq(True) & pairs.status.eq('matched')].copy()
    if rows.empty:
        return None
    l4 = pd.read_csv(folder/'L4_entries.csv', low_memory=False)
    keys = ['file','band','label']
    rows = rows.rename(columns={'l4_label':'label','rank':'rank_id'})
    joined = rows.merge(l4[keys+['psf_flux','psf_flux_err']],on=keys,validate='1:1',how='left')
    k = ['rank_id','file','band']
    joined = joined.merge(t[k+['source_id','usable','flux_njy']],on=k,how='left',validate='1:1')
    if (not np.allclose(joined.psf_flux,joined.l4_njy,rtol=1e-6,atol=0) or
            not np.allclose(joined.flux_njy,joined.primary_njy,rtol=1e-6,atol=0) or
            not np.isfinite(joined.psf_flux_err).all() or not (joined.psf_flux_err>0).all()):
        raise ValueError('L4 comparison rows do not match the cached measurements')
    joined['flux_njy'] = joined.psf_flux
    joined['err_njy'] = joined.psf_flux_err
    joined['series'] = 'L4 matched'
    return joined[joined.usable].copy()


def ident(r):
    name = str(r.rank_id)
    if str(r.source_id) != name:
        name += " / " + str(r.source_id)
    if np.isfinite(getattr(r, "distance_arcsec", np.nan)):
        name += f"     {r.distance_arcsec:.3f} arcsec"
    if str(getattr(r, "ambiguous", False)).lower() == "true":
        name += "    [ambiguous]"
    return name


def points(ax, x, y, e, reference=False):
    color = "#285b95" if reference else "black"
    ax.errorbar(x, np.asarray(y) / 1000., yerr=np.asarray(e) / 1000.,
                fmt="s" if reference else "o", color=color, mfc="none" if reference else color,
                ms=3.8, mew=.8, elinewidth=.8, capsize=1.7, linestyle="none")


def save(fig, pdf, dest, stem, page):
    fig.get_layout_engine().set(w_pad=.10, h_pad=.10)
    pdf.savefig(fig, dpi=300)
    if page == 0:
        fig.savefig(dest / (stem + '.png'), dpi=300)
    fig.clear()


def sed_atlas(table, targets, bands, o, dest, reference=None):
    """One observed-frame SED per position; missing groups stay missing."""
    ids = list(targets.itertuples(index=False))
    has_ref = reference is not None and not reference.empty
    stem = 'SED_ranked'
    with mpl.rc_context(STYLE), PdfPages(dest / (stem+'.pdf')) as pdf:
        for page in range(math.ceil(len(ids)/6)):
            fig = Figure(figsize=(7.1,8.3), layout='constrained')
            fig.suptitle(f'{label(o)}   /   Observed SED     |     {page+1} / {math.ceil(len(ids)/6)}', fontsize=11)
            axes = fig.subplots(3,2,squeeze=False).ravel()
            for ax in axes:
                ax.set_visible(False)
            for ax, r in zip(axes,ids[page*6:page*6+6]):
                ax.set_visible(True)
                t = table.loc[table.source_id == r.source_id].set_index('band').reindex(bands)
                x = np.arange(len(bands)); good = t.n.fillna(0).to_numpy() > 0
                ax.set_title(ident(r),fontsize=9,loc='left')
                if good.any():
                    points(ax,x[good] - (.06 if has_ref else 0),t.flux_njy[good],t.err_njy[good])
                else:
                    ax.text(.5,.55,'No usable flux',ha='center',transform=ax.transAxes)
                if has_ref:
                    b = reference[reference.source_id==r.source_id].set_index('band').reindex(bands)
                    ok = b.n.fillna(0).to_numpy()>0
                    if ok.any():points(ax,x[ok]+.06,b.flux_njy[ok],b.err_njy[ok],True)
                if good.any() and (t.flux_njy[good]-t.err_njy[good]).min() <= 0:
                    ax.axhline(0,color='.65',lw=.55,zorder=0)
                ax.set_xticks(x,[f'{band}\n{int(n)}' for band,n in zip(bands,t.n.fillna(0))],fontsize=7)
                ax.set(xlim=(-.5,len(bands)-.5),ylabel=r'$F_\nu$ ($\mu$Jy)')
                ax.minorticks_on();ax.tick_params(axis='x',which='minor',bottom=False,top=False)
            note = 'Blue: strict L4 subset (offset). ' if has_ref else ''
            fig.supxlabel(note+'Numbers: usable primary rows. Formal errors; bands not simultaneous.',fontsize=8)
            save(fig,pdf,dest,stem,page)


def timing_atlas(a,targets,o,dest):
    """Separate band clocks, no fabricated times or interpolation over missing data."""
    bands=sorted(a.band.unique());rows=[]
    reference=a[a.series=='L4 matched']
    main=a[a.series==label(o)].copy()
    if main.empty:raise ValueError('Missing primary series')
    stem='Lightcurve_ranked'
    with mpl.rc_context(STYLE),PdfPages(dest/(stem+'.pdf')) as pdf:
        for page,r in enumerate(targets.itertuples(index=False)):
            fig=Figure(figsize=(7.1,max(3,2.4*math.ceil(len(bands)/2)+.65)),layout='constrained')
            fig.suptitle(label(o)+'   /   '+ident(r),fontsize=11)
            axes=fig.subplots(math.ceil(len(bands)/2),2,squeeze=False).ravel()
            for ax in axes:ax.set_visible(False)
            for ax,band in zip(axes,bands):
                ax.set_visible(True)
                field=main[main.band==band]
                data=field[field.source_id==r.source_id]
                good=data[data.usable & np.isfinite(data.mjd)].sort_values('mjd')
                start=field.mjd.min();end=field.mjd.max();minutes=(end-start)*1440
                unit,factor=('min',1440.) if minutes < 180 else ('d',1.)
                if np.isfinite(start):
                    date=Time(start,format='mjd',scale='utc').isot[:19].replace('T',' ')
                    ax.set_xlabel(f'{unit} since {date} UTC', fontsize=8)
                    pad=max((end-start)*factor*.1,.01)
                    ax.set_xlim(-pad,(end-start)*factor+pad)
                ax.set_title(f'{band}    |    {len(good)} usable',loc='left',fontsize=9)
                ax.set_ylabel(r'$F_\nu$ ($\mu$Jy)');ax.minorticks_on()
                if len(good):
                    points(ax,(good.mjd-start)*factor,good.flux_njy,good.err_njy)
                else:
                    ax.text(.5,.55,'No usable timed flux',ha='center',transform=ax.transAxes)
                blue=reference.loc[(reference.source_id==r.source_id)&(reference.band==band)&
                                   reference.usable&np.isfinite(reference.mjd)]
                if len(blue):points(ax,(blue.mjd-start)*factor,blue.flux_njy,blue.err_njy,True)
                rows.append(dict(rank_id=r.rank_id,source_id=r.source_id,band=band,rows=len(data),l4_matched=len(blue),
                                 usable_timed=len(good),mjd_zero=start,page=page+1,
                                 span_min=(good.mjd.max()-good.mjd.min())*1440 if len(good)>1 else None))
            key='Blue: matched L4. ' if len(reference) else ''
            fig.supxlabel(key+'Separate clock per band. Formal errors only. Single points do not test variability.',fontsize=8)
            save(fig,pdf,dest,stem,page)
    pd.DataFrame(rows).to_csv(dest/'lightcurve_index.csv',index=False)


def coadd_flux(table, directory):
    """Join the original archive PSF columns to an older positions-only export."""
    from pathlib import Path
    import pyarrow.parquet as pq
    required = ['psf_flags','warning_flags','image_flags','image_flags2']
    if not directory.is_dir():
        raise ValueError('Use --l4 DIR with the local coadd Parquet catalogs')
    if not {'label','catalog','file','ra','dec',*required} <= set(table):
        raise ValueError('Missing coadd identity, coordinates or flags')
    table = table.copy()
    table['psf_flux'] = np.nan
    table['psf_flux_err'] = np.nan
    for name, part in table.groupby('file'):
        if not name.endswith('_coadd.asdf') or Path(name).name != name:
            raise ValueError('Invalid coadd filename')
        expected = name.removesuffix('_coadd.asdf')+'_cat.parquet'
        paths = [p for p in directory.rglob('*_cat.parquet') if p.name == expected]
        if len(paths)!=1 or not part.catalog.eq(expected).all():
            raise ValueError('Need exactly one matching catalog: '+expected)
        pf = pq.ParquetFile(paths[0]); schema = pf.schema_arrow
        parent = (schema.metadata or {}).get(b'roman.meta.image.filename',b'').decode().strip('"')
        if parent not in (name, name.removesuffix('_coadd.asdf')):
            raise ValueError('L4 parent mismatch: '+expected)
        cols = ['psf_flux','psf_flux_err']
        if any(k not in schema.names or (schema.field(k).metadata or {}).get(b'unit') != b'nJy' for k in cols):
            raise ValueError('Unverified coadd PSF flux/error units: '+expected)
        raw = pf.read(columns=['label','ra','dec',*required,*cols]).to_pandas()
        if raw.label.isna().any() or not raw.label.is_unique or not part.label.isin(raw.label).all():
            raise ValueError('Missing or duplicate coadd label')
        match = raw.set_index('label').loc[part.label]
        if (not np.allclose(part[['ra','dec']], match[['ra','dec']], atol=1e-9, rtol=0)
                or not np.array_equal(part[required].to_numpy(),match[required].to_numpy())):
            raise ValueError('Coadd position/flag mismatch')
        table.loc[part.index, cols] = match[cols].to_numpy(float)
    table['flux_unit'] = 'nJy'
    return table
