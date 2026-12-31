"""Single-band difference imaging for local calibrated exposures: target or full pair."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import mad_std, sigma_clipped_stats
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter
from scipy.signal import fftconvolve

from dia_input import read_frame
from roman_difference import kernel


def project(path, sky, scale, conversion):
    return resample(prepare(path, scale, conversion), sky)


def prepare(path, scale, conversion):
    data, err, w, band, unit, mjd = read_frame(path)
    if u.Unit(unit) == u.DN/u.s:
        if path.suffix.lower() == '.asdf':
            import asdf
            with asdf.open(path) as f:
                meta = f['roman']['meta']
                if meta['cal_step']['photom'] != 'COMPLETE':
                    raise ValueError('Photom incomplete')
                conversion = float(meta['photometry']['conversion_megajanskys'])
        if not conversion or not 0 < conversion < np.inf:
            raise ValueError('DN/s requires a valid conversion to MJy/sr')
    else:
        conversion = u.Unit(unit).to(u.MJy/u.sr)
    factor = conversion * 1e15 * np.deg2rad(scale/3600)**2
    return path, data, err, w, band, unit, mjd, factor


def resample(frame, sky):
    path, data, err, w, band, unit, mjd, factor = frame
    x, y = w.world_to_pixel_values(*sky)
    ny, nx = data.shape
    good = (x >= 0) & (x < nx-1) & (y >= 0) & (y < ny-1)
    if not good.any():
        raise ValueError(f'No geometric overlap: {path}')
    x, y = np.where(good, x, 0), np.where(good, y, 0)
    i, j = x.astype(int), y.astype(int)
    dx, dy = x-i, y-j
    image, var = np.zeros_like(x), np.zeros_like(y)
    for a, b, weight in [(0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)]:
        image += weight*data[j+b,i+a]
        var += (weight*err[j+b,i+a])**2
    good &= np.isfinite(image) & np.isfinite(var) & (var > 0)
    if good.sum() < 100:
        raise ValueError(f'Insufficient clean overlap: {path}')
    bg = float(sigma_clipped_stats(image[good])[1])
    info = dict(path=str(path), band=band, mjd=mjd, unit=unit, background=bg,
                factor_njy=factor, valid=int(good.sum()))
    return np.where(good,(image-bg)*factor,np.nan), np.where(good,var*factor**2,np.nan), info


def sfft(ref, sci, valid, half):
    from sfft_rapid_crowded import run_sfft_rapid
    y,x = np.indices(ref.shape)
    use = valid & (np.hypot(x-x.mean(),y-y.mean()) > 8)
    stars = use & (ref > 4*mad_std(ref[use]))
    fit = binary_dilation(stars, iterations=5) & use
    if stars.sum() < 20 or fit.sum() < 5*(2*half+1)**2:
        raise ValueError('Not enough training pixels away from target for SFFT')
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, arr in enumerate([ref,sci,(~fit).astype(np.int16)]):
            files.append(str(Path(tmp)/f'{i}.fits'))
            fits.writeto(files[-1],arr)
        product, coefficients, _ = run_sfft_rapid(files[1],files[0],files[2],
            ForceConv='REF', GKerHW=half, KerPolyOrder=0, BGPolyOrder=0,
            ConstPhotRatio=True, backend='Numpy', nCPUthreads=1, verbose=0)
        diff = fits.getdata(product)
        solution = fits.getdata(coefficients)
    if not np.isfinite(solution).all():
        raise ValueError('Unstable SFFT solution')
    return diff, solution


def zogy(ref, sci, pr, ps, vr, vs):
    # Equal photometric scales. Normalize the proper difference to unit response.
    n = len(ref)
    pad = max(*pr.shape,*ps.shape)
    side = n+2*pad
    def otf(k):
        h,w = np.array(k.shape)//2
        return np.fft.fft2(np.fft.ifftshift(np.pad(k,((side//2-h,)*2,(side//2-w,)*2))))
    r,s = otf(pr),otf(ps)
    denom = np.sqrt(vs*abs(r)**2+vr*abs(s)**2)
    factor = np.sqrt(vr+vs)/np.maximum(denom,1.e-6*denom.max())
    num = r*np.fft.fft2(np.pad(sci,pad))-s*np.fft.fft2(np.pad(ref,pad))
    diff = np.fft.ifft2(num*factor).real[pad:-pad,pad:-pad]
    k = np.fft.fftshift(np.fft.ifft2(r*s*factor).real)
    m = side//2
    h = pad//2
    return diff, k[m-h:m+h+1,m-h:m+h+1]


def psf(path, fwhm):
    if path:
        k = kernel(path)
        if k.shape[0] != k.shape[1] or len(k)<3:
            raise ValueError('Require a square PSF of at least 3 pixels')
        return k
    if not fwhm or not 0.8 <= fwhm <= 8:
        raise ValueError('Provide PSF files or explicit Gaussian FWHM (0.8 to 8 pixels)')
    h = int(np.ceil(1.7*fwhm))
    y,x = np.mgrid[-h:h+1,-h:h+1]
    k = np.exp(-.5*(x*x+y*y)/(fwhm/2.35482)**2)
    return k/k.sum()


def subtract(a, out):
    files = a.refs+a.epochs
    if len({(p.stat().st_dev,p.stat().st_ino) for p in files}) != len(files) or len({p.name for p in files}) != len(files):
        raise ValueError('Reference and science filenames must all be distinct')
    n = a.size
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN','DEC--TAN']
    w.wcs.crval = [a.ra,a.dec]
    w.wcs.crpix = [(n+1)/2]*2
    w.wcs.cdelt = np.array([-1,1])*a.scale/3600
    sky = w.pixel_to_world_values(*np.indices((n,n))[::-1])
    def load(p):
        return project(p,sky,a.scale,a.fits_conversion)
    refs, variances, records = zip(*(load(p) for p in a.refs))
    bands = {row['band'] for row in records}
    if len(bands)!=1:
        raise ValueError('Mixed reference filters')
    band = next(iter(bands))
    cover = np.isfinite(refs).sum(axis=0)
    # Equal weights and complete coverage keep the reference PSF spatially consistent.
    ref = np.mean(refs,axis=0)
    vr = np.sum(variances,axis=0)/len(refs)**2
    header = w.to_header()
    header.update(FILTER=band,BUNIT='nJy',TIMESYS='UTC')
    fits.HDUList([fits.PrimaryHDU(ref,header),fits.ImageHDU(np.sqrt(vr),name='ERR'),
                  fits.ImageHDU(cover.astype('i4'),name='NEXP')]).writeto(out/'reference.fits')
    pr = psf(a.ref_psf,a.ref_fwhm) if a.method != 'sfft' else None
    epochs = []
    for i,p in enumerate(a.epochs):
        sci,vs,info = load(p)
        if info['band'] != band:
            raise ValueError('Filter mismatch')
        ps = psf(a.epoch_psfs[i] if a.epoch_psfs else None, a.fwhm)
        good = np.isfinite(ref) & np.isfinite(sci)
        if good.sum() < 256:
            raise ValueError('Insufficient overlap')
        r,s = np.where(good,ref,0.), np.where(good,sci,0.)
        half = a.half
        if a.method == 'sfft':
            d,sol = sfft(r,s,good,half)
            np.save(out/f'kernel_{i:04}.npy',sol)
            k = ps
        elif a.method == 'zogy':
            d,k = zogy(r,s,pr,ps,np.median(vr[good]),np.median(vs[good]))
            half = max(len(pr),len(ps))
        else:
            d = fftconvolve(s,pr,'same')-fftconvolve(r,ps,'same')
            k = fftconvolve(pr,ps)
            half = max(len(pr),len(ps))//2
        valid = minimum_filter(good.astype('u1'),size=2*half+1,mode='constant',cval=0).astype(bool)
        d[~valid] = np.nan
        if not np.isfinite(d).any():
            raise ValueError('No valid difference pixels')
        h = header.copy()
        h.update(METHOD=a.method, **{'MJD-OBS':info['mjd']})
        info.update(product=f'diff_{i:04}.fits',valid_difference=int(np.isfinite(d).sum()))
        fits.HDUList([fits.PrimaryHDU(d,h),fits.ImageHDU(sci,h,name='SCI'),
                      fits.ImageHDU(k,name='PSF'),fits.ImageHDU((~np.isfinite(d)).astype('u1'),name='MASK')]).writeto(out/info['product'])
        epochs.append(info)
    return dict(band=band,refs=records,epochs=epochs,settings=vars(a),status='EXPLORATORY')


def flux_map(d,k):
    # Constant background projected out of the least-squares filter.
    ok = np.isfinite(d)
    weight = k-k.mean()
    if not np.isfinite(weight).all() or np.sum(weight**2) <= 0:
        raise ValueError('Degenerate effective PSF')
    f = fftconvolve(np.where(ok,d,0.), weight[::-1,::-1],'same')/np.sum(weight**2)
    full = minimum_filter(ok.astype('u1'),size=k.shape,mode='constant',cval=0)
    f[full==0] = np.nan
    samples = f[np.isfinite(f)]
    if len(samples)<256 or not 0 < mad_std(samples) < np.inf:
        raise ValueError('Insufficient pixels for empirical scatter')
    return f, float(mad_std(samples))


def center_fit(d, k, f, noise, allow_partial):
    """Fixed-position photometry only. Never feed this fallback to peak finding."""
    y,x = np.array(d.shape)//2
    h,w = np.array(k.shape)//2
    if any(i%2==0 for i in k.shape) or h>y or w>x:
        raise ValueError('Invalid PSF support')
    stamp = d[y-h:y+h+1,x-w:x+w+1]
    ok = np.isfinite(stamp)
    p = k[ok].astype(float)
    z = stamp[ok].astype(float)
    centered = p-p.mean() if p.size else p
    power = centered@centered
    info = power / np.sum((k-k.mean())**2)
    mass = np.abs(p).sum()/np.abs(k).sum()
    row = dict(status='HOLD', reason='', delta_njy=np.nan, score=np.nan,
               scatter_njy=noise, valid_pixels=p.size, total_pixels=k.size,
               psf_fraction=mass, info_fraction=info, center_valid=bool(ok[h,w]),
               search_pixels=int(np.isfinite(f).sum()), controls=0,
               background_njy=np.nan, residual_rms_njy=np.nan, max_loo_shift_njy=np.nan)
    def hold(reason):
        row['reason'] = reason
        return row
    if ok.all():
        flux = f[y,x]
        status = 'OK'
    else:
        if not allow_partial:
            return hold('INCOMPLETE_WINDOW')
        row['scatter_njy'] = np.nan
        if not ok[h,w] or not ok[np.abs(k)>=0.5*np.abs(k).max()].all():
            return hold('MASKED_CORE')
        if p.size<6 or ok.mean()<0.6 or mass<0.9 or info<0.8 or not power>0:
            return hold('LOW_SUPPORT')
        if min(ok[:h].sum(),ok[h+1:].sum(),ok[:,:w].sum(),ok[:,w+1:].sum())<2:
            return hold('ONE_SIDED')
        # Equal weights: upstream difference FITS has no propagated variance.
        # Keep the original PSF normalization and fit a local constant.
        flux = centered@z/power
        status = 'PARTIAL_MASK'
        weight = np.zeros_like(k,dtype=float)
        weight[ok] = centered/power
        grid = fftconvolve(np.where(np.isfinite(d),d,0.),weight[::-1,::-1],'same')
        controls = np.isfinite(f) & np.isfinite(grid)
        controls[max(0,y-2*h):y+2*h+1,max(0,x-2*w):x+2*w+1] = False
        row['controls'] = int(controls.sum())
        if row['controls']<256:
            return hold('TOO_FEW_CONTROLS')
        noise = float(mad_std(grid[controls]))
        if not 0<noise<np.inf:
            return hold('INVALID_CONTROL_SCATTER')
    if not np.isfinite(flux):
        return hold('INVALID_FIT')
    bg = np.mean(z-flux*p)
    residual = z-flux*p-bg
    leverage = 1/p.size+centered**2/power
    if np.max(leverage)<1-1e-10:
        row['max_loo_shift_njy'] = np.max(np.abs(centered*residual/(power*(1-leverage))))
    elif status=='PARTIAL_MASK':
        return hold('UNSTABLE_FIT')
    row.update(status=status,delta_njy=flux,score=flux/noise,scatter_njy=noise,
               background_njy=bg,residual_rms_njy=np.sqrt(np.mean(residual**2)))
    return row


def compare(table, meta, forced, radius):
    cat = pd.read_csv(table, dtype={'source_id':str})
    band = meta['band']
    refnames = [Path(r['path']).name for r in meta['refs']]
    names = refnames + [r['file'] for r in forced]
    cat = cat[(cat.band==band) & cat.file.isin(names)].copy()
    if cat.duplicated(['file','source_id']).any():
        raise ValueError('Duplicate CrowdScope keys')
    a = meta['settings']
    target = SkyCoord(a['ra'],a['dec'],unit='deg')
    cat['sep_arcsec'] = target.separation(SkyCoord(cat.ra,cat.dec,unit='deg')).arcsec
    cat = cat[cat.sep_arcsec <= radius]
    if cat.source_id.nunique()!=1 or cat.source_id.isna().any():
        return 'AMBIGUOUS_OR_MISSING'
    cat = cat[(cat.flag=='OK') & np.isfinite(cat.flux_njy) & np.isfinite(cat.err_njy) & (cat.err_njy>0)].set_index('file')
    if not set(refnames)<=set(cat.index):
        return 'REFERENCE_HOLD'
    ref = cat.loc[refnames]
    for row in forced:
        if row['file'] in cat.index:
            z = cat.loc[row['file']]
            row.update(crowd_id=z.source_id,crowd_sep_arcsec=z.sep_arcsec,
                       crowd_delta_njy=z.flux_njy-ref.flux_njy.mean(),
                       crowd_err_njy=np.sqrt(z.err_njy**2+np.sum(ref.err_njy**2)/len(ref)**2))
    return 'COMPLETE' if set(names)<=set(cat.index) else 'PARTIAL'


def detect(a,out):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages
    meta = json.loads((a.run/'run.json').read_text())
    ref = fits.getdata(a.run/'reference.fits')
    detections, forced = [], []
    with PdfPages(out/'images.pdf') as pdf:
        for epoch in meta['epochs']:
            with fits.open(a.run/epoch['product']) as hd:
                d, k, sci = hd[0].data,hd['PSF'].data,hd['SCI'].data
                w = WCS(hd[0].header)
                if hd[0].header['FILTER']!=meta['band'] or hd[0].header['MJD-OBS']!=epoch['mjd']:
                    raise ValueError('Epoch metadata mismatch')
                if 'MASK' in hd:
                    mask = hd['MASK'].data
                    if mask.shape != d.shape: raise ValueError('MASK shape mismatch')
                    d = np.where(mask==0,d,np.nan)
                f,noise = flux_map(d,k)
                z = f/noise
                strength = np.nan_to_num(abs(z),nan=0.)
                peaks = (strength>=a.threshold) & (strength==maximum_filter(strength,size=5))
                key = dict(file=Path(epoch['path']).name,band=meta['band'],mjd=epoch['mjd'])
                for y,x in zip(*np.where(peaks)):
                    ra,dec = w.pixel_to_world_values(x,y)
                    detections.append(dict(**key,x=x,y=y,ra=float(ra),dec=float(dec),
                        delta_njy=f[y,x],score=z[y,x],sign='+' if z[y,x]>0 else '-'))
                forced.append(dict(**key,**center_fit(d,k,f,noise,a.partial_forced)))
                fig = Figure(figsize=(7.1,3.15),layout='constrained')
                for i,(arr,name) in enumerate([(sci,'Science'),(ref,'Reference'),(d,'Difference')]):
                    ax = fig.add_subplot(1,3,i+1,projection=w)
                    lo,hi = np.nanpercentile(arr,[.5,99.5])
                    if i==2:
                        hi = max(abs(lo),abs(hi)); lo=-hi
                    im = ax.imshow(arr,origin='lower',cmap='RdBu_r' if i==2 else 'gray',vmin=lo,vmax=hi)
                    if i==2:
                        for mask,c in [(z>0,'cyan'),(z<0,'orange')]:
                            y,x = np.where(peaks & mask)
                            ax.scatter(x,y,s=16,facecolors='none',edgecolors=c,lw=.6)
                    ax.set(xlabel='RA',ylabel='Dec' if i==0 else '', title=name)
                    for axis in ax.coords:
                        axis.set_ticks(number=3)
                        axis.set_ticklabel(size=7,exclude_overlapping=True)
                    if i: ax.coords[1].set_ticklabel_visible(False)
                    fig.colorbar(im,ax=ax,orientation='horizontal',label='nJy per pixel')
                fig.suptitle(f"{meta['band']}   MJD {epoch['mjd']:.6f}   {meta['settings']['method']}",fontsize=9)
                pdf.savefig(fig)
    status = 'NOT_REQUESTED'
    if a.crowd:
        try:
            status = compare(a.crowd,meta,forced,a.radius)
        except (KeyError,ValueError,OSError,AttributeError,TypeError) as exc:
            status = 'FAILED: '+str(exc)
    pd.DataFrame(detections,columns=['file','band','mjd','x','y','ra','dec','delta_njy','score','sign']).to_csv(out/'candidates.csv',index=False)
    t = pd.DataFrame(forced).sort_values('mjd')
    t.to_csv(out/'forced.csv',index=False)
    fig = Figure(figsize=(5,2.8),layout='constrained')
    ax = fig.subplots()
    for col,err,name,c in [('delta_njy','scatter_njy','Difference','k'),('crowd_delta_njy','crowd_err_njy','CrowdScope','#285b95')]:
        if col in t and t[col].notna().any():
            ax.errorbar(t.mjd,t[col],yerr=t[err],fmt='o' if c=='k' else 's',mfc=c if c=='k' else 'none',color=c,label=name,ms=3.8,lw=.8,capsize=1.7)
    if not t.delta_njy.notna().any():
        ax.text(.5,.88,'HOLD: no valid central DIA flux',transform=ax.transAxes,ha='center')
    elif (t.status=='PARTIAL_MASK').any():
        ax.set_title('Includes masked fits (exploratory)',fontsize=9)
    ax.axhline(0,color='0.65',lw=.6)
    if ax.get_legend_handles_labels()[0]: ax.legend(frameon=False)
    ax.set(xlabel='MJD (UTC)',ylabel='Difference flux (nJy)')
    ax.ticklabel_format(useOffset=False,axis='x')
    ax.tick_params(direction='in',top=True,right=True)
    fig.savefig(out/'lightcurve.pdf')
    return dict(settings=vars(a),crowd=status,candidates=len(detections),epochs=len(t),
                partial_mask=int((t.status=='PARTIAL_MASK').sum()),held=int((t.status=='HOLD').sum()),
                usable=int((t.status=='OK').sum()),status='EXPLORATORY' if (t.status=='OK').all() else 'PARTIAL')


def main(argv):
    p = argparse.ArgumentParser(prog='roman.py difference', description=__doc__)
    sub = p.add_subparsers(required=True,dest='stage')
    b = sub.add_parser('build',help='Level 2: register, stack and subtract')
    b.add_argument('ra',type=float)
    b.add_argument('dec',type=float)
    b.add_argument('--refs',nargs='+',type=Path,required=True)
    b.add_argument('--epochs',nargs='+',type=Path,required=True)
    b.add_argument('--size',type=int,default=129,help='Odd stamp width in pixels')
    b.add_argument('--scale',type=float,default=.11,help='Arcsec/pixel')
    b.add_argument('--fits-conversion',type=float,help='MJy/sr per DN/s, only for common-calibration FITS')
    b.add_argument('--method',choices=['sfft','zogy','cross'],required=True)
    b.add_argument('--half',type=int,default=2,help='SFFT kernel half width')
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument('--epoch-psfs',nargs='+',type=Path,help='One output-grid PSF per epoch')
    g.add_argument('--fwhm',type=float,help='Approximate science Gaussian FWHM in grid pixels')
    g = b.add_mutually_exclusive_group()
    g.add_argument('--ref-psf',type=Path,help='Effective stacked reference PSF')
    g.add_argument('--ref-fwhm',type=float,help='Approximate reference Gaussian FWHM in grid pixels')
    c = sub.add_parser('detect',help='Level 3: signed peaks, forced PSF flux and optional comparison')
    c.add_argument('--run',type=Path,required=True)
    c.add_argument('--partial-forced',action='store_true',help='Try masked center fit only; exploratory, never changes blind search')
    c.add_argument('--threshold',type=float,default=5.,help='Empirical score, not a false alarm probability')
    c.add_argument('--crowd',type=Path,help='Existing crowdscope/photometry.csv')
    c.add_argument('--radius',type=float,default=.12,help='CrowdScope association radius (arcsec)')
    atlas = sub.add_parser('atlas', help='Report from cached single-pair SFFT detections',
        description='Read detect folders and original build FITS only. No refits or transfers.')
    atlas.add_argument('--run',required=True,type=Path,help='Forward detect folder')
    atlas.add_argument('--reverse',type=Path,help='Optional reverse detect folder (swapped exposures)')
    atlas.add_argument('--build',type=Path,help='Locate moved forward build folder')
    atlas.add_argument('--reverse-build',type=Path,help='Locate moved reverse build folder')
    pair = sub.add_parser('search',help='Run both SFFT directions and report all peaks',
        description='Two local same-band exposures. Supply RA DEC for a stamp or --full-frame for tiled common WCS coverage without coordinates.')
    pair.set_defaults(build=None,reverse_build=None)
    pair.add_argument('ra',type=float,nargs='?')
    pair.add_argument('dec',type=float,nargs='?')
    pair.add_argument('--full-frame',action='store_true',help='Search the overlap; no center, radius or forced fit. See coverage.fits and tiles.csv.')
    pair.add_argument('--pair',nargs=2,type=Path,required=True,metavar=('A','B'))
    pair.add_argument('--fwhm',type=float,help='Gaussian PSF in grid pixels; exploratory default 1.5, not measured')
    pair.add_argument('--size',type=int,help='Odd width 49..1025: stamp (129) or overlapping tile (513)')
    pair.add_argument('--scale',type=float,default=.11,help='Arcsec per pixel')
    pair.add_argument('--half',type=int,default=2)
    pair.add_argument('--threshold',type=float,default=5.,help='Absolute empirical score, not sigma')
    pair.add_argument('--partial-forced',action='store_true',help='Allow diagnostic center fit; blind peaks unchanged')
    for cmd in (atlas,pair):
        cmd.add_argument('--search-radius',type=float,help='Keep peaks within this many arcsec; default full field')
        cmd.add_argument('--catalog',action='append',default=[],help='Optional static associations: NAME=Rank.csv (repeatable)')
        cmd.add_argument('--match-radius',type=float,default=.12,help='Static table radius in arcsec, default 0.12')
    for cmd in (b,c,atlas,pair): cmd.add_argument('--out',type=Path,required=True,help='New directory')
    a = p.parse_args(argv)
    if a.stage in ('atlas','search'):
        if not 0<a.match_radius<np.inf or (a.search_radius is not None and not 0<a.search_radius<np.inf):
            p.error('Invalid search or match radius')
        if a.stage=='atlas' and a.reverse_build and not a.reverse:p.error('Need --reverse')
    if a.stage=='search':
        a.fwhm_defaulted = a.fwhm is None
        if a.fwhm_defaulted: a.fwhm = 1.5
        if a.size is None: a.size = 513 if a.full_frame else 129
        if not (.8<=a.fwhm<=8 and 0<a.threshold<np.inf):p.error('Invalid FWHM or threshold')
        if a.full_frame and (a.ra is not None or a.dec is not None or a.partial_forced or a.search_radius is not None):
            p.error('--full-frame excludes RA DEC, --partial-forced and --search-radius')
    if a.stage in ('build','search'):
        if not getattr(a,'full_frame',False) and (a.ra is None or a.dec is None or not (0<=a.ra<360 and -90<=a.dec<=90)):
            p.error('Supply valid RA DEC or use search --full-frame')
        if not (.01<=a.scale<=1 and 49<=a.size<=1025 and a.size%2 and 1<=a.half<=6):
            p.error('Invalid center, pixel scale, odd size or kernel width')
    if a.stage=='build':
        if a.epoch_psfs and len(a.epoch_psfs)!=len(a.epochs): p.error('Need one PSF per epoch')
        if a.method!='sfft' and not (a.ref_psf or a.ref_fwhm): p.error('Need reference PSF or FWHM')
        if a.method=='sfft' and (a.ref_psf or a.ref_fwhm): p.error('SFFT trains its own reference kernel')
    elif a.stage=='detect' and not (0<a.threshold<np.inf and 0<a.radius<np.inf): p.error('Invalid threshold or radius')
    if a.out.exists(): p.error('Output already exists')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        out = Path(tmp)
        if a.stage in ('atlas','search'):
            from dia_atlas import report, search_pair
            try:
                if a.stage=='atlas':
                    result = report(a,out,a.run,a.reverse)
                else:
                    if a.fwhm_defaulted: print('Exploratory Gaussian FWHM: 1.5 grid pixels (not measured)')
                    if a.full_frame:
                        from dia_full import search_full
                        result = search_full(a,out)
                    else:
                        result = search_pair(a,out,subtract,detect)
            except (ValueError,KeyError,OSError) as exc:
                p.error(str(exc))
        else:
            result = (subtract if a.stage=='build' else detect)(a,out)
            if a.stage=='detect':
                import os
                result['settings']['run']=os.path.relpath(a.run.resolve(),a.out.parent.resolve())
        (out/'run.json').write_text(json.dumps(result,indent=2,default=str,allow_nan=False))
        out.rename(a.out)
    print(result['status'],a.out)
    if result['status']=='FAILED': raise SystemExit(1)
