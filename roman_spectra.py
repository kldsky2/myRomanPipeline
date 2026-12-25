"""Extract a sky-subtracted, rectified grism stamp with Specreduce.

Requires an externally calibrated dispersion axis and a local trace. No
contamination removal, trace identification or sensitivity calibration.
"""
import argparse
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.nddata import NDData, StdDevUncertainty
from astropy.table import Table
import astropy.units as u
from matplotlib.figure import Figure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path,help='Rectified FITS SCI with BUNIT and ERR; dispersion along x')
    p.add_argument('trace',type=Path,help='CSV: wavelength_um,y; one row per column, zero based')
    p.add_argument('--width',type=float,default=5.)
    p.add_argument('--optimal',action='store_true',help='Also run Horne extraction with a Gaussian spatial profile')
    p.add_argument('--out',type=Path,required=True);o=p.parse_args()
    from specreduce.tracing import ArrayTrace
    from specreduce.extract import BoxcarExtract, HorneExtract
    tr=Table.read(o.trace,format='ascii.csv');y=np.asarray(tr['y'],float);wave=np.asarray(tr['wavelength_um'],float)
    with fits.open(o.image) as h:
        data=h['SCI'].data.astype(float);err=h['ERR'].data.astype(float);unit=u.Unit(h['SCI'].header['BUNIT'])
        if data.ndim!=2 or err.shape!=data.shape or len(y)!=data.shape[1]:p.error('Incompatible shapes')
        mask=~np.isfinite(data)|~np.isfinite(err)|(err<=0)
        for k in ('DQ','DQ2','MASK'):
            if k in h:
                if h[k].shape!=data.shape:p.error('Mask shape mismatch')
                mask |= h[k].data!=0
    if (not 0<o.width<=data.shape[0] or not np.isfinite(wave+y).all() or (wave<=0).any() or
            (np.diff(wave)<=0).any() or np.any(y-o.width/2<-.5) or np.any(y+o.width/2>data.shape[0]-.5)):
        p.error('Use increasing positive wavelengths and a fully covered extraction window')
    image=NDData(data,unit=unit,mask=mask,uncertainty=StdDevUncertainty(err)); trace=ArrayTrace(image,y)
    table=Table(dict(wavelength=wave*u.um,y=y));fig=Figure(figsize=(7,5),layout='constrained');a,b=fig.subplots(2)
    a.imshow(np.ma.array(data,mask=mask),origin='lower',aspect='auto',cmap='gray');a.set(xlabel='Column',ylabel='Row')
    for sign in [-1,1]:a.plot(y+sign*o.width/2,color='orange',lw=.7)
    methods={'box':BoxcarExtract(image,trace,width=o.width,mask_treatment='propagate')}
    if o.optimal:methods['horne']=HorneExtract(image,trace)
    for key,method in methods.items():
        spec=method.spectrum;flux=spec.flux.to_value(unit).astype(float);e=(spec.uncertainty.represent_as(StdDevUncertainty).array.astype(float)
           if spec.uncertainty is not None else np.full_like(flux,np.nan))
        if key=='box':
            yy=np.arange(data.shape[0])[:,None]
            w=np.maximum(0,np.minimum(yy+.5,y+o.width/2)-np.maximum(yy-.5,y-o.width/2))
            flux[np.any((w>0)&mask,axis=0)]=np.nan
            e=np.sqrt(np.sum((np.where(mask,0,err)*w)**2,axis=0))
        elif not np.isfinite(e).any():
            table.meta['horne_uncertainty']='Unavailable in this Specreduce version'
        if spec.mask is not None:flux[spec.mask]=np.nan
        e[~np.isfinite(flux)]=np.nan
        if not np.isfinite(flux).any():raise ValueError('No usable extraction')
        table[key]=flux*unit;table[key+'_err']=e*unit;b.errorbar(wave,flux,yerr=e if np.isfinite(e).any() else None,fmt='.',ms=3,label=key)
    b.set(xlabel='Wavelength (micron)',ylabel=f'Extracted signal ({unit})');b.legend(frameon=False)
    o.out.mkdir(parents=True);table.write(o.out/'spectrum.ecsv');fig.savefig(o.out/'spectrum.pdf')


if __name__=='__main__':main()
