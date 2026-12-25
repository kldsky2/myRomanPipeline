"""Optional native-pixel L4 reconstruction, not the archived pipeline residual."""
from pathlib import Path
import numpy as np


def project(grid, tab, shape, x0, y0, factor):
    """Use all unflagged positive catalog PSFs whose support overlaps the image."""
    h,w=shape
    half=int(np.ceil(max(grid.data.shape[-2:])/2/min(grid.oversampling)))
    model=np.zeros(shape,dtype=float)
    keep=(tab.psf_flags==0)&(tab.psf_flux>0)&np.isfinite(tab.psf_flux)
    keep &= tab.x_psf.between(x0-half,x0+w-1+half)&tab.y_psf.between(y0-half,y0+h-1+half)
    for star in tab[keep].itertuples():
        x,y=float(star.x_psf),float(star.y_psf)
        left,right=max(0,int(x-x0)-half),min(w,int(x-x0)+half+2)
        low,high=max(0,int(y-y0)-half),min(h,int(y-y0)+half+2)
        yy,xx=np.mgrid[low:high,left:right].astype(float)
        model[low:high,left:right]+=grid.evaluate(xx+x0,yy+y0,float(star.psf_flux),x,y)
    if not keep.any() or not np.isfinite(model).all() or not np.all(np.isfinite(factor)&(factor>0)):
        raise ValueError('Invalid reconstructed scene or pixel area')
    return model/factor,int(keep.sum())


def reconstruct(path, cat, ref, out):
    import asdf
    import pyarrow.parquet as pq
    from romancal.source_catalog.psf import get_gridded_psf_model, add_jitter
    from romancal.source_catalog._wcs_utils import pixel_area_map
    from types import SimpleNamespace
    with np.load(out.parent/'crowdscope'/(path.stem+'.npz')) as z:
        h,w=z['obs'].shape
        x,y=int(z['x0']),int(z['y0'])
    tab=pq.read_table(cat,columns=['x_psf','y_psf','psf_flux','psf_flags']).to_pandas()
    with asdf.open(path) as img, asdf.open(ref,validate_checksums=True) as cal:
        im=img['roman'];ps=cal['roman']
        for k in ('detector','optical_element'):
            if ps.meta.instrument[k]!=im.meta.instrument[k]:raise ValueError('Wrong ePSF reference')
        grid=get_gridded_psf_model(SimpleNamespace(meta=ps.meta,psf=add_jitter(ps,im)))
        area=pixel_area_map(im.meta.wcs,im.data.shape)[y:y+h,x:x+w].to_value('sr')
        factor=area.astype(float)*float(im.meta.photometry.conversion_megajanskys)*1e15
        model,n=project(grid,tab,(h,w),x,y,factor)
    np.savez_compressed(out/(path.stem+'.npz'),model=model)
    return n
