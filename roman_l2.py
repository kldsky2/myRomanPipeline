"""Roman WFI L2 forced-aperture screening at ICRS coordinates."""
import argparse, csv, hashlib, json, logging, os, re, sys, warnings
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
NAME = re.compile(r'r[0-9]{19}_[0-9]{4}_(wfi(?:0[1-9]|1[0-8]))_(f062|f087|f106|f129|f146|f158|f184|f213)_cal\.asdf')
HALF, AP, IN, OUT = 24, 3, 8, 14
class Reject(Exception): pass

def require(ok, why):
    if not ok: raise Reject(why)

def units(dm, row):
    from astropy import units as u
    m = dm.meta
    step = str(m.cal_step.get('flux'))
    row['flux_step'] = step
    expected = {'INCOMPLETE':u.DN/u.s, 'COMPLETE':u.MJy/u.sr}.get(step)
    require(expected is not None, 'ambiguous_flux_step')
    labels = [str(v) for v in (m.get('bunit_data'), m.get('bunit_err'), getattr(dm.data,'unit',None), getattr(dm.err,'unit',None)) if v is not None]
    row['explicit_units'] = '|'.join(labels)
    require(all(u.Unit(v)==expected for v in labels), 'unit_conflict')
    row.update(unit=str(expected), unit_basis='L2+flux_step'+('+labels' if labels else '_inferred'))

def frame(dm, row, dest, ra, dec):
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.stats import sigma_clip, mad_std
    from roman_datamodels.dqflags import pixel
    m = dm.meta
    ins, exp = m.instrument, m.exposure
    row.update(filename=str(m.filename), detector=str(ins.detector), band=str(ins.optical_element),
               level=str(m.product_type), mode=str(exp.type), pipeline=str(m.calibration_software_version),
               start=str(exp.start_time), seconds=float(exp.effective_exposure_time),
               problem=str(exp.get('data_problem')), engineering=str(exp.get('engineering_quality')),
               crds=str(m.ref_file.get('crds',{}).get('context')), model=type(dm).__name__)
    require(row['filename']==row['requested'] and row['level'].lower()=='l2' and
            row['model']==m.model_type=='ImageModel' and ins.name=='WFI' and exp.type=='WFI_IMAGE' and
            NAME.fullmatch(row['requested']).groups()==(ins.detector.lower(),ins.optical_element.lower()), 'identity_mismatch')
    require(np.isfinite(row['seconds']) and row['seconds']>0, 'invalid_exposure')
    units(dm,row)
    planes = {'data':dm.data,'err':dm.err,'dq':dm.dq}
    if getattr(dm,'dq2',None) is not None: planes['dq2']=dm.dq2
    row['dq2_present']='dq2' in planes
    ny,nx=dm.data.shape
    row.update(nx=nx,ny=ny)
    require(all(a.shape==(ny,nx) and a.dtype.kind==('u' if k.startswith('dq') else 'f') for k,a in planes.items()),'invalid_planes')
    w=m.wcs
    x,y=map(float,w.invert(ra,dec))
    require(np.isfinite([x,y]).all() and 0<=x<=nx-1 and 0<=y<=ny-1,'outside_or_invalid_wcs')
    i,j=round(x),round(y)
    sky=SkyCoord(*w(x,y),unit='deg')
    dx,dy=w.invert(*w(i,j))
    row.update(x=x,y=y,i=i,j=j,ra_back=sky.ra.deg,dec_back=sky.dec.deg,
               residual_as=float(sky.separation(SkyCoord(ra,dec,unit='deg')).arcsec),
               residual_px=float(np.hypot(dx-i,dy-j)),edge_px=min(x,y,nx-1-x,ny-1-y))
    require(row['residual_as']<0.01 and row['residual_px']<0.05,'wcs_roundtrip')
    x0,y0=max(i-HALF,0),max(j-HALF,0)
    sl=np.s_[y0:j+HALF+1,x0:i+HALF+1]
    cut={k:np.array(v[sl],copy=True) for k,v in planes.items()}
    d,e,q=cut['data'].astype(float),cut['err'].astype(float),cut['dq']
    sat=(q & int(pixel.SATURATED.value))!=0
    dnu=(q & int(pixel.DO_NOT_USE.value))!=0
    errbad=~np.isfinite(e)|(e<=0)
    bad2=cut['dq2']!=0 if 'dq2' in cut else np.zeros_like(sat)
    good=np.isfinite(d)&~errbad&(q==0)&~bad2
    yy,xx=np.indices(d.shape); xx+=x0; yy+=y0
    r=np.hypot(xx-x,yy-y); src=r<=AP; ann=(r>=IN)&(r<OUT); guard=(r>AP)&(r<IN)
    np.savez(dest.with_suffix('.npz'),**cut,valid=good,x0=x0,y0=y0)
    row.update(x0=x0,y0=y0,**{'center_'+k:a[j-y0,i-x0].item() for k,a in cut.items()})
    for key,mask in [('src',src),('sky',ann),('guard',guard)]:
        for tag,v in dict(n=True,valid=good,dq=q!=0,dq2=bad2,sat=sat,dnu=dnu,errbad=errbad,nonfinite=~np.isfinite(d)).items():
            row[key+'_'+tag]=int(np.sum(mask&v)) if tag!='dq2' or 'dq2' in cut else None
    flags=[]
    steps=('assign_wcs','dq_init','saturation','ramp_fit','linearity','flat_field','dark')
    row['steps']=';'.join(k+':'+str(m.cal_step.get(k)) for k in steps)
    if any(m.cal_step.get(k)!='COMPLETE' for k in steps): flags.append('cal_steps')
    if (row['engineering']!='OK' or 'data_problem' not in exp or exp.get('data_problem') is not None
            or exp.get('truncated')!=False): flags.append('quality_unknown_or_bad')
    if row['edge_px']<OUT+1: flags.append('edge')
    if not good[src].all(): flags.append('source_mask')
    if sat[src|guard].any(): flags.append('saturation')
    if good[guard].mean()<.9: flags.append('guard_mask')
    keep=ann&good
    if keep.any(): keep[keep]=~np.ma.getmaskarray(sigma_clip(d[keep],sigma=3,maxiters=5,stdfunc='mad_std'))
    n=int(keep.sum()); row['sky_used']=n
    if n<300 or n<.8*ann.sum(): flags.append('sky_coverage')
    bg=None
    if n:
        bg=float(np.median(d[keep])); scatter=float(mad_std(d[keep])); noise=max(scatter,float(np.median(e[keep])))
        row.update(sky_median=bg,sky_mad_sigma=scatter,sky_noise=noise)
        med=[]
        for side in [xx>x,xx<=x]:
            for half in [yy>y,yy<=y]:
                z=d[keep&side&half]
                if len(z)>=40: med.append(float(np.median(z)))
        row['sky_span']=float(np.ptp(med)) if len(med)==4 else None
        if len(med)!=4 or row['sky_span']>noise or scatter<=0: flags.append('sky_structure')
        if (guard&good).any():
            row['guard_peak']=float(d[guard&good].max())
            if row['guard_peak']>bg+5*noise: flags.append('neighbor_or_wings')
        if (src&good).any():
            peak=np.unravel_index(np.argmax(np.where(src&good,d,-np.inf)),d.shape)
            row.update(source_peak=float(d[peak]),peak_offset=float(r[peak]))
            if d[peak]>bg+5*noise and r[peak]>1.5: flags.append('offset_peak')
        if not flags:
            ns=int(src.sum()); val=float(np.sum(d[src]-bg))
            sig=float(np.sqrt(np.sum(e[src]**2)+np.pi/2*(ns*noise)**2/n))
            require(np.isfinite([val,sig]).all() and sig>0,'invalid_sum')
            row.update(ap_sum=val,ap_sigma=sig,ap_unit=row['unit']+' (pixel sum)')
    row.update(status='HOLD' if flags else 'PASS',reason=';'.join(flags))
    plot(dest,row,d,good,sat,r,bg)

def plot(dest,row,d,good,sat,r,bg):
    import numpy as np
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    plt.rcParams.update({'font.size':8,'font.family':'serif','axes.linewidth':.7,'pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
    fig,axs=plt.subplots(1,3,figsize=(10.6,3.65),layout='constrained')
    a,b,c=axs
    finite=d[np.isfinite(d)]
    lo,hi=np.percentile(finite,[1,99.5]) if finite.size else (0,1)
    im=a.imshow(d,origin='lower',cmap='magma',vmin=lo,vmax=hi,interpolation='nearest')
    fig.colorbar(im,ax=a,orientation='horizontal',pad=.06,shrink=.83,label=row['unit'])
    b.imshow(np.where(sat,2,~good+0),origin='lower',cmap=ListedColormap(['#f1f2ed','#414b62','#d64932']),vmin=0,vmax=2,interpolation='nearest')
    for ax,title in [(a,'(a) Native image'),(b,'(b) Mask: rejected (navy), saturated (red)')]:
        for rad in (AP,IN,OUT): ax.add_patch(plt.Circle((row['x']-row['x0'],row['y']-row['y0']),rad,fill=False,color='#10bfc3',lw=.85,ls='-' if rad==AP else '--'))
        ax.set(title=title,xlabel='Cutout x (pixel)',ylabel='Cutout y (pixel)')
    for k in range(OUT+3):
        z=d[good&(r>=k)&(r<k+1)]
        if z.size:
            l,v,h=np.percentile(z,[16,50,84]); c.errorbar(k+.5,v,yerr=[[v-l],[h-v]],fmt='o',ms=3,color='#27446a',lw=.8)
    c.axvspan(IN,OUT,color='#10bfc3',alpha=.15); c.axvline(AP,ls=':',color='.4')
    if bg is not None: c.axhline(bg,ls='--',color='#c14c2d')
    c.set(title='(c) Valid pixels: median and 16–84%',xlabel='Radius (pixel)',ylabel=row['unit'],xlim=(0,OUT+3)); c.set_box_aspect(1)
    fig.suptitle(row['filename']+'   |   '+row['status'],fontsize=10)
    for ext in ['.png','.pdf']: fig.savefig(dest.with_suffix(ext),dpi=300)
    plt.close(fig)

def select_inputs(stage, description):
    """Shared coordinate CLI; keep science dependencies out of help and plans."""
    entry = 'roman_l2.py' if stage == 'l2' else 'official_core.py'
    note = ('Read frames.csv and run.json. HOLD is not a flux measurement.' if stage == 'l2'
            else 'Requires romancal for processing. Writes one FITS file per filter with WEIGHT and NEXP.')
    examples = f"""{note}
Examples (replace ./input with your L2 directory):
  python {entry} 177.00003001549 -62.20691022592 --local ./input --plan
  python {entry} 177.00003001549 -62.20691022592 --local ./input --filters F158 --out ./{stage}_run
"""
    p = argparse.ArgumentParser(description=description, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=examples)
    from roman_coord import coordinate_float
    legacy = stage == 'l2'
    for key in ('ra', 'dec'):
        p.add_argument(key, type=coordinate_float, nargs='?' if legacy else None, help='ICRS right ascension in degrees [0, 360)' if key == 'ra' else 'ICRS declination in degrees [-90, 90]')
        if legacy:
            p.add_argument('--'+key, dest='old_'+key, type=coordinate_float, metavar=key.upper(), help='Legacy coordinate option; supply both --ra and --dec')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--local', nargs='+', metavar='PATH', help='Local files or directories instead of MAST')
    if legacy:
        group.add_argument('--mast', nargs='+', metavar='FILENAME', help='Exact MAST L2 names')
    p.add_argument('--filters', nargs='+', type=str.upper, metavar='FILTER', help='Space-separated filters, e.g. F106 F158')
    p.add_argument('--out', type=Path, metavar='DIR', help='New output directory; defaults to a coordinate-based name')
    p.add_argument('--plan', action='store_true', help='List selected inputs only')
    a = p.parse_args()
    old = legacy and (a.old_ra is not None or a.old_dec is not None)
    if old:
        if a.ra is not None or a.dec is not None:
            p.error('Use positional coordinates or --ra and --dec, not both')
        a.ra, a.dec = a.old_ra, a.old_dec
    if a.ra is None or a.dec is None or not (0 <= a.ra < 360 and -90 <= a.dec <= 90):
        p.error('Invalid ICRS degrees: require 0 <= ra < 360 and -90 <= dec <= 90')
    inputs = getattr(a, 'mast', None)
    # Legacy explicit file lists record missing files as individual ERROR rows.
    if old and a.local and not any(Path(s).is_dir() for s in a.local):
        inputs = [str(Path(s).absolute()) for s in a.local]
    if inputs is None:
        import roman_coord as coord
        from contextlib import redirect_stdout
        try:
            # Keep resolver progress separate from the machine-readable list.
            with redirect_stdout(sys.stderr):
                inputs = coord.resolve(a.ra, a.dec, local=a.local, filters=a.filters, level=2)
        except ValueError as exc:
            p.error(str(exc))
        except OSError as exc:
            p.error(str(exc) if a.local else type(exc).__name__)
    if inputs and Path(inputs[0]).is_absolute(): a.local = inputs
    selected, seen = [], set()
    for s in inputs:
        name = Path(s).name if a.local else s
        match = NAME.fullmatch(name)
        if not match or name in seen or (a.local and not Path(s).is_absolute()):
            p.error('Expected unique exact WFI imaging cal.asdf names')
        seen.add(name)
        band = match[2].upper()
        if not a.filters or band in a.filters:
            selected.append((band, s, name))
    if not selected:
        p.exit(1, 'No matching L2 coverage at these coordinates.\n')
    if a.plan:
        for band, path, _ in sorted(selected, key=lambda item: item[0]):
            print(band, path)
        p.exit()
    if a.out is None:
        import roman_coord as coord
        a.out = coord.output(a.ra, a.dec, stage)
    return a, selected


def archive_product(name, stack):
    from astroquery.mast import MastMissions
    missions = MastMissions(mission='roman')
    require(callable(getattr(missions, 'get_product', None)), 'MastMissions.get_product unavailable')
    src = missions.get_product(name)
    stack.callback(src.close)
    return src


def main():
    a, selected = select_inputs('l2', __doc__)
    import numpy as np
    root=a.out; root.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR',str(root.resolve()/'.mpl'))
    versions={}
    for pkg in ('numpy','astropy','matplotlib','asdf','roman_datamodels','rad','gwcs','astroquery'):
        try: versions[pkg]=version(pkg)
        except PackageNotFoundError: versions[pkg]=None
    rows=[]; run=dict(argv=sys.argv,utc=datetime.now(timezone.utc).isoformat(),python=sys.version,versions=versions,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),radii=[AP,IN,OUT],mode='local' if a.local else 'mast',frames=rows)
    if not a.local: logging.disable(logging.CRITICAL)
    for idx,(_,s,name) in enumerate(selected,1):
        row=dict(requested=name,ra=a.ra,dec=a.dec,stem=f'{idx:04d}',ap_sum=None,ap_sigma=None); rows.append(row)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                with ExitStack() as stack:
                    if a.local:
                        src=Path(s).resolve(strict=True); row['bytes']=src.stat().st_size
                    else:
                        src=archive_product(name, stack)
                    import roman_datamodels as rdm
                    dm=rdm.open(src); stack.callback(dm.close)
                    frame(dm,row,root/row['stem'],a.ra,a.dec)
            except Exception as exc:
                row.update(status='ERROR',reason=str(exc) if isinstance(exc,Reject) or a.local else type(exc).__name__,ap_sum=None,ap_sigma=None)
            row['warnings']=' | '.join(dict.fromkeys(w.category.__name__+(':'+str(w.message)[:240] if a.local else '') for w in caught))
        print(name,row['status'],row['reason'],row['warnings'],flush=True)
    for row in rows:
        for k,v in row.items():
            if isinstance(v,float) and not np.isfinite(v): row[k]=None
    (root/'run.json').write_text(json.dumps(run,indent=2,allow_nan=False,ensure_ascii=False))
    with (root/'frames.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)
    return int(any(row['status']=='ERROR' for row in rows))

if __name__=='__main__': sys.exit(main())