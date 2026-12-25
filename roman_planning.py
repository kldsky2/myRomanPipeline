"""Roman planning adapters. External support scripts must be trusted local copies."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.utils import iers
from astropy.table import Table


def support(path, filename):
    # This is an explicit code input, never a path from a manifest.
    if path.name != filename or not path.is_file():
        raise ValueError('Supply a trusted local copy of '+filename)
    spec=importlib.util.spec_from_file_location('_roman_'+path.stem,path.resolve())
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    return m


def save(fig, stem):
    if isinstance(fig,tuple):fig=fig[0]
    for ext in ('.png','.pdf'):
        fig.savefig(str(stem)+ext,bbox_inches='tight',dpi=300)


def visibility(o):
    api=support(o.module,'rtvt_standalone.py')
    if not (0<o.days<=3653 and 0<o.step<=o.days and 2<=o.days/o.step<=20000):
        raise ValueError('Expected 2 to 20000 time samples over at most ten years')
    start=Time(o.start,scale='utc'); target=SkyCoord(o.ra,o.dec,unit='deg')
    calc=api.VisibilityCalculator(target,report=False,fileout=None,interval_sampling_days=o.step,
                                  interval_start_time=start,interval_duration_days=o.days)
    calc.compute_and_display()
    data=calc.df_results.droplevel(0).copy(); times=calc.sampled_times
    if len(times)!=len(data) or data.good_angles.isna().any():raise ValueError('Incomplete visibility samples')
    sel=data.good_angles.to_numpy(bool)
    label=f'ICRS {o.ra:.6f}, {o.dec:.6f}'
    result=api.VisibilityResult(target,label,data,times,o.step)
    api.summarize_windows(result).to_csv(o.out/'windows.csv',index=False)
    table=Table(dict(utc=times.isot,visible=sel,separation_deg=api.quantity_series_to_deg(data.separation),
                     roll_deg=api.quantity_series_to_deg(data.nominal_roll)))
    table.write(o.out/'visibility.csv',format='ascii.csv')
    save(api.plot_visibility_result(result),o.out/'visibility')
    if o.all_sky:
        if o.days/o.step>730:raise ValueError('Limit all-sky sampling to 730 steps')
        grid=api.compute_all_sky_visibility_grid(grid_step_deg=10,start_time=start,duration_days=o.days,sampling_days=o.step)
        save(api.make_all_sky_mollweide(*grid),o.out/'all_sky')
        np.savez(o.out/'all_sky.npz',ra=grid[0],dec=grid[1],fraction=grid[2])
    if o.step==1:
        save(api.make_gantt_chart([dict(dates=list(times.datetime),good=sel,color='#285b95',display_label=label,
                                       is_cvz=api.check_cvz_status(data)[0])]),o.out/'gantt')
    return dict(samples=len(data),visible=int(sel.sum()),meaning='Sampled geometry, not scheduled observations')


def background(o):
    if not o.allow_network:raise ValueError('The official background helper needs remote data; opt in with --allow-network')
    if not (o.wave>0 and o.factor>1):raise ValueError('Use positive wavelength and threshold factor above one')
    api=support(o.module,'rbt.py');api.validate_reference_data()
    bg=api.background(o.ra,o.dec,o.wave,thresh=o.factor)
    t=bg.bathtub; days=np.asarray(bg.bkg_data['calendar']); values=np.asarray(t['total_thiswave'])
    if len(days)!=len(values) or not np.isfinite(values).all() or min(values)<=0:raise ValueError('Bad background series')
    keep=values<o.factor*values.min()
    Table(dict(calendar_index=days,total=values,zodi=t['zodi_thiswave'],thermal=t['thermal_thiswave'],
               nonzodi=t['nonzodi_thiswave'],low=keep)).write(o.out/'background.csv',format='ascii.csv')
    from matplotlib.figure import Figure
    fig=Figure(figsize=(7,3));ax=fig.subplots();ax.scatter(days,values,s=5,c=np.where(keep,'#285b95','0.6'))
    ax.set(xlabel='Calendar index (zero based; valid days only)',ylabel='Background (MJy/sr)');save(fig,o.out/'background')
    return dict(days=len(days),low_days=int(keep.sum()),wave_um=o.wave)


def etc(o):
    from pandeia.engine.perform_calculation import perform_calculation
    from pandeia.engine.calc_utils import build_default_calc
    c=json.loads(o.config.read_text()) if o.config else build_default_calc('roman','wfi','imaging')
    cfg=c['configuration'];ins=cfg['instrument']
    if str(ins['instrument']).lower()!='wfi' or ins['mode']!='imaging':raise ValueError('Expected a Roman WFI imaging configuration')
    if o.band:ins['filter']=o.band.lower()
    if o.mag is not None:
        if not math.isfinite(o.mag) or len(c['scene'])!=1:raise ValueError('Expected one finite AB normalization')
        c['scene'][0]['spectrum']['normalization'].update(norm_flux=o.mag,norm_fluxunit='abmag')
    if not 1<=o.nexp<=o.max_nexp<=1000 or (o.goal is not None and not 0<o.goal<np.inf):raise ValueError('Invalid exposure search range or goal')
    rows=[]
    for n in range(o.nexp,(o.max_nexp if o.goal else o.nexp)+1):
        cfg['detector']['nexp']=n
        result=perform_calculation(c);sn=float(result['scalar']['sn'])
        if not np.isfinite(sn):raise ValueError('Non-finite Pandeia S/N')
        rows.append((n,sn,json.dumps(result.get('warnings',{}),default=str)))
        if o.goal and sn>=o.goal:break
    Table(rows=rows,names=['nexp','sn','warnings']).write(o.out/'etc.csv',format='ascii.csv')
    (o.out/'config.json').write_text(json.dumps(c,indent=2,default=str))
    return dict(nexp=n,sn=sn,goal_met=None if o.goal is None else sn>=o.goal,meaning='Predicted S/N; inspect warnings before use')


def grid(o):
    # Accept a flat export of ONE configuration, not arbitrary pickled objects.
    from scipy.interpolate import interp1d
    t=Table.read(o.grid,format='ascii.csv');out=[]
    for code in sorted(set(t['filter'])):
        g=t[t['filter']==code];g.sort('magnitude');x=np.asarray(g['magnitude'],float);y=np.asarray(g['sn'],float)
        if len(g)<2 or not np.isfinite(x+y).all() or np.any(np.diff(x)<=0) or min(y)<0:
            raise ValueError('Need a unique, finite grid per filter for one configuration')
        out.append((code,o.mag,float(interp1d(x,y,bounds_error=True)(o.mag))))
    Table(rows=out,names=['filter','magnitude','sn']).write(o.out/'estimate.csv',format='ascii.csv')
    return dict(filters=len(out),meaning='Interpolation of supplied predictions, not measured depth')


def add_l2(o):
    from romanisim.image import inject_sources_into_l2
    import roman_datamodels as rdm
    cat=Table.read(o.catalog,format='ascii.ecsv')
    if not len(cat) or not 0<o.gain<np.inf or o.seed<1:raise ValueError('Invalid gain, empty catalog or invalid seed')
    with rdm.open(str(o.image)) as im:
        if type(im).__name__!='ImageModel' or im.meta.cal_step.flux!='INCOMPLETE' or im.meta.exposure.type!='WFI_IMAGE':
            raise ValueError('Expected WFI L2 before FluxStep')
        model=inject_sources_into_l2(im.copy(),cat,seed=o.seed,gain=o.gain,psftype=o.psftype)
        if model.data.shape!=im.data.shape:raise ValueError('Injection shape changed')
        model.save(str(o.out/'injected.asdf'))
    return dict(objects=len(cat),meaning='Simulated L2 addition; no blind recovery or saturation modeling')


def simulate(o):
    from romanisim import ris_make_utils as ris,image
    from romanisim.models import wcs
    import galsim
    if not 1<=o.sca<=18 or o.seed<=0 or o.ma<=0:raise ValueError('Invalid detector, seed or MA table')
    cat=Table.read(o.catalog,format='ascii.ecsv')
    metadata=ris.set_metadata(date=Time(o.date).isot,bandpass=o.band.upper(),sca=o.sca,ma_table_number=o.ma,usecrds=True)
    wcs.fill_in_parameters(metadata,SkyCoord(o.ra,o.dec,unit='deg'),boresight=False,pa_aper=0.)
    model,extras=image.simulate(metadata,cat,usecrds=True,psftype='stpsf',level=o.level,persistence=None,rng=galsim.UniformDeviate(o.seed))
    if extras.get('simcatobj') is not None:Table(extras['simcatobj']).write(o.out/'truth.ecsv')
    path=o.out/'simulation.asdf';model.save(str(path))
    if not path.is_file() or not path.stat().st_size:raise ValueError('Missing simulation product')
    return dict(level=o.level,objects=len(cat),seed=o.seed,meaning='RomanISim simulation, not an observation')


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);subs=p.add_subparsers(dest='task',required=True)
    for fn in [visibility,background,etc,grid,simulate,add_l2]:
        a=subs.add_parser(fn.__name__,allow_abbrev=False);a.set_defaults(fn=fn);a.add_argument('--out',type=Path,required=True)
        if fn in (visibility,background,simulate):
            a.add_argument('ra',type=float);a.add_argument('dec',type=float)
        if fn in (visibility,background):a.add_argument('--module',required=True,type=Path,help='Trusted official Python file. Runs its code.')
        if fn==visibility:
            a.add_argument('--all-sky',action='store_true')
            a.add_argument('--start',required=True);a.add_argument('--days',type=float,default=365);a.add_argument('--step',type=float,default=1.)
        if fn==background:
            a.add_argument('--wave',type=float,required=True);a.add_argument('--factor',type=float,default=1.1);a.add_argument('--allow-network',action='store_true')
        if fn==etc:
            a.add_argument('--band');a.add_argument('--config',type=Path);a.add_argument('--mag',type=float);a.add_argument('--nexp',type=int,default=1)
            a.add_argument('--goal',type=float);a.add_argument('--max-nexp',type=int,default=20)
        if fn==grid:
            a.add_argument('--grid',type=Path,required=True);a.add_argument('--mag',type=float,required=True)
        if fn==add_l2:
            a.add_argument('image',type=Path);a.add_argument('--catalog',required=True,type=Path)
            a.add_argument('--seed',type=int,required=True);a.add_argument('--gain',type=float,required=True)
            a.add_argument('--psftype',choices=['epsf','galsim','stpsf'],default='epsf')
        if fn==simulate:
            for k,t in [('band',str),('catalog',Path),('date',str),('ma',int),('sca',int),('seed',int)]:a.add_argument('--'+k,type=t,required=True)
            a.add_argument('--level',type=int,choices=[1,2],default=2)
    o=p.parse_args();iers.conf.auto_download=False
    if hasattr(o,'ra') and not(0<=o.ra<360 and -90<=o.dec<=90):p.error('Invalid ICRS degrees')
    if getattr(o,'mag',None) is not None and not math.isfinite(o.mag):p.error('Magnitude must be finite')
    for key in ('grid','image','catalog','config','module'):
        if getattr(o,key,None) and not getattr(o,key).is_file():p.error('Need a local file: '+key)
    if o.task=='background' and not o.allow_network:p.error('Remote background requires --allow-network')
    if o.task!='background':
        from roman_detector import offline
        offline()
    o.out.mkdir(parents=True,exist_ok=False);result=o.fn(o)
    result['arguments']={k:str(v) for k,v in vars(o).items() if k!='fn'}
    if hasattr(o,'module'):result['support_sha256']=hashlib.sha256(o.module.read_bytes()).hexdigest()
    (o.out/'planning.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(o.out/'planning.json')


if __name__=='__main__':
    try:main()
    except (ImportError,ValueError,KeyError,OSError,AttributeError) as e:sys.exit('Planning failed: '+str(e))
