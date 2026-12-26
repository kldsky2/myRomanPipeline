"""Offline diagnostics for saved RomanISim L2 point-source scenes."""
import json
from pathlib import Path
import numpy as np
from astropy.table import Table
from astropy.stats import sigma_clipped_stats


def register(subs):
    for name in ('review', 'recovery'):
        parser = subs.add_parser(name, allow_abbrev=False, help='Offline L2 image QA' if name=='review' else 'Uncorrected finite aperture recovery',
            description='Inspect one simulated L2 point source. No new simulation. '
                        'Recovery is a finite aperture ratio, not a fitted or corrected total flux.')
        parser.set_defaults(fn=measure)
        parser.add_argument('--input', type=Path, required=True, help='Directory with simulation.asdf, planning.json and truth.ecsv')
        parser.add_argument('--out', type=Path, required=True, help='New output directory')
        parser.add_argument('--scene', type=Path, help='Input ECSV in maggies (default: INPUT/scene.ecsv)')
        parser.add_argument('--source-id', type=int, help='Required for multiple input stars')
        parser.add_argument('--sky', type=float, nargs=2, default=[25.,40.], metavar=('INNER','OUTER'), help='Sky annulus in pixels, 20 < inner < outer <= 49')


def decode(q, q2, x, y, out):
    from roman_datamodels.dqflags import pixel
    names = {int(v): k for k,v in pixel.__members__.items()}
    rows=[]
    for key,mask in [('dq',q),('dq2',q2)]:
        if mask is None:
            continue
        for j,i in zip(*np.nonzero(mask)):
            word=int(mask[j,i]); bits=word
            while bits:
                value=bits & -bits
                label=names.get(value,'UNKNOWN') if key=='dq' else 'DQ2_BIT_'+str(value.bit_length()-1)
                rows.append((int(x+i-50),int(y+j-50),key,word,value,label))
                bits-=value
    Table(rows=rows,names=['x','y','plane','word','mask','flag'],dtype=['i8','i8','U4','i8','i8','U60']).write(out/'flags.ecsv')


def measure(o):
    import roman_datamodels as rdm
    from photutils.profiles import RadialProfile,CurveOfGrowth
    P=o.input; O=o.out
    scene=o.scene or P/'scene.ecsv'
    if not (P/'simulation.asdf').is_file():raise ValueError('Missing local simulation.asdf')
    s=Table.read(scene,format='ascii.ecsv');t=Table.read(P/'truth.ecsv',format='ascii.ecsv')
    p=json.loads((P/'planning.json').read_text())
    import hashlib
    if 'scene_sha256' in p and hashlib.sha256(scene.read_bytes()).hexdigest()!=p['scene_sha256']:
        raise ValueError('Scene checksum mismatch')
    if p.get('meaning')=='Offline engineering preflight':raise ValueError('Not a simulation run')
    if p.get('level')!=2 or len(s)!=p.get('objects') or not len(s):
        raise ValueError('Expected a nonempty L2 simulation with matching scene size')
    if o.source_id is None and len(s)!=1:
        raise ValueError('Select --source-id for multi-source input; no deblending is performed')
    sid=int(s['source_id'][0]) if o.source_id is None else o.source_id
    if s['source_id'].dtype.kind not in 'iu' or t['source_id'].dtype.kind not in 'iu':
        raise ValueError('Expected integer IDs')
    if sid<0 or len(set(s['source_id']))!=len(s):
        raise ValueError('Invalid or duplicate source ID')
    s=s[s['source_id']==sid];t=t[t['source_id']==sid]
    if len(s)!=1 or len(t)!=1 or s['type'][0]!='PSF' or not 0<float(t['counts'][0])<np.inf:
        raise ValueError('Need one matched, rendered PSF source')
    inner,outer=o.sky
    if not 20<inner<outer<=49:
        raise ValueError('Use sky radii 20 < inner < outer <= 49')
    with rdm.open(str(P/'simulation.asdf')) as m:
        band=str(m.meta.instrument.optical_element);sca=str(m.meta.instrument.detector)
        args=p['arguments']
        if band!=args['band'].upper() or sca!='WFI%02d'%int(args['sca']) or m.data.ndim!=2:
            raise ValueError('Simulation and metadata disagree')
        if s[band].unit is not None or s.meta.get('flux_unit','maggies')!='maggies':
            raise ValueError('Use the saved, normalized input in maggies')
        maggies=float(s[band][0]);truth=maggies*3631e9
        if not 0<truth<np.inf:raise ValueError('Expected positive input maggies')
        x,y=map(float,m.meta.wcs.invert(float(s['ra'][0]),float(s['dec'][0])))
        tx,ty=float(t['x'][0]),float(t['y'][0]);h,w=m.data.shape
        if not (50<=x<w-51 and 50<=y<h-51 and np.hypot(x-tx,y-ty)<1):
            raise ValueError('Insufficient margin or truth/WCS mismatch')
        i,j=round(x),round(y);sl=np.s_[j-50:j+51,i-50:i+51]
        a=np.array(m.data[sl],float);e=np.array(m.err[sl],float);q=np.array(m.dq[sl],np.int64)
        q2=np.array(m.dq2[sl],np.int64) if getattr(m,'dq2',None) is not None else None
        n=ne=bad=0
        for k in range(0,h,256):
            z=slice(k,k+256)
            n+=int((~np.isfinite(m.data[z])).sum());ne+=int((~np.isfinite(m.err[z])).sum())
            bad+=int((m.dq[z]!=0).sum())
        phot=m.meta.get('photometry',{})
        conv=float(phot.get('conversion_megajanskys') or 0);area=float(phot.get('pixel_area') or 0)
    decode(q,q2,i,j,O)
    X=x-i+50;Y=y-j+50;yy,xx=np.indices(a.shape);r=np.hypot(xx-X,yy-Y)
    flags=(q!=0) if q2 is None else ((q!=0)|(q2!=0))
    invalid=~np.isfinite(a)|~np.isfinite(e)|(e<=0);good=~(flags|invalid)
    sky=good&(r>=inner)&(r<outer)
    if sky.sum()<100:raise ValueError('Insufficient background pixels')
    _,bg,sd=sigma_clipped_stats(a[sky],sigma=3,maxiters=5)
    if not np.isfinite(bg) or not 0<sd<np.inf:raise ValueError('Check sky statistics')
    net=np.where(good,a-bg,0.)
    rad=np.arange(1.,21.)
    rp=RadialProfile(net,(X,Y),np.arange(21.),mask=~good,method='exact')
    cg=CurveOfGrowth(net,(X,Y),rad,mask=~good,method='exact')
    coverage=cg.area/(np.pi*rad**2)
    counts=np.where(cg.area>0,cg.profile,np.nan)
    tab=Table([rp.radius,rp.profile,rad,counts,coverage],names=['r_mid_pix','mean_DN_s','r_outer_pix','net_sum_DN_s','valid_area_fraction'])
    tab.write(O/'radial.ecsv')
    core_bad=int((~good[45:56,45:56]).sum())
    status='HOLD' if core_bad or p.get('status')=='HOLD' else 'DIAGNOSTIC'
    report=dict(prior_status=p.get('status','LEGACY'),prior_warnings=p.get('warnings',[]),status=status,band=band,detector=sca,source_id=sid,input_nJy=truth,
                xy=[x,y],truth_xy=[tx,ty],nonfinite_sci=n,nonfinite_err=ne,nonzero_dq=bad,
                has_dq2=q2 is not None,excluded_11=core_bad,sky_median=float(bg),sky_sigma=float(sd),
                sky_radii=o.sky,scene=str(scene),seed=p.get('seed'),input=str(P),
                meaning='Simulated DN/s; uncorrected aperture sums. No deblending, no precision claim.')
    if o.task=='recovery':
        factor=conv*area*1e15
        if not (0<conv<np.inf and 0<area<1 and np.isfinite(factor)):
            raise ValueError('Invalid MJy/sr or steradian calibration; no recovery calculated')
        report.update(nJy_per_DN_s=factor,conversion_megajanskys=conv,pixel_area_sr=area)
        tab['net_nJy']=counts*factor
        tab['input_nJy']=truth
        tab['ratio_uncorrected']=counts*factor/truth if status!='HOLD' else np.full(len(tab),np.nan)
        tab['quality']=['HOLD' if status=='HOLD' else ('MASKED' if c<.999999 else 'FINITE_APERTURE') for c in coverage]
        tab.write(O/'recovery.csv',format='ascii.csv')
        print(tab[['r_outer_pix','net_nJy','ratio_uncorrected','quality']][[4,9,19]])
    draw(O,band,sca,maggies,a,e,q,flags,invalid,i,j,tx,ty,sd,bg,inner,outer,rp,cg,rad,coverage)
    (O/'qa.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(status, O/'RomanISim_QA.pdf')
    return report


def draw(O,band,sca,maggies,a,e,q,flags,invalid,i,j,tx,ty,sd,bg,inner,outer,rp,cg,rad,coverage):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import AsinhNorm,ListedColormap,BoundaryNorm
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': 0.7, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8, 'pdf.fonttype': 42, 'figure.facecolor': 'white'})
    with PdfPages(O / 'RomanISim_QA.pdf') as pdf:
        fig, ax = plt.subplots(2, 2, figsize=(7.1, 7.1), layout='constrained')
        fig.suptitle(f'RomanISim   /   {band}   /   {sca}     •     Simulated point source, AB = %.2f' % (-2.5 * np.log10(maggies)), fontsize=11)
        norm = AsinhNorm(linear_width=sd, vmin=bg - 3 * sd, vmax=max(bg + 5 * sd, np.nanmax(np.where(np.isfinite(a), a, bg)[45:56, 45:56])))

        def panel(b, z, k, title, **kw):
            sl = np.s_[50 - k:51 + k, 50 - k:51 + k]
            im = b.imshow(z[sl], origin='lower', extent=[i - k - 0.5, i + k + 0.5, j - k - 0.5, j + k + 0.5], interpolation='nearest', **kw)
            b.set(title=title, xlabel='Detector X (pixel)', ylabel='Detector Y (pixel)')
            b.ticklabel_format(useOffset=False)
            b.minorticks_on()
            return fig.colorbar(im, ax=b, shrink=0.76, pad=0.025)
        for b, k, title in [(ax[0, 0], 50, '(a)  Local field'), (ax[0, 1], 10, '(b)  Core and input position')]:
            cb = panel(b, a, k, title, norm=norm, cmap='gray_r')
            cb.set_label('SCI (DN/s)')
        ax[0, 1].plot(tx, ty, 'o', ms=15, mec='red', mfc='none', mew=0.75)
        cb = panel(ax[1, 0], e, 10, '(c)  Uncertainty', cmap='viridis')
        cb.set_label('ERR (DN/s)')
        z = np.where(invalid, 3, np.where(q & 2 != 0, 2, flags.astype(int)))
        cb = panel(ax[1, 1], z, 10, '(d)  Pixel quality', cmap=ListedColormap(['#edf1f6', '#8596ac', '#cf7229', '#202020']), norm=BoundaryNorm(np.arange(-0.5, 4), 4))
        cb.set_ticks([0, 1, 2, 3], labels=['Clear', 'Flag', 'SAT', 'Invalid'])
        pdf.savefig(fig, bbox_inches='tight', pad_inches=0.14)
        fig.savefig(O / 'field.png', dpi=300)
        plt.close(fig)
        fig, ax = plt.subplots(2, 1, figsize=(7.1, 6.1), layout='constrained')
        fig.suptitle(f'{band} simulated source   /   Fixed input position', fontsize=11)
        for b, xv, yv, lab in [(ax[0], rp.radius, rp.profile, 'Annular mean (DN/s)'), (ax[1], rad, cg.profile, 'Net aperture sum (DN/s)')]:
            b.plot(xv, yv, 'ko-', lw=0.75, ms=3.8)
            b.set(xlabel='Radius (pixel)', ylabel=lab, xlim=(0, 20.5))
            b.minorticks_on()
        ax[0].set_yscale('symlog', linthresh=sd)
        ax[0].set_yticks([0] + [10.0 ** k for k in range(int(np.ceil(np.log10(sd))), int(np.floor(np.log10(max(sd, np.nanmax(rp.profile))))) + 1)])
        ax[0].axhline(0, color='0.5', lw=0.6, ls=':')
        ax[0].set_title('(a)  Sky-subtracted profile  |  symmetric log scale')
        ax[1].set_title('(b)  Growth curve  |  no aperture correction')
        fig.supxlabel(f'Sky annulus: {inner:g}–{outer:g} pix    |    Median: %.4g DN/s    |    Minimum valid aperture area: %.1f%%' % (bg, 100 * coverage.min()), fontsize=9)
        pdf.savefig(fig, bbox_inches='tight', pad_inches=0.14)
        fig.savefig(O / 'profile.png', dpi=300)
        plt.close(fig)