"""Paired blank and isolated signal-only injections; forced recovery, not blind completeness."""
import argparse
from roman_detector import offline, report
from roman_forced import conversions, settings, setup, positions, kernel, measure


def dao_trial(planes,x,y,truth,flux,a):
    """Run a blind peak finder on the same cutout with and without a source."""
    import numpy as np
    from astropy.stats import sigma_clipped_stats
    from photutils.detection import DAOStarFinder
    d,e,bad=planes; h=int(np.ceil(a.sky[1]))+1
    ix,iy=int(np.floor(x+.5)),int(np.floor(y+.5)); yy,xx=np.mgrid[-h:h+1,-h:h+1]
    win=np.s_[iy-h:iy+h+1,ix-h:ix+h+1];mask=bad[win];data=d[win].astype(float)
    _,bg,rms=sigma_clipped_stats(data,mask=mask)
    threshold=a.sigma*max(float(rms),float(np.median(e[win][~mask])))
    if not np.isfinite(threshold) or threshold<=0:raise ValueError('Invalid blank noise')
    if flux:
        ps=truth.evaluate(xx,yy,1.,x-ix,y-iy);data+=flux*ps/ps.sum()
    stars=DAOStarFinder(threshold=threshold,fwhm=a.dao_fwhm)(np.where(mask,0.,data-bg),mask=mask)
    if stars is None:return False
    cols=('x_centroid','y_centroid') if 'x_centroid' in stars.colnames else ('xcentroid','ycentroid')
    return bool(np.any(np.hypot(stars[cols[0]]-h-(x-ix),stars[cols[1]]-h-(y-iy))<=a.match_pix))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument('--flux', nargs='+', type=float, required=True, help='Positive inserted stamp sums in native pixel-sum units')
    p.add_argument('--truth', help='Independent PSF; defaults to --psf (self-test)')
    p.add_argument('--dao-fwhm',type=float,help='Also run local DAO detection with this FWHM (pix)')
    p.add_argument('--match-pix',type=float,default=1.)
    a = p.parse_args(argv)
    if a.dao_fwhm is not None and not (0<a.dao_fwhm<10 and 0<a.match_pix<a.sky[0]):p.error('Invalid DAO widths')
    offline()
    import numpy as np
    if not a.psf or not all(0 < v < np.inf for v in a.flux) or len(set(a.flux)) != len(a.flux):
        p.error('Need --psf and distinct positive fluxes')
    planes, info, model = setup(a)
    truth = kernel(a.truth, info, a.ext) if a.truth else model
    pts = positions(a.catalog, a.image)
    rows = []
    for (i, x, y),scale in zip(pts,conversions(a,info,pts)):
        blank = measure(planes, x, y, model, scale, a)
        row = dict(id=i, x=x, y=y, jy_per_unit=scale, control=blank, trials=[])
        rows.append(row)
        if blank['status'] != 'OK':
            continue
        if a.dao_fwhm:row['dao_control']=dao_trial(planes,x,y,truth,0.,a)
        for flux in a.flux:
            result = measure(planes, x, y, model, scale, a, inject=flux, truth=truth)
            trial = dict(injected=flux, measured=result)
            if result['status'] == 'OK':
                trial['recovered'] = result['psf']['above'] and not blank['psf']['above']
                for method in ('aperture', 'psf'):
                    delta = result[method]['flux']-blank[method]['flux']
                    trial[method+'_ratio'] = delta/flux
            if a.dao_fwhm:trial['dao_detected']=dao_trial(planes,x,y,truth,flux,a)
            row['trials'].append(trial)
    valid = [r for r in rows if r['control']['status'] == 'OK']
    eligible = [r for r in valid if not r['control']['psf']['above']]
    summary = []
    for j, flux in enumerate(a.flux):
        trials = [r['trials'][j] for r in eligible]
        ratios = [t['psf_ratio'] for t in trials if 'psf_ratio' in t]
        n = sum(t.get('recovered', False) for t in trials)
        summary.append(dict(injected=flux, eligible=len(trials), measured=len(ratios), recovered=n,
                            fraction=n/len(trials) if trials else None,
                            median_delta_over_input=np.median(ratios) if ratios else None))
    info.update(rows=rows, valid_controls=len(valid), controls_above=len(valid)-len(eligible),
                same_path=not a.truth or str(a.truth) == str(a.psf), summary=summary)
    if a.dao_fwhm:
        pool=[r for r in valid if not r['dao_control']]
        info['dao_blank_hits']=len(valid)-len(pool)
        info['dao_trials']=[dict(flux=f,eligible=len(pool),hits=sum(r['trials'][j]['dao_detected'] for r in pool)) for j,f in enumerate(a.flux)]
    report(a.out, info)


if __name__ == '__main__':
    main()