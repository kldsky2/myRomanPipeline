"""Offline batch output for the shared Photutils recovery kernel."""
import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from astropy.table import Table


def mask_map(out, i, j, q, q2, invalid, radius, good):
    """One detector pixel per row, even for overlapping flags and planes."""
    y, x = np.nonzero(~good)
    distance = radius[y, x]
    second = np.zeros_like(q) if q2 is None else q2
    core = (abs(x-50) <= 5) & (abs(y-50) <= 5)
    pixels = Table(dict(x=i+x-50, y=j+y-50, distance_pix=distance,
                        dq=q[y, x], dq2=second[y, x], invalid=invalid[y, x], core_11=core))
    pixels.sort('distance_pix')
    pixels.write(out/'mask_pixels.ecsv')

    def nearest(mask):
        return float(radius[mask].min()) if mask.any() else None

    return dict(mask_pixels=len(x), nearest_mask_pix=nearest(~good),
                nearest_flag_pix=nearest((q != 0) | (second != 0)),
                nearest_invalid_pix=nearest(invalid))


def write_csv(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def aperture_rows(info, tab, reference):
    for index, aperture in enumerate(tab):
        row = dict(info)
        row.update({key: scalar(aperture[key]) for key in tab.colnames})
        row.update(delta_sky_DN_s=None, delta_net_nJy=None, predicted_delta_nJy=None)
        if reference and row['net_nJy'] is not None and reference[index]['net_nJy'] is not None:
            base = reference[index]
            delta = row['sky_median'] - base['sky_median']
            row.update(delta_sky_DN_s=delta, delta_net_nJy=row['net_nJy']-base['net_nJy'],
                       predicted_delta_nJy=-row['nJy_per_DN_s']*row['valid_area_pix2']*delta)
        yield row


def growth(out,rows):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.backends.backend_pdf import PdfPages
    d=pd.DataFrame(rows)
    if 'input_nJy' not in d:return
    good=d.dropna(subset=['input_nJy','diagnostic_ratio']).copy()
    if good.empty:return
    good['AB']=(-2.5*np.log10(good.input_nJy/3631e9)).round(3)
    good.groupby(['sky_index','AB','source_status','r_outer_pix']).diagnostic_ratio.agg(['size','median']).to_csv(out/'binned.csv')
    with mpl.rc_context({'font.family':'STIXGeneral','font.size':9,'axes.linewidth':.7,'pdf.fonttype':42,
                         'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True}), PdfPages(out/'growth.pdf') as pdf:
        for sky,group in good.groupby('sky_index'):
            fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained')
            for ax in axes:
                ax.minorticks_on();ax.axhline(1,color='.5',ls=':');ax.set_ylabel('Net / input (diagnostic)')
            for _,t in group.groupby('source_id'):
                axes[0].plot(t.r_outer_pix,t.diagnostic_ratio,lw=.7,color='k' if t.source_status.iloc[0]=='CLEAR' else '#285b95',alpha=.65)
            for r,marker in [(5,'o'),(10,'s'),(20,'^')]:
                q=group[group.r_outer_pix==r]
                axes[1].plot(q.AB,q.diagnostic_ratio,marker,ms=4,mfc='none',label=f'{r} pix')
            axes[0].set(xlabel='Radius (pixel)',title='Black: clear core; blue: flagged')
            axes[1].set(xlabel='Input AB magnitude',title=f'Sky #{sky}: no aperture correction')
            axes[1].legend(frameon=False);pdf.savefig(fig,bbox_inches='tight');fig.savefig(out/f'growth_{sky}.png',dpi=300,bbox_inches='tight');plt.close(fig)


def collect(out, ids, rings, manifest, stats, run,plot=False):
    product = manifest.get('status', 'LEGACY')
    results, rows = [], []
    failed = set()
    hold = product == 'HOLD'
    for sid in ids:
        reference = None
        for number, (inner, outer) in enumerate(rings, 1):
            folder = out/f'source_{sid}'/f'sky_{number}'
            folder.mkdir(parents=True)
            info = dict(source_id=sid, sky_index=number, inner_pix=inner, outer_pix=outer,
                        product_status=product, path=str(folder.relative_to(out)))
            try:
                report, tab = run(sid, [inner, outer], folder)
            except OSError:
                raise  # Storage failures cannot safely be treated as source failures.
            except Exception as exc:
                failed.add(sid)
                info.update(status='HOLD', source_status='FAILED', reason=f'{type(exc).__name__}: {exc}')
                (folder/'failure.json').write_text(json.dumps(info, indent=2))
                group = [dict(info, r_outer_pix=k, aperture_status='NOT_MEASURED', quality='HOLD',
                              net_nJy=None, ratio_uncorrected=None, diagnostic_ratio=None)
                         for k in range(1, 21)]
            else:
                for key in ('source_status', 'status', 'excluded_11', 'sky_median', 'sky_sigma',
                            'sky_valid_pixels', 'mask_pixels', 'nearest_mask_pix', 'nearest_flag_pix',
                            'nearest_invalid_pix', 'nJy_per_DN_s'):
                    info[key] = report[key]
                reasons = []
                if product == 'HOLD':
                    reasons.append('PRODUCT_HOLD')
                if report['excluded_11']:
                    reasons.append('EXCLUDED_CORE_PIXEL')
                info['reason'] = ';'.join(reasons)
                group = list(aperture_rows(info, tab, reference))
                if number == 1:
                    reference = group
            hold |= info['status'] == 'HOLD'
            write_csv(folder/'recovery.csv', group)
            results.append(info)
            rows.extend(group)
    summary = dict(status='HOLD' if hold else 'DIAGNOSTIC', product_status=product,
                   prior_warnings=manifest.get('warnings', []), source_count=len(ids),
                   failed_ids=sorted(failed), sky_radii=rings, row_count=len(rows),
                   nonfinite_sci=stats[0], nonfinite_err=stats[1], nonzero_dq=stats[2],
                   results=results)
    write_csv(out/'summary.csv', rows)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    if plot:growth(out,rows)
    files = sorted(path for path in out.rglob('*') if path.is_file())
    with ZipFile(out/'recovery.zip', 'x', compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(out))
    print(summary['status'], out/'summary.json', out/'recovery.zip')
    return summary