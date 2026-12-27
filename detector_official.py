"""Offline RomanCal entry points. Never emulate a missing official step."""
import os
from pathlib import Path
import numpy as np
from detector_diagnostics import details, paired, samples, decode


def save(folder,name,data):
    with (folder/(name+'.npy')).open('xb') as f:
        np.save(f,data,allow_pickle=False)


def maps(folder,r,ref,initial,base,clock,pixels):
    dq = r.groupdq
    n,h,w = dq.shape
    first = np.full((h,w),-1,np.int32)
    count = np.zeros((h,w),np.int32)
    usable = count.copy()
    pd_ok = (r.pixeldq==0)&(r.pixeldq2==0)
    check = np.isfinite(ref.data)&((ref.dq & (1<<21))==0)
    rows = []
    for i,q in enumerate(dq):
        sat = (q&2)!=0
        new = sat & (first<0)
        first[new] = i
        valid = (q==0)&pd_ok&np.isfinite(r.data[i])
        count += ~sat
        usable += valid
        flags = dict(sat=sat, direct=check&(r.data[i]>=ref.data), valid=valid,
                     new_dnu_nonfloor=((q&1)!=0)&((initial[i]&1)==0)&((q&64)==0),
                     grow_sat_added=sat&((base[i]&2)==0),grow_dnu_added=((q&1)!=0)&((base[i]&1)==0))
        if folder.name=='grow_0':
            # The absence of a direct crossing is not proof of physical onset.
            flags['indirect_sat_candidate'] = new & ~flags['direct'] & ((initial[i]&2)==0)
        for name,mask in flags.items():
            save(folder,f'{name}_{i:03}',mask)
        rows.append(dict(index=i,first=int(new.sum()),read_span_s=clock['groups'][i]['read_span_s'] if clock['groups'] else None,
                         **{k:int(v.sum()) for k,v in flags.items()}))
    for name,data in dict(first=first,unsaturated=count,valid_count=usable,groupdq=dq,pixeldq=r.pixeldq,pixeldq2=r.pixeldq2).items():
        save(folder,name,data)
    if folder.name!='grow_0':
        for k,data in [('unsaturated',count),('valid_count',usable)]:
            save(folder,k+'_delta',data-np.load(folder.parent/'grow_0'/(k+'.npy'),mmap_mode='r'))
    return dict(planes=rows,samples=samples(r,pixels,clock,ref.data),
                unsaturated_hist=np.bincount(count.ravel(),minlength=n+1).tolist(),
                valid_hist=np.bincount(usable.ravel(),minlength=n+1).tolist())


def saturation(path,args,inventory,report,local):
    import roman_datamodels as rdm
    from romancal.dq_init import DQInitStep
    from romancal.dq_init.dq_initialization import do_dqinit
    from romancal.saturation import SaturationStep
    from romancal.saturation.saturation import flag_saturation
    dest = Path(args.out)
    opts = SaturationStep()
    expand = DQInitStep().expand_gw_flagging
    backup = opts.backup if args.backup is None else args.backup
    grows = list(dict.fromkeys([0,opts.n_pix_grow_sat]+(args.grow or [])))
    from importlib.metadata import version
    info = dict(input=str(path),fixture=args.fixture,mode='saturation',stcal=version('stcal'),expand_gw_flagging=expand,
                defaults=dict(n_pix_grow_sat=opts.n_pix_grow_sat,backup=opts.backup),runs=[])
    with rdm.open(str(path)) as m:
        if type(m).__name__!='ScienceRawModel' or m.meta.exposure.type!='WFI_IMAGE':
            raise ValueError('Expected WFI imaging ScienceRawModel')
        if args.l2:
            info['pair'] = paired(m,args,inventory)
        refs = info.get('pair',{}).get('audit',{}).get('references',{})
        paths = {}
        for k,v in [('mask',args.mask_ref),('saturation',args.sat_ref)]:
            name = v or refs.get(k,{}).get('local')
            if not name:
                raise ValueError('Missing local '+k+' reference')
            paths[k] = str(local(name))
        info['references'] = paths
        pixels = args.pixel or [[0,0]]
        info['raw_stored_DN'] = details(m,pixels)
        clock = info['raw_stored_DN']['timing']
        if clock['status']=='HOLD':
            raise ValueError('Invalid read pattern for official saturation')
        shape = m.data.shape[1:]
        detector = m.meta.instrument.detector
        def verify(ref,kind):
            if (type(ref).__name__!=kind+'RefModel' or ref.meta.instrument.detector!=detector
                    or ref.dq.shape!=shape or (kind=='Saturation' and ref.data.shape!=shape)):
                raise ValueError(kind+' reference mismatch')
        with rdm.open(paths['mask']) as mask:
            verify(mask,'Mask')
            r = do_dqinit(m,mask=mask,expand_gw_flagging=expand)
    info['dq_init'] = str(r.meta.cal_step.dq_init)
    if info['dq_init']!='COMPLETE':
        raise ValueError('DQInit not complete')
    with r, rdm.open(paths['saturation']) as ref:
        verify(ref,'Saturation')
        info['dq_init_DN'] = samples(r,pixels,clock,ref.data)
        for row,(x,y) in zip(info['dq_init_DN'],pixels):
            row['reference_dq'] = dict(value=int(ref.dq[y,x]),names=decode(ref.dq[y,x]))
        dest.mkdir()
        initial = {k:r[k].copy() for k in ('groupdq','pixeldq','pixeldq2')}
        for k,v in initial.items():
            save(dest,'init_'+k,v)
        save(dest,'threshold_DN',ref.data)
        save(dest,'reference_dq',ref.dq)
        if 'dq_init' in (args.save_steps or []):
            r.save(str(dest/'dq_init.asdf'))
        status = r.meta.cal_step.saturation
        base = None
        for grow in grows:
            folder = dest/f'grow_{grow}'
            folder.mkdir()
            for k,v in initial.items():
                r[k][:] = v
            r.meta.cal_step.saturation = status
            flag_saturation(r,ref,n_pix_grow_sat=grow,backup=backup)
            if r.meta.cal_step.saturation!='COMPLETE':
                raise ValueError('Saturation did not complete')
            if grow==0:
                base = r.groupdq.copy()
            row = maps(folder,r,ref,initial['groupdq'],base,clock,pixels)
            row.update(n_pix_grow_sat=grow,backup=backup,status=str(r.meta.cal_step.saturation),folder=folder.name)
            info['runs'].append(row)
            if 'saturation' in (args.save_steps or []):
                r.save(str(folder/'saturation.asdf'))
    if args.pdf:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_pdf import PdfPages
        with Path(args.pdf).open('xb') as fp, PdfPages(fp) as pdf:
            for raw,corr in zip(info['raw_stored_DN']['samples'],info['dq_init_DN']):
                fig = Figure(figsize=(7,4),layout='constrained')
                ax = fig.subplots()
                axis=[g['mean_s'] for g in clock['groups']] or range(len(raw['values']))
                ax.plot(axis,raw['values'],'o--',label='Stored L1')
                ax.plot(axis,corr['values'],'s-',label='DQInit')
                if corr['threshold'] is not None:
                    ax.axhline(corr['threshold'],color='red',ls=':',label='Reference threshold (DQInit scale)')
                ax.set(title=f"Pixel {raw['pixel']} / reference DQ {corr['reference_dq']['value']}",xlabel='Mean read time (s)' if clock['groups'] else 'Resultant index',ylabel='Signal (DN)')
                ax.legend();pdf.savefig(fig)
            for run in info['runs']:
                folder = dest/run['folder']
                fig = Figure(figsize=(7.1,6.4),layout='constrained')
                axes = fig.subplots(2,2).flat
                for ax,key,label in zip(axes,['first','unsaturated','valid_count','threshold_DN'],
                        ['First flagged group (-1: none)','Groups without SAT','Strict valid groups','Threshold (DN)']):
                    z=np.load((dest if key=='threshold_DN' else folder)/(key+'.npy'),mmap_mode='r')
                    u,v=pixels[0]; left=max(0,u-25); bottom=max(0,v-25)
                    window=z[bottom:v+26,left:u+26]
                    im=ax.imshow(window,origin='lower',interpolation='nearest',extent=[left-.5,left+window.shape[1]-.5,bottom-.5,bottom+window.shape[0]-.5])
                    ax.set(title=label,xlabel='Detector X (pixel)',ylabel='Detector Y (pixel)')
                    ax.ticklabel_format(useOffset=False);fig.colorbar(im,ax=ax,shrink=.78)
                fig.suptitle('Saturation diagnostics: grow %d, backup %d'%(run['n_pix_grow_sat'],backup))
                pdf.savefig(fig)
    report(dest/'audit.json',info)


def config(args,local):
    steps = {'source_catalog':{'skip':not args.full},'tweakreg':{'skip':not args.full}}
    if args.full:
        if not args.abs_refcat:
            raise ValueError('HOLD: --full needs --abs-refcat LOCAL_FILE; remote access not authorized')
        steps['tweakreg'].update(abs_refcat=str(local(args.abs_refcat)),save_abs_catalog=False)
    for name in args.save_steps or []:
        steps.setdefault(name,{})['save_results'] = True
    if args.grow:
        steps.setdefault('saturation',{})['n_pix_grow_sat'] = args.grow[0]
    if args.backup is not None:
        steps.setdefault('saturation',{})['backup'] = args.backup
    return steps


def pipeline(path,args,inventory,report,local):
    import roman_datamodels as rdm
    from romancal.pipeline import ExposurePipeline
    dest = Path(args.out).absolute()
    log = dict(input=str(path),fixture=args.fixture,profile='full' if args.full else 'core',requested={},offline=True)
    here = Path.cwd()
    with rdm.open(str(path)) as m:
        if type(m).__name__!='ScienceRawModel' or m.meta.exposure.type!='WFI_IMAGE':
            raise ValueError('Expected WFI imaging ScienceRawModel')
        if args.l2:
            log['pair'] = paired(m,args,inventory)
            audit = log['pair']['audit']
            if audit['context']!=args.context:
                raise ValueError('Archive context mismatch')
            for k,v in audit['references'].items():
                if k in ('mask','saturation','linearity','dark','gain','readnoise','distortion','photom','flat') and v['recorded'].endswith('.asdf') and not v['local']:
                    raise ValueError('Missing cached '+k)
        if args.full:
            from roman_gaia import prepare, check_reference, fit_info, digest
            if args.gaia_release:
                dest.mkdir()
                gaia = prepare(log['pair']['path'],args.gaia_cache,args.gaia_release,dest/'gaia',
                               backend=args.gaia_backend or 'tap',pin=args.gaia_pin,clean=args.gaia_clean,max_ruwe=args.gaia_max_ruwe,
                               holdout=.2 if args.gaia_holdout is None else args.gaia_holdout)
                if gaia['status']!='READY':
                    raise ValueError('Too few Gaia stars; inspect gaia/gaia.json')
                log['gaia'] = gaia
                args.abs_refcat = dest/'gaia'/'reference.ecsv'
            log['reference'] = check_reference(args.abs_refcat)
            if log['reference']['epoch_utc']:
                from astropy.time import Time
                if abs((Time(log['reference']['epoch_utc'])-m.meta.exposure.start_time).sec) > 1:
                    raise ValueError('Reference and exposure epochs differ')
        steps = config(args,local)
        log['requested'] = steps
        if not args.gaia_release:
            dest.mkdir()
        try:
            os.chdir(dest)
            res = ExposurePipeline.call(m,output_dir=str(dest),save_results=False,steps=steps)
            image,*extra = res if isinstance(res,(tuple,list)) else [res]
            if type(image).__name__!='ImageModel':
                raise ValueError('Expected ImageModel')
            if args.full:
                log['fit'] = fit_info(image)
            log['returned_steps'] = dict(image.meta.cal_step.items())
            if image.meta.cal_step.ramp_fit!='COMPLETE':
                raise ValueError('Ramp fitting not complete')
            image.save(str(dest/'local_cal.asdf'))
            for obj,name in zip(extra,['local_cat.parquet','local_segm.asdf']):
                if obj is not None:
                    obj.save(str(dest/name))
            with rdm.open(str(dest/'local_cal.asdf')) as check:
                audit = log['audit'] = inventory(check.meta,os.environ['CRDS_PATH'],args.context)
                log['shape'] = list(check.data.shape)
                if audit['context']!=args.context or check.data.ndim!=2:
                    raise ValueError('Output context or shape mismatch')
                log['status'] = 'RETURNED'
                if args.full and (dest/'local_cat.parquet').is_file():
                    log['catalog_sha256'] = digest(dest/'local_cat.parquet')
                    log['image_sha256'] = digest(dest/'local_cal.asdf')
                    if 'FAILED' in str(log['fit'].get('status','')).upper():
                        log['status'] = 'PARTIAL'
                if args.full and (any(audit['steps'].get(k)!='COMPLETE' for k in ('source_catalog','tweakreg')) or not (dest/'local_cat.parquet').is_file()):
                    log['status'] = 'PARTIAL'
        except BaseException as exc:
            log.update(status='FAILED',error=str(exc))
            raise
        finally:
            os.chdir(here)
            log['outputs'] = sorted(p.name for p in dest.iterdir())
            report(dest/'audit.json',log)
            if log.get('status')=='RETURNED' and log.get('gaia',{}).get('held_out'):
                print('Next: roman.py gaia evaluate --run', repr(str(dest.resolve())), '--out NEW_DIRECTORY (validation.json, left.ecsv, left_holdout.ecsv)')
    if log['status']=='PARTIAL':
        raise RuntimeError('Full chain incomplete; inspect audit.json')