"""Stable ranks within a single CrowdScope fit. Never rank a subset."""
import numpy as np


def ranked(cat):
    if not cat.source_id.is_unique or not np.isfinite(cat.distance_arcsec).all():
        raise ValueError('Ambiguous IDs or invalid angular separation')
    c=cat.sort_values(['distance_arcsec','source_id']).reset_index(drop=True).copy()
    ranks=[f'S{i:04d}' for i in range(1,len(c)+1)]
    if 'rank_id' in c and c.rank_id.tolist()!=ranks:
        raise ValueError('Stored distance ranks disagree with the full catalog')
    c['rank_id']=ranks
    c['display']=c.rank_id+' / '+c.source_id
    return c


def attach(t,c):
    lookup=c.set_index('source_id')
    t=t.copy()
    for col in ['rank_id','distance_arcsec']:
        t[col]=t.source_id.map(lookup[col])
    if (t.rank_id.isna()&t.source_id.notna()).any():raise ValueError('Unknown measurement ID')
    return t.sort_values(['distance_arcsec','source_id','band','file'],kind='stable')
