"""Offline engineering fixtures only. No survey data or network."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
from astropy.coordinates import ICRS
from astropy.modeling import models as M
import roman_archive as archive
import roman_cutout as cut
import roman_viewer as viewer


def fixtures(root):
    import asdf
    from gwcs import WCS as GWCS, coordinate_frames as cf
    sci = np.arange(31*31, dtype='f4').reshape(31, 31)
    sci[14, 15] = np.nan
    dq = np.zeros(sci.shape, dtype='u4')
    dq[15, 15] = 2**31
    mask = np.zeros_like(dq, dtype='u1')
    mask[16, 15] = 1
    w = WCS(naxis=2)
    w.wcs.crpix = [16, 16]
    w.wcs.crval = [10, -20]
    w.wcs.cdelt = [-1/3600, 1/3600]
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    h = w.to_header()
    h['BUNIT'] = 'MJy/sr'
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(sci, h, name='SCI'),
                  fits.ImageHDU(dq, name='DQ'), fits.ImageHDU(mask, name='MASK'),
                  fits.ImageHDU(np.ones_like(sci), name='ERR')]).writeto(root/'a.fits')
    model = ((M.Shift(-15) & M.Shift(-15)) | (M.Scale(1/3600) & M.Scale(1/3600)) |
             M.Pix2Sky_TAN() | M.RotateNative2Celestial(10, -20, 180))
    gw = GWCS(model, input_frame=cf.Frame2D(name='detector', unit=(u.pix, u.pix)),
              output_frame=cf.CelestialFrame(reference_frame=ICRS(), name='sky'))
    asdf.AsdfFile(dict(roman=dict(data=sci, dq=dq, mask=mask, meta=dict(wcs=gw, bunit_data='MJy/sr')))).write_to(root/'b.asdf')
    (root/'cat.csv').write_text('rank_id,source_id,ra,dec,note\nS0001,C000002,10,-20,</script>\nS0002,C000001,10.001,-20,other\n')
    (root/'phot.csv').write_text('source_id,file,band,flux_njy\nC000002,a,F158,21\nC000002,b,F158,22\n')
    (root/'targets.csv').write_text('id,ra,dec\nt1,10,-20\nt2,359.99999,0\n')
    (root/'external.csv').write_text('id,ra,dec\nx,0,0\ny,10,-20\n')
    parents = {'p':dict(band='F158', indices=dict(WFI=dict(program_id='00123', visit_id='V1',
               exposure_start_time='2024-01-01T00:00:00', detector='WFI01', region='CIRCLE ICRS 10 -20 0.01'))),
               'q':dict(band='F062', pid='99', visit='V2', mjd=59000, region='POLYGON 359 -1 1 -1 1 1 359 1')}
    files = [dict(name=k, size=42, level='2', kind='cal', parents=ids, uri=archive.coord.PREFIX+k, access='PUBLIC')
             for k, ids in [('one.asdf', ['p', 'q']), ('two.asdf', ['q'])]]
    archive.save(archive.freeze(dict(schema=1, parents=parents, files=files)), root/'inventory.json')


class Imaging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixtures(self.root)

    def test_science(self):
        r = self.root
        for name in ['a.fits', 'b.asdf']:
            out = r/(name+'.fits')
            self.assertEqual(cut.main([str(r/name), '10', '-20', '--size', '11', '--out', str(out),
                                       '--png', str(r/(name+'.png')), '--ellipse', '3', '1', '45', '--grid']), 0)
            with fits.open(out, checksum=True) as hdus:
                self.assertTrue(all(h.verify_checksum() == 1 for h in hdus))
                self.assertEqual(hdus['SCI'].header['BUNIT'], 'MJy/sr')
                self.assertEqual(hdus['DQ'].data[5, 5], 2**31)
                self.assertEqual(hdus['BADMASK'].data.sum(), 3)
                np.testing.assert_equal(hdus['SCI'].data, fits.getdata(r/'a.fits', 'SCI')[10:21, 10:21])
                self.assertLess(WCS(hdus['SCI'].header).pixel_to_world(5, 5).separation(cut.position(10, -20)).arcsec, .001)
                if name == 'a.fits':
                    self.assertTrue((hdus['ERR'].data == 1).all())

    def test_limits(self):
        path = self.root/'a.fits'
        w = WCS(fits.getheader(path, 'SCI'))
        d = cut.cutout(path, *w.pixel_to_world_values(0, 0), size=11)
        self.assertTrue(d[0].header['TRIMMED'])
        self.assertEqual(d['SCI'].shape, (6, 6))
        for args in [(11, -20, 11), (360, 0, 11), (10, -20, 0), (10, -20, 11, -1)]:
            with self.assertRaises(ValueError):
                cut.cutout(path, *args)

    def test_archive(self):
        r = self.root
        base = ['--manifest', str(r/'inventory.json'), '--targets', str(r/'targets.csv')]
        self.assertEqual(archive.main(base + ['--pid', '123', '--visit', 'V1', '--detector', 'wfi01',
            '--start', '60310', '--end', '2024-01-01', '--timeline', str(r/'time.csv'), '--footprints', str(r/'sky.reg'),
            '--catalog', str(r/'external.csv'), '--matches', str(r/'pairs.csv')]), 0)
        self.assertEqual([x['targets'] for x in viewer.rows(r/'time.csv')], ['t1'])
        self.assertIn('circle(', (r/'sky.reg').read_text())
        self.assertEqual(len(viewer.rows(r/'pairs.csv')), 2)
        self.assertEqual(archive.main(base + ['--pid', '123', '--visit', 'V2']), 1)
        self.assertEqual(archive.main(base + ['--timeline', str(r/'all.csv')]), 0)
        self.assertEqual([x['parent'] for x in viewer.rows(r/'all.csv')], ['q', 'p'])

    def test_atlas(self):
        r = self.root
        for key in ('S0001', 'C000002'):
            out = r/(key+'.html')
            d = viewer.build([r/'a.fits', r/'b.asdf'], r/'cat.csv', out, r/'phot.csv', key, 21)
            self.assertEqual(len(d['items'][d['first']]['measurements']), 2)
            self.assertEqual(out.read_text().count('</script>'), 1)
            a, b = d['frames']
            np.testing.assert_allclose(a['sky']['points'], b['sky']['points'])
            self.assertNotEqual(a['native']['url'], b['sky']['url'])
        with self.assertRaises(KeyError):
            viewer.build([r/'a.fits'], r/'cat.csv', r/'unknown.html', source='S9999')


if __name__ == '__main__':
    unittest.main()
