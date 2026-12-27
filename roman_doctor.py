"""List installed distributions, not importability or reference completeness."""
import argparse, json, sys
from importlib.metadata import version, PackageNotFoundError


def inventory():
    result = {}
    for pkg in 'numpy scipy pandas astropy photutils pyarrow matplotlib romancal roman-datamodels stcal stpipe asdf crds gwcs romanisim galsim stpsf pandeia.engine synphot astroquery'.split():
        try:
            result[pkg] = version(pkg)
        except PackageNotFoundError:
            result[pkg] = None
    return dict(python=sys.version.split()[0], packages=result, network_tested=False,
                meaning='Package metadata only; null = not found. References and imports not tested.')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(inventory(), indent=2))
