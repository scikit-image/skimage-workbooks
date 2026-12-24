"""Download the lines of PROPACK that on_propack_port.md quotes.

Usage: python port_sources.py port_sources.json

The Fortran lines come from the last version that SciPy used. The C lines come
from four commits of the pull request that changed PROPACK to C.
"""
import functools
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

RAW = 'https://raw.githubusercontent.com/scipy/'
FORTRAN = 'PROPACK/8a6b20767d74fe560d616d51e83e35b01bce6861/'
# The first commit of that repository: PROPACK 2.1, of April 2005.
FORTRAN_2005 = 'PROPACK/8cee9afd7634d379359fc454169e3c4d28e95384/'
SRC = 'scipy/sparse/linalg/_propack/PROPACK/src/'
FOLDERS = {'s': 'single', 'd': 'double', 'c': 'complex8', 'z': 'complex16'}

# Name: (file, pattern); the first match counts. `X` is the letter for the precision.
FORTRAN_LINES = {
    'set_mu call, mu': ('Xlanbpro.F', r'call [sd]set_mu\(k0,\w+\(imu\)'),
    'set_mu call, nu': ('Xlanbpro.F', r'call [sd]set_mu\(k0,\w+\(inu\)'),
    'list, start': ('Xlanbpro.F', r'iwork\(iidx\) = 1$'),
    'list, end': ('Xlanbpro.F', r'iwork\(iidx\+1\) = k0'),
    'list, marker': ('Xlanbpro.F', r'iwork\(iidx\+2\) = k0\+1'),
    'set_mu loop': ('Xlanbpro.F', r'do while\(index\(i\)\.le\.k'),
    'mgs loop': ('Xmgs.risc.F', r'do while\(p\.le\.k'),
    'cgs loop': ('Xreorth.F', r'do while\(index\(i\)\.le\.k'),
    'reorth call': ('Xlanbpro.F', r'call Xreorth\(m,k0,'),
    'empty list': ('Xlanbpro.F', r'call pizero\(2\*k\+1,iwork,1\)'),
    'getu0 test': ('Xgetu0.F', r'if \(j\.ge\.1\) then'),
    'getu0 call, restart': ('Xlanbpro.F', r"call Xgetu0\('n',\s*m,\s*n,\s*k0,"),
    'getu0 call, estimate 1': ('Xlanbpro.F', r"call Xgetu0\('n',m,n,0,1"),
    'getu0 call, estimate 2': ('Xlanbpro.F', r"call Xgetu0\('[tc]',m,n,0,1"),
    'getu0 call, lansvd': ('Xlansvd.F', r"call Xgetu0\('n',m,n,0,1"),
    'getu0 call, lansvd_irl': ('Xlansvd_irl.F', r"call Xgetu0\('n',m,n,0,1"),
    'smallest': ('Xlansvd_irl.F', r'i = dim-neig\+1'),
}

# These commits are in https://github.com/scipy/scipy/pull/23531/commits
COMMITS = {
    'b306c55a8f1629ecaec66fd0aa954740557737e5': '2025-06-14',
    'bbe93b3bb66113d97c8af356b83c1115b402cd8e': '2025-08-20',
    'f5c62a8e39645752a0fd6d348efe7f9cbd7fe095': '2025-08-28',
    'dee4616eff65ff688d1a8c02eafd845a05f79b62': '2025-09-29',
}
C_LINES = {  # Name: (file, function, pattern)
    'mgs loop': ('gs.c', 'dmgs', r'while .*'),
    'cgs loop': ('gs.c', 'dcgs', r'while .*'),
    'set_mu loop': ('common.c', 'dset_mu', r'while .*'),
    'set_mu extra test': ('common.c', 'dset_mu', r'if .*break.*'),
    'markers at a restart': ('lanbpro.c', 'dlanbpro',
                             r'iwork\[iidx \+ [23]\] = k0;'),
    'empty list': ('lanbpro.c', 'dlanbpro', r'iwork\[i\] = -?\d;'),
    'set_mu call': ('lanbpro.c', 'dlanbpro', r'dset_mu\(k0,'),
    'reorth call': ('lanbpro.c', 'dlanbpro', r'dreorth\(m, k0,'),
    'getu0 test': ('getu0.c', 'dgetu0', r'if \(j.*'),
    'getu0 call, restart': ('lanbpro.c', 'dlanbpro', r'dgetu0\(0, m, n, k0,'),
    'smallest': ('lansvd_irl.c', 'dlansvd_irl', r'i = dim - \*neig;'),
    'getu0 call, step': ('lanbpro.c', 'dlanbpro', r'dgetu0\(1, m, n, j - 1,'),
    'reorth, no columns': ('gs.c', 'dreorth', r'if \(\(?k <=? 0'),
}


@functools.cache
def download(path):
    """Return the lines of a file from GitHub."""
    with urlopen(RAW + path, timeout=30) as response:
        return response.read().decode('utf-8', 'replace').splitlines()


def prefetch(paths):
    """Download files at the same time; `download` keeps them."""
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(download, paths))


def fortran_lines():
    """Return the line number and text of each Fortran line."""
    found = {}
    files = {file for file, _ in FORTRAN_LINES.values()}
    prefetch({f'{source}{folder}/{file.replace("X", letter)}'
              for source in (FORTRAN, FORTRAN_2005) for file in files
              for letter, folder in FOLDERS.items()})
    for letter, folder in FOLDERS.items():
        for name, (file, pattern) in FORTRAN_LINES.items():
            path = f'{folder}/{file.replace("X", letter)}'
            matches = [(i, line.strip()) for i, line
                       in enumerate(download(FORTRAN + path), 1)
                       if re.search(pattern.replace('X', letter), line)
                       and not re.match('[cC*]', line)]
            old = {line.strip() for line in download(FORTRAN_2005 + path)}
            found.setdefault(name, {})[letter] = {
                'path': path, 'line': matches[0][0], 'text': matches[0][1],
                'in 2005': matches[0][1] in old}
    return found


def c_lines():
    """Return the text of each C line at each commit."""
    found = {}
    for sha, date in COMMITS.items():
        files = {file: '\n'.join(download(f'scipy/{sha}/{SRC}{file}'))
                 for file in {entry[0] for entry in C_LINES.values()}}
        for name, (file, function, pattern) in C_LINES.items():
            body = re.search(rf'^void {function}\(.*?^}}', files[file],
                             re.M | re.S)[0]
            found.setdefault(name, {})[f'{date} {sha}'] = re.findall(pattern,
                                                                     body)
    return found


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(
        {'fortran': fortran_lines(), 'c': c_lines()}, indent=1) + '\n')
