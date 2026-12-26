"""Find the lines of PROPACK that on_propack_algorithm.md links to.

Usage: python algorithm_sources.py algorithm_sources.json

The Fortran lines come from the last version that SciPy used. The C lines come
from the commit of SciPy that the patch applies to.
"""
import json
import re
import sys
from pathlib import Path

from port_sources import (FOLDERS, FORTRAN, FORTRAN_2005, SRC, download,
                          prefetch)

SCIPY = 'scipy/4fa2f48b10'
# Name: (file, pattern). `X` is the letter for the data type, and `R` for the
# matching real type. The numbers of all the matches count.
FORTRAN_LINES = {
    'shifts': ('Xlansvd_irl.F', r'do i=1,k\s*$'),
    'error': ('Xlansvd_irl.F', r'info = (0|dim)\s*$'),
    'error, lansvd': ('Xlansvd.F', r'info = -1'),
    'last row, lansvd_irl': ('Xlansvd_irl.F', r'call Rbdqr\(\(dim\.eq\.min'),
    'last row, lansvd': ('Xlansvd.F', r'call Rbdqr\(\(j\.eq\.min'),
    'last row, ritzvec': ('Xritzvec.F', r'call Rbdqr\(\(dim\.eq\.min'),
    'bound, lansvd_irl': ('Xlansvd_irl.F', r'= abs\(rnorm\*'),
    'bound, lansvd': ('Xlansvd.F', r'= abs\(rnorm\*'),
    'deflation': ('Xlanbpro.F', r'else if \(\.not\. force_reorth\) then'),
    'estimate': ('Xlanbpro.F', r'call Rset_mu\(k0,\w+\(i[mn]u\)'),
    'keep': ('Xlansvd_irl.F', r'^\s+k = dim-p'),
    'refine': ('Xlansvd_irl.F', r'call Rrefinebounds\(min\(m,n\),dim'),
    'limit': ('Xlanbpro.F', r'\.lt\. anorm\*epsn '),
    'norm': ('Xlanbpro.F', r'amax = max\(amax,B\(j,1\)'),
    'transpose': ('Xgemm_ovwr.F', r'C\(i,j\) = C\(i,j\) \+ A\(i,l\)\*B\(j,l\)'),
}
C_LINES = {  # Name: (file, function, pattern); all the matches count.
    'shifts': ('lansvd_irl.c', 'Xlansvd_irl', r'i = 0; i < k; i\+\+'),
    'error': ('lansvd_irl.c', 'Xlansvd_irl', r'\*info = (0|dim);'),
    'last row, lansvd_irl': ('lansvd_irl.c', 'Xlansvd_irl', r'bdqr\('),
    'last row, lansvd': ('lansvd.c', 'Xlansvd', r'bdqr\('),
    'last row, ritzvec': ('ritzvec.c', 'Xritzvec', r'bdqr\('),
    'bound, lansvd_irl': ('lansvd_irl.c', 'Xlansvd_irl', r'fabsf?\(rnorm \*'),
    'bound, lansvd': ('lansvd.c', 'Xlansvd', r'fabsf?\(rnorm \*'),
    'deflation': ('lanbpro.c', 'Xlanbpro', r'if \(\(full_reorth\) \|\|'),
    'keep': ('lansvd_irl.c', 'Xlansvd_irl', r'k = dim - p;'),
    'refine': ('lansvd_irl.c', 'Xlansvd_irl', r'refinebounds\(.*, dim,'),
    'restart': ('lansvd_irl.c', 'Xlansvd_irl', r'rnorm = work\[ibeta \+ k'),
    'limit': ('lanbpro.c', 'Xlanbpro', r'< anorm \* epsn\)'),
    'norm': ('lanbpro.c', 'Xlanbpro', r'amax = fmaxf?\(amax, fmaxf?\(B'),
    'transpose': ('gemm_overwrite.c', 'XRgemm_kernel', r'_val = B\['),
}
REAL = dict(s='s', d='d', c='s', z='d')


def fortran_lines():
    """Return the path, the numbers and the text of each Fortran line."""
    prefetch({f'{source}{folder}/{file.replace("X", letter)}'
              for source in (FORTRAN, FORTRAN_2005)
              for file, _ in FORTRAN_LINES.values()
              for letter, folder in FOLDERS.items()})
    found = {}
    for name, (file, pattern) in FORTRAN_LINES.items():
        for letter in 'cz' if name == 'transpose' else FOLDERS:
            path = f'{FOLDERS[letter]}/{file.replace("X", letter)}'
            matches = [(i, line.strip()) for i, line
                       in enumerate(download(FORTRAN + path), 1)
                       if re.search(pattern.replace('R', REAL[letter]), line)
                       and not re.match('[cC*]', line)]
            old = {line.strip() for line in download(FORTRAN_2005 + path)}
            found.setdefault(name, {})[letter] = {
                'path': path, 'lines': [i for i, _ in matches],
                'text': [text for _, text in matches],
                'in 2005': all(text in old for _, text in matches)}
    return found


def c_lines():
    """Return the file, the numbers and the text of each C line."""
    found = {}
    for name, (file, function, pattern) in C_LINES.items():
        lines = download(f'{SCIPY}/{SRC}{file}')
        for letter in 'cz' if name == 'transpose' else FOLDERS:
            start = f'void {function}('.replace('X', letter).replace(
                'R', REAL[letter])
            matches, inside = [], False
            for i, line in enumerate(lines, 1):
                inside = (start in line or inside) and line != '}'
                if inside and re.search(pattern, line):
                    matches.append((i, line.strip()))
            found.setdefault(name, {})[letter] = {
                'path': file, 'lines': [i for i, _ in matches],
                'text': [text for _, text in matches]}
    return found


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(
        {'fortran': fortran_lines(), 'c': c_lines()}, indent=1) + '\n')
