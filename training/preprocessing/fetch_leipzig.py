"""Download Leipzig Corpora Collection packages and keep their word lists.

    python training/preprocessing/fetch_leipzig.py --list tur          # names the REST API offers
    python training/preprocessing/fetch_leipzig.py tur_news_2020_1M afr-za_web_2018_1M
    python training/preprocessing/fetch_leipzig.py --file leipzip_links.txt   # names or URLs, one per line

Each package is fetched from https://downloads.wortschatz-leipzig.de/corpora/
<name>.tar.gz; its <name>-words.txt (id, word, frequency) and
<name>-sentences.txt (id, sentence) are kept in tmp/leipzig/<name>/, the rest
of the package is not. The sentences are kept for languages that have text but
no pronunciations yet (pnb, skr), to test a model on them later. espeak_generate.py reads every tmp/leipzig/<iso>*/
directory for a language.

License: corpora provided for download are CC BY 4.0 (Leipzig terms of usage,
https://wortschatz.uni-leipzig.de/en/usage; NOTICE.md has the citation). Data
from the web interface is CC BY-NC and is not used. The per-language download
pages (https://wortschatz.uni-leipzig.de/en/download/<iso>) are behind a bot
check: pick package names there in a browser. --list shows what the REST
API offers, but those names are not always download packages (404).
Packages are fetched one at a time.
"""
import argparse
import json
import os
import shutil
import sys
import tarfile
import urllib.error
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'tmp', 'leipzig')
DOWNLOADS = 'https://downloads.wortschatz-leipzig.de/corpora/'
API = 'https://api.wortschatz-leipzig.de/ws/corpora/availableCorpora'
HEADERS = {'User-Agent': 'zerzabar-data-fetch'}


def list_corpora(iso):
    with urllib.request.urlopen(urllib.request.Request(API, headers=HEADERS), timeout=60) as r:
        corpora = json.load(r)
    rows = [c for c in corpora if c['corpusName'].split('_')[0].split('-')[0] == iso]
    for c in sorted(rows, key=lambda c: -c['numberOfTypes']):
        print(f'{c["corpusName"]:40} {c["numberOfTypes"]:>10,} types  {c["description"]}')
    if not rows:
        print(f'the REST API lists no corpus for {iso!r}; the download page may still have some')


def fetch(name):
    dst = os.path.join(OUT, name)
    words = os.path.join(dst, f'{name}-words.txt')
    sentences = os.path.join(dst, f'{name}-sentences.txt')
    if os.path.exists(words) and os.path.exists(sentences):
        print(f'{name}: already there', flush=True)
        return
    req = urllib.request.Request(DOWNLOADS + name + '.tar.gz', headers=HEADERS)
    try:
        r = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        print(f'{name}: HTTP {e.code}. Not a download package name? Names on the download page '
              f'can differ from the REST API\'s.')
        return
    os.makedirs(dst, exist_ok=True)
    tgz = os.path.join(dst, name + '.tar.gz')
    with r, open(tgz, 'wb') as f:
        shutil.copyfileobj(r, f)
    with tarfile.open(tgz) as t:
        for suffix, path in (('-words.txt', words), ('-sentences.txt', sentences)):
            member = next((m for m in t.getmembers()
                           if m.isfile() and m.name.endswith(suffix)), None)
            if member is None:
                sys.exit(f'{name}: no {suffix} in the package')
            with t.extractfile(member) as src, open(path, 'wb') as out:
                shutil.copyfileobj(src, out)
    os.remove(tgz)
    with open(words, encoding='utf-8', errors='replace') as f:
        n = sum(1 for _ in f)
    with open(sentences, encoding='utf-8', errors='replace') as f:
        m = sum(1 for _ in f)
    print(f'{name}: {n:,} word types, {m:,} sentences -> {dst}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('names', nargs='*', help='package names (tur_news_2020_1M) or their download URLs')
    ap.add_argument('--file', help='a file of package names or URLs, one per line')
    ap.add_argument('--list', metavar='ISO', help='list the corpora the REST API offers for a language')
    args = ap.parse_args()
    if args.list:
        list_corpora(args.list)
    names = list(args.names)
    if args.file:
        with open(args.file, encoding='utf-8') as f:
            names += [line.strip() for line in f if line.strip() and not line.startswith('#')]
    for name in names:
        name = name.rsplit('/', 1)[-1]
        if name.endswith('.tar.gz'):
            name = name[:-len('.tar.gz')]
        fetch(name)


if __name__ == '__main__':
    main()
