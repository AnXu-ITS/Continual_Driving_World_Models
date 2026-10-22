# -*- coding: utf-8 -*-
import urllib.request, re, json
url = 'https://www.sciencedirect.com/science/article/abs/pii/S0950705122011157'
req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36','Accept-Language':'en'})
try:
    html = urllib.request.urlopen(req, timeout=30).read().decode('utf-8','replace')
    print('len:', len(html))
    for pat in [r'name="description" content="([^"]+)"', r'property="og:description" content="([^"]+)"', r'"description":"([^"]{60,900})']:
        m = re.search(pat, html)
        if m:
            print('DESC:', m.group(1)[:900])
            break
    else:
        # print any abstract-ish text
        m = re.search(r'(?i)abstract.{0,40}', html)
        print('no desc; first "abstract" at:', m.group(0)[:80] if m else 'none')
except Exception as e:
    print('ERROR:', type(e).__name__, str(e)[:200])
