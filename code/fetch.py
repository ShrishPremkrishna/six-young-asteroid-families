"""Download the public inputs into dl/ (about 330 MB): the catalogue of proper elements with angles, the family census and its member lists (Southwest Research Institute), and the Belgrade portal's elements and families. Skips what is there. Two connections at a time and a pause between files: the lists sit on a scientist's own web pages. fetch.py catalogue gets only what `rebuild.sh quick` needs.
The SwRI server does not send its intermediate certificate, so DigiCert's public one is added here; the chain is still verified."""
import os,re,ssl,sys,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
from lib import DL,HERE
C=ssl.create_default_context(); C.load_verify_locations(HERE+'/digicert-intermediate.pem'); B='https://www2.boulder.swri.edu/~davidn/'; A='http://asteroids.matf.bg.ac.rs/fam/'
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0 (Python urllib)'}),timeout=120,context=C if u.startswith('https') else None)
        except Exception as e: err=e
    raise SystemExit(f'{u}: {err}')
def save(j):
    u,f=j; f=DL+f
    if os.path.exists(f): return 0
    os.makedirs(os.path.dirname(f),exist_ok=True)
    with get(u) as r,open(f+'.part','wb') as o:
        while b:=r.read(1<<20): o.write(b)
    os.replace(f+'.part',f); time.sleep(.3); return 1
names=lambda u,ext:sorted(set(re.findall(r'href="([^"/]+\.'+ext+')"',get(u).read().decode('latin1'))))
J=[(B+'Proper25/list_of_families.txt','list_of_families.txt'),(B+'Proper24/YoungFamilies/proper_catalog24.dat_wangles','proper_catalog24.dat_wangles')]+[(A+u,'afp/'+u.split('/')[-1]) for u in('families/afp.fam.members','families/afp.fam.summary','proper/nov2024/afp.num.pro','proper/nov2024/afp.mult.pro')]
if 'catalogue' in sys.argv: J=J[:2]
else: J+=[(B+'Proper25/Membership/'+n,'census/'+n) for n in names(B+'Proper25/Membership/','fam3')]+[(B+'Proper24/YoungFamilies/'+n,'young/'+n) for n in names(B+'Proper24/YoungFamilies/','fam2')]
with ThreadPoolExecutor(2) as ex: n=sum(ex.map(save,J))
print(len(J),'files,',n,'new')
