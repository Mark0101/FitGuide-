import zipfile,xml.etree.ElementTree as et
from pathlib import Path
def sheet(path):
    z=zipfile.ZipFile(path)
    strings=[''.join(c.itertext()) for c in et.fromstring(z.read('xl/sharedStrings.xml'))] if 'xl/sharedStrings.xml' in z.namelist() else []
    for row in et.fromstring(z.read('xl/worksheets/sheet1.xml')).iterfind('.//{*}row'):
        result={}
        for c in row.iterfind('{*}c'):
            v=c.findtext('{*}v');val=strings[int(v)] if c.get('t')=='s' else ''.join(c.itertext()) if c.get('t')=='inlineStr' else v
            if val:result[c.get('r').rstrip('0123456789')]=val
        if result:yield result
if __name__=='__main__':
    for f in Path('work/r8_data/24918574/records').glob('*.xlsx'):
        rows=list(sheet(f));print(f.name,len(rows),[k for k in zipfile.ZipFile(f).namelist() if 'worksheets/sheet' in k]);print(*rows[:5],rows[20],rows[24],rows[-1],sep='\n')
