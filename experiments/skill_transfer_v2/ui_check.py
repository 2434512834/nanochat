"""Exercise the shipped comparison controls in offline Chromium."""
import json,subprocess,tempfile,sys
from pathlib import Path
root=Path(sys.argv[1])
browser=next((Path.home()/".cache/ms-playwright").glob("chromium_headless_shell-*/chrome-*/chrome-headless-shell"))
test="""
<script>
try{
function requireValue(b){if(!b)throw Error('control assertion')}
requireValue($('body').textContent.includes('ADC'));
$('group').value='rewrite';$('group').dispatchEvent(new Event('change'));
requireValue(keys.length===1472);
$('next').click();requireValue(page===1);
$('prev').click();requireValue(page===0);
$('skill').value='23';$('skill').dispatchEvent(new Event('change'));
requireValue(keys.length===64);
$('errors').click();requireValue(keys.length>0&&keys.length<=64);
$('different').click();requireValue(keys.every(k=>A.o[k][0]!=B.o[k][0]||A.o[k][2]!=B.o[k][2]||A.o[k][1]!=B.o[k][1]));
$('skill').selectedIndex=0;$('group').value='*';$('errors').click();$('different').click();
$('search').value='ADC';$('search').dispatchEvent(new Event('input'));
requireValue(keys.length>=2);
document.querySelector('[data-arm="A2"]').click();requireValue($('a').value=='A2-s127');
document.body.textContent='CHECKED '+Object.keys(R).length;
}catch(x){document.body.textContent='FAILED '+x.message}
</script>"""
with tempfile.TemporaryDirectory() as temp:
    p=Path(temp)/'test.html'
    p.write_text((root/'compare.html').read_text().replace('</html>',test+'</html>'))
    proc=subprocess.run([str(browser),'--headless','--disable-gpu','--disable-background-networking',
                         '--user-data-dir='+temp+'/profile','--dump-dom',p.as_uri()],capture_output=True,timeout=75)
    expected='CHECKED '+str(len(json.loads((root/'summary.json').read_text())['jobs']))
    print(proc.returncode,proc.stdout[-200:],proc.stderr[-420:])
    assert proc.returncode==0 and expected.encode() in proc.stdout
    (root/'browser.txt').write_text(expected+'\n')
