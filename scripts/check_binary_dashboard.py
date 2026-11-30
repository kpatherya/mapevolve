"""Browser checks of the offline, four-task binary report. No API calls."""
import csv
import hashlib
import io
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from scripts.align_binary_benchmarks import ROOT


def main():
    errors=[];network=[];checks=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless=True)
        page=browser.new_page(viewport={'width':1500,'height':1050})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:network.append(r.url) if r.url.startswith(('http:','https:')) else None)
        url=(ROOT/'reports/mapevolve-aligned-binary-results.html').as_uri();page.goto(url)
        expect(page.locator('#matrix tr')).to_have_count(5)
        expect(page.locator('#stats .stat b').nth(0)).to_have_text('192')
        expect(page.locator('#matrix tr').nth(1)).to_contain_text('126 / 192')
        expect(page.locator('#matrix tr').nth(0)).to_contain_text('140 / 192')
        page.screenshot(path=str(ROOT/'reports/aligned-binary-overview.png'),full_page=True)
        checks.append('Five policies across four tasks; correct micro denominators and totals')
        page.locator('#aggregate').select_option('macro')
        expect(page.locator('#matrix tr').nth(1)).to_contain_text('65.5%')
        page.locator('#split').select_option('heldout')
        expect(page.locator('#stats .stat b').nth(0)).to_have_text('83')
        page.locator('#task').select_option('factual_retrieval')
        expect(page.locator('#stats .stat b').nth(0)).to_have_text('24')
        page.locator('#reset').click()
        checks.append('Split, task and macro/micro filters update metrics')
        expect(page.locator('#model-comparison .panel').nth(0)).to_contain_text('28 / 192')
        expect(page.locator('#model-comparison .panel').nth(1)).to_contain_text('125 / 192')
        page.locator('[data-model-compare="best-model-diff"]').click()
        expect(page.locator('#case-list .case-btn')).to_have_count(28)
        page.locator('#outcome').select_option('cheap-model-diff')
        expect(page.locator('#case-list .case-btn')).to_have_count(125)
        page.locator('#outcome').select_option('cheap-model-score-diff')
        expect(page.locator('#case-list .case-btn')).to_have_count(29)
        page.locator('#task').select_option('landmark_identification')
        page.locator('#outcome').select_option('cheap-model-diff')
        expect(page.locator('#case-list .case-btn')).to_have_count(32)
        page.locator('#tab-overview').click()
        expect(page.locator('#model-comparison .panel').nth(0)).to_contain_text('0 / 50')
        expect(page.locator('[data-model-compare="best-model-diff"]')).to_be_disabled()
        page.locator('#reset').click()
        checks.append('Model-choice comparisons separate matching models, equal scores and differing outcomes')
        page.locator('[data-browse="jev_balanced"][data-type="factual_retrieval"]').click()
        expect(page.locator('#case-list .case-btn')).to_have_count(50)
        expect(page.locator('.answer-card')).to_have_count(5)
        page.locator('#search').fill('MEI-FR-023')
        expect(page.locator('#case-list .case-btn')).to_have_count(1)
        expect(page.locator('.answer-card').nth(1)).to_contain_text('Incorrect · 0')
        expect(page.locator('.answer-card').nth(1)).to_contain_text('Original rubric: 4/4')
        page.locator('.reference summary').click()
        expect(page.locator('.reference')).to_contain_text('Brittain Dining Hall')
        page.screenshot(path=str(ROOT/'reports/aligned-binary-case.png'),full_page=True)
        with page.expect_download() as dl:page.locator('#export').click()
        rows=list(csv.DictReader(io.StringIO(Path(dl.value.path()).read_text())))
        assert len(rows)==5 and {r['case_id'] for r in rows}=={'MEI-FR-023'}
        assert {r['correct'] for r in rows}=={'true','false'}
        checks.append('Case browser exposes binary/rubric disagreement, reference, five answers and filtered CSV')
        page.locator('#reset').click();page.locator('#outcome').select_option('changed')
        assert page.locator('#case-list .case-btn').count()>0
        page.locator('#reset').click();page.locator('#search').fill('CV-P01')
        expect(page.locator('#case-list .case-btn')).to_have_count(1)
        expect(page.locator('.image-button img')).to_have_count(2)
        assert page.locator('.image-button img').first.evaluate('im=>im.complete&&im.naturalWidth>0')
        assert page.locator('.answer-card').first.locator('p').first.inner_text()!='(No saved answer text)'
        page.locator('.image-button').first.click();expect(page.locator('#lightbox')).to_be_visible()
        page.locator('#close-image').click()
        checks.append('Imported pair answers and both photos are available offline')
        page.goto(url+'#view=cases&case=MEI-LI-034')
        expect(page.locator('#case-detail .eyebrow')).to_have_text('MEI-LI-034')
        page.locator('#next').click();expect(page.locator('#case-detail .eyebrow')).not_to_have_text('MEI-LI-034')
        page.locator('#prev').click();expect(page.locator('#case-detail .eyebrow')).to_have_text('MEI-LI-034')
        page.locator('#search').fill('no such case 123456')
        expect(page.locator('#case-detail')).to_contain_text('Choose other filters')
        page.locator('#reset').click();page.locator('#tab-methods').click()
        expect(page.locator('#source')).to_contain_text('eaa16aaa86ae')
        page.set_viewport_size({'width':390,'height':844})
        for view in ['overview','cases','methods']:
            page.locator('#tab-'+view).click()
            overflow=page.evaluate('document.documentElement.scrollWidth>innerWidth')
            if overflow:
                print(page.evaluate('''()=>({width:innerWidth,scroll:document.documentElement.scrollWidth,elements:[...document.querySelectorAll('body *')].map(e=>({tag:e.tagName,id:e.id,cls:typeof e.className==='string'?e.className:'',x:e.getBoundingClientRect().x,w:e.getBoundingClientRect().width,right:e.getBoundingClientRect().right})).filter(e=>e.right>innerWidth+1&&e.w>0).slice(0,25)})'''))
                page.screenshot(path=str(ROOT/'reports/aligned-binary-mobile-debug.png'),full_page=True)
            assert not overflow,view
        page.locator('#tab-overview').click()
        page.screenshot(path=str(ROOT/'reports/aligned-binary-mobile.png'),full_page=True)
        checks.append('Deep links, navigation, no-match state, methods and mobile views')
        browser.close()
    assert not errors,errors
    assert not network,network
    result={'status':'passed','checks':checks,'javascript_errors':errors,'external_requests':network,
            'html_sha256':hashlib.sha256((ROOT/'reports/mapevolve-aligned-binary-results.html').read_bytes()).hexdigest()}
    (ROOT/'reports/aligned-binary-dashboard-qa.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
