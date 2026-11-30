"""Browser QA for the offline five-policy report (no API calls)."""
import csv
import io
import json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from jev_router.dataset import ROOT


def main():
    errors=[];network=[];checks=[]
    def passed(name):checks.append(name)
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless=True)
        page=browser.new_page(viewport={'width':1500,'height':1100})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:network.append(r.url) if r.url.startswith(('http:','https:')) else None)
        url=(ROOT/'reports/mapevolve-five-policy-results.html').as_uri();page.goto(url)
        expect(page.locator('#summary-table tr')).to_have_count(5)
        expect(page.locator('#stats .stat').nth(0)).to_have_text('100')
        expect(page.locator('#stats .stat').nth(1)).to_have_text('48%')
        assert '500 graded' in page.locator('#stats').inner_text()
        expect(page.locator('#summary-table tr').nth(2)).to_contain_text('36%')
        assert page.locator('#summary-table tr').nth(0).inner_text().replace('Best','',1)==page.locator('#summary-table tr').nth(3).inner_text().replace('Best overall','',1)
        passed('Five policies, 500 results, correct 36% Economy score, matching Best/Best Overall')
        page.locator('#type').select_option('factual_retrieval')
        expect(page.locator('#summary-table tr').nth(2)).to_contain_text('60%')
        page.locator('#mostly').click();expect(page.locator('#stats .stat').nth(1)).to_have_text('100%')
        page.locator('#strict').click();page.locator('#reset').click()
        page.locator('#overlap').select_option('no');expect(page.locator('#stats .stat').nth(0)).to_have_text('66')
        page.locator('#reset').click()
        page.screenshot(path=str(ROOT/'reports/five-policy-overview.png'),full_page=True)
        passed('Prompt, score threshold and overlap filters update all five series')
        page.locator('[data-browse="cheap"]').first.click()
        expect(page.locator('.answer-card')).to_have_count(5)
        expect(page.locator('#focus')).to_have_value('cheap')
        assert page.locator('#case-detail img').evaluate('(im)=>im.complete&&im.naturalWidth>0')
        page.locator('#next').click();page.locator('#prev').click()
        page.locator('#search').fill('MEI-FR-013')
        expect(page.locator('.case-item')).to_have_count(1)
        page.locator('#case-detail .diagnostics > summary').click()
        expect(page.locator('.diagnostics-body')).to_be_visible()
        page.screenshot(path=str(ROOT/'reports/five-policy-case.png'),full_page=True)
        with page.expect_download() as dl:page.locator('#export').click()
        rows=list(csv.reader(io.StringIO(Path(dl.value.path()).read_text())))
        assert len(rows)==6
        assert {r[4] for r in rows[1:]}=={'best','adaptive','cheap','best_overall','cheapest_overall'}
        passed('Case browser shows all five answers, valid images, routing details and five-row CSV exports')
        page.locator('#reset').click();page.locator('#tab-overview').click()
        page.locator('[data-score="4"][data-strategy="best"]').click()
        expect(page.locator('.case-item')).to_have_count(55)
        page.locator('#clear-score').click();expect(page.locator('.case-item')).to_have_count(100)
        page.locator('#outcome').select_option('adaptive-win');assert page.locator('.case-item').count()==34
        page.locator('#reset').click();page.locator('#tab-overview').click()
        page.locator('[data-heat="cheap"][data-difficulty="hard"]').click();expect(page.locator('#difficulty')).to_have_value('hard')
        passed('Score, outcome, and difficulty drill-downs select correct cases')
        page.locator('#tab-details').click();expect(page.locator('#configuration')).to_contain_text('100 / 500')
        page.goto(url+'#view=cases&case=MEI-FR-050');expect(page.locator('#case-detail .eyebrow')).to_have_text('MEI-FR-050')
        page.set_viewport_size({'width':390,'height':844})
        page.locator('#tab-overview').click();page.locator('#reset').click()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(ROOT/'reports/five-policy-mobile.png'),full_page=True)
        page.locator('#tab-cases').click();assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        passed('Run details, deep links and mobile layout work')
        browser.close()
    assert not errors,errors
    assert not network,network
    result={'status':'passed','checks':checks,'javascript_errors':errors,'external_requests':network}
    (ROOT/'reports/five-policy-dashboard-qa.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
