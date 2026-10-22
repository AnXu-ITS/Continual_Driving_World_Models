"""Smoke-check the generated local corpus, without contacting source websites."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

base=Path(__file__).resolve().parent
qa=base/'qa'
qa.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    try:
        page=browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
        page.set_default_timeout(5000)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((base/'index.html').as_uri())
        page.wait_for_selector('.card')
        total=page.locator('.card').count()
        expected=len((base/'claims.jsonl').read_text(encoding='utf-8').splitlines())
        assert total==expected,(total,expected)
        page.screenshot(path=str(qa/'overview.png'),full_page=False)
        page.locator('#q').fill('遗忘')
        search_count=page.locator('.card').count()
        assert 0<search_count<total
        page.locator('summary').first.click()
        assert page.locator('details[open]').count()==1
        page.locator('#reset').click()
        assert page.locator('.card').count()==total
        value=page.locator('#entity option').filter(has_text='X-Cache').first.get_attribute('value')
        page.locator('#entity').select_option(value=value)
        filtered=page.locator('.card').count()
        assert 0<filtered<total
        page.locator('#reset').click()
        value=page.locator('#kind option').nth(1).get_attribute('value')
        page.locator('#kind').select_option(value=value)
        assert 0<page.locator('.card').count()<total
        page.locator('#reset').click()
        page.set_viewport_size({'width':390,'height':844})
        overflow=page.evaluate('document.documentElement.scrollWidth > window.innerWidth')
        assert not overflow,'mobile horizontal overflow'
        page.screenshot(path=str(qa/'mobile.png'),full_page=False)
        assert not errors,errors
        report={'total_cards':total,'forgetting_query_matches':search_count,'entity_filter_matches':filtered,
                'evidence_filter':True,'details_open':True,'reset':True,'mobile_horizontal_overflow':overflow,
                'javascript_errors':errors,'browser':'Microsoft Edge headless','checked_date':'2026-10-16'}
        (qa/'browser_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False))
    finally:
        browser.close()
