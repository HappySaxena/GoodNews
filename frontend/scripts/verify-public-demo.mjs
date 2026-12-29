import { chromium } from 'playwright'

const base = process.argv[2]
if (!base?.startsWith('https://')) throw new Error('Pass the HTTPS public demo URL')
const browser = await chromium.launch({ headless: true, executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe' })
const context = await browser.newContext({ viewport: { width: 1440, height: 900 } })
const page = await context.newPage()
const errors = []
page.on('pageerror', error => errors.push(error.message))
page.on('response', response => {
  if (response.url().includes('/api/') && response.status() >= 500) errors.push(`${response.status()} ${response.url()}`)
})
try {
  await page.goto(base, { waitUntil: 'networkidle', timeout: 120000 })
  await page.getByRole('dialog', { name: /What catches/i }).waitFor()
  await page.getByRole('button', { name: 'Skip onboarding' }).click()
  await page.locator('.article-card').first().waitFor()
  if (await page.locator('.article-card').count() !== 20) throw new Error('Expected 20 feed articles')
  const initial = await page.locator('.article-card').first().locator('.card-title-link').textContent()
  await page.locator('.article-card').first().locator('.card-title-link').click()
  await page.getByText('ARTICLE SUMMARY').waitFor()
  await page.getByRole('link', { name: /History/ }).click()
  await page.getByText('1 saved story').waitFor()
  await page.reload({ waitUntil: 'networkidle' })
  await page.getByText('1 saved story').waitFor()
  await page.getByRole('link', { name: /For You/ }).click()
  await page.locator('.article-card').first().waitFor()
  const after = await page.locator('.article-card').first().locator('.card-title-link').textContent()
  if (initial === after) throw new Error('Feed did not change after click')
  await page.getByRole('link', { name: /Insights/ }).click()
  await page.getByText('This mode uses fictional articles').waitFor()
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto(base, { waitUntil: 'networkidle' })
  await page.locator('.article-card').first().waitFor()
  const mobile = await page.evaluate(() => ({ content: document.documentElement.scrollWidth, viewport: innerWidth }))
  if (mobile.content > mobile.viewport + 2) throw new Error(`Mobile overflow: ${JSON.stringify(mobile)}`)
  if (errors.length) throw new Error(errors.join('; '))
  console.log(JSON.stringify({ status: 'passed', initial, after, mobile }))
} finally {
  await browser.close()
}
